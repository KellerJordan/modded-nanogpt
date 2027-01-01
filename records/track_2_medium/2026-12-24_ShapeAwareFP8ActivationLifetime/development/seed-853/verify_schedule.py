"""Execute actual CPU schedule methods and layer guards for every formal step.

No Torch imports, real data, model training or GPU resources are needed.
The data loader source and every send argument must match the parent.
"""
from pathlib import Path
from types import SimpleNamespace
import ast
import argparse
import copy
import hashlib
import json

root = Path(__file__).resolve().parent
source = root / 'source'


def definitions(path):
    tree = ast.parse(path.read_text())
    return {n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}


def manager(path):
    nodes = definitions(path)
    hyper = copy.deepcopy(nodes['Hyperparameters'])
    hyper.decorator_list = []
    selected = [hyper,nodes['get_bs'],nodes['get_ws'],nodes['TrainingManager']]
    module = ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[]))
    namespace = dict(ForwardScheduleConfig=SimpleNamespace,grad_accum_steps=1,
                     _sparse_comms_active=lambda:False,
                     uuid=SimpleNamespace(uuid4=lambda:'cpu-schedule-check'))
    exec(compile(module,str(path),'exec'),namespace)
    namespace['args'] = namespace['Hyperparameters']()
    m = object.__new__(namespace['TrainingManager'])
    m.optimizer = SimpleNamespace(reset=lambda:None,load_state_dict=lambda state:None)
    m.model = SimpleNamespace(yarn=SimpleNamespace(reset=lambda:None,apply=lambda a,b:None))
    m.mtp_weights_schedule = [None] * (namespace['args'].num_iterations+1)
    m.mtp_weights = None
    m.reset()
    return m,namespace,nodes


def layer_guard(path,nodes):
    gpt = nodes['GPT']
    forward = next(n for n in gpt.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    loop = next(n for n in ast.walk(forward) if isinstance(n,ast.For)
                and isinstance(n.target,ast.Name) and n.target.id=='i'
                and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name)
                and n.iter.func.id=='range' and len(n.iter.args)==1
                and isinstance(n.iter.args[0],ast.Attribute) and n.iter.args[0].attr=='num_layers')
    guard = copy.deepcopy(loop.body[0])
    assert isinstance(guard,ast.If) and any(isinstance(n,ast.Continue) for n in guard.body)
    tree = ast.parse(path.read_text())
    assignment = next(n for n in tree.body if isinstance(n,ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id=='EARLY_SKIPPED_LAYERS' for t in n.targets))
    indices = ast.literal_eval(assignment.value)
    prefix = ast.parse('def active(self,schedule_cfg):\n    result=[]\n    for i in range(self.num_layers):\n        pass\n    return result\n')
    prefix.body[0].body[1].body = [guard,ast.parse('result.append(i)').body[0]]
    namespace = {'EARLY_SKIPPED_LAYERS':indices}
    exec(compile(ast.fix_missing_locations(prefix),str(path),'exec'),namespace)
    return namespace['active'],indices


parent_path = source / 'published_medium.py'
parent_definitions = definitions(parent_path)
stream_definitions = ['_load_data_shard','BOSFinder','DataPreloader','get_bigram_hash',
                      'distributed_data_generator','get_bs','get_ws','get_lr','get_muon_momentum']
results = []
for arm,expected_indices in [('fusion',()),('skip4',(3,5,7,8)),('skip6',(1,3,5,7,8,12))]:
    path = source / f'combined_{arm}.py'
    candidate,ns,nodes = manager(path)
    parent,_,_ = manager(parent_path)
    for name in stream_definitions:
        assert ast.dump(nodes[name]) == ast.dump(parent_definitions[name]), (arm,name)
    active,indices = layer_guard(path,nodes)
    assert indices == expected_indices
    assert not candidate.get_forward_args().full_depth
    shallow_steps = []
    changes = []
    last = None
    targets = 0
    for step in range(4151):
        parent.advance_schedule(step)
        candidate.advance_schedule(step)
        cfg = candidate.get_forward_args()
        expected_full = step >= 1032
        assert cfg.full_depth == expected_full, (arm,step,cfg.full_depth)
        assert candidate.train_loader_send_args == parent.train_loader_send_args, (arm,step)
        assert (cfg.ws_short,cfg.ws_long)==(parent.ws_short,parent.ws_long)
        train_layers = active(SimpleNamespace(training=True,num_layers=16),cfg)
        val_layers = active(SimpleNamespace(training=False,num_layers=16),cfg)
        expected_layers = [i for i in range(16) if expected_full or i not in indices]
        assert train_layers == expected_layers, (arm,step,train_layers)
        assert val_layers == list(range(16)), (arm,step,val_layers)
        if step < 4150:
            targets += ns['get_bs'](step)
            if not cfg.full_depth:
                shallow_steps.append(step)
        state = (cfg.full_depth,len(train_layers))
        if state != last:
            changes.append(dict(step=step,full_depth=state[0],active_layers=state[1],global_batch=ns['get_bs'](step)))
            last = state
    assert shallow_steps == list(range(1032))
    assert targets == 1905262592
    candidate.reset()
    assert not candidate.get_forward_args().full_depth, 'Warmup reset must restore early phase'
    results.append(dict(arm=arm,steps_checked=4151,training_steps=4150,early_phase_steps=1032,
                        full_depth_training_steps=3118,all_validation_full_depth=True,
                        parent_stream_definitions_unchanged=True,parent_loader_arguments_matched_all_steps=True,
                        reset_restores_early_phase=True,training_targets=targets,changes=changes,
                        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
result = dict(complete=True,gpu_used=False,actual_source_methods_executed=True,
              baseline_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),cases=results)
parser = argparse.ArgumentParser()
parser.add_argument('--check',action='store_true',help='Compare frozen expected result without changing the package')
options = parser.parse_args()
if options.check:
    assert json.loads((root/'schedule-verification.json').read_text()) == result
else:
    (root/'schedule-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
