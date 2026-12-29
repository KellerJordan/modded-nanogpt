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


plan=json.loads((root/'plan.json').read_text())
path=source/'candidate_medium.py'
candidate,ns,nodes=manager(path)
parent,_,parent_nodes=manager(source/'published_medium.py')
stream=['_load_data_shard','BOSFinder','DataPreloader','get_bigram_hash','distributed_data_generator','get_bs','get_ws','get_lr','get_muon_momentum']
for name in stream:
    assert ast.dump(nodes[name])==ast.dump(parent_nodes[name]),name
assert ast.dump(nodes['Hyperparameters'])==ast.dump(parent_nodes['Hyperparameters'])
indices=tuple(plan['early_skipped_layers'])
if indices:
    active,actual_indices=layer_guard(path,nodes)
    assert indices==actual_indices
else:
    forward=next(n for n in nodes['GPT'].body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    assert not any(isinstance(n,ast.Continue) for n in ast.walk(forward))
    for name in ['get_forward_args','advance_schedule','reset']:
        a=next(n for n in nodes['TrainingManager'].body if isinstance(n,ast.FunctionDef) and n.name==name)
        b=next(n for n in parent_nodes['TrainingManager'].body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(a)==ast.dump(b),name
targets=0
for step in range(4151):
    candidate.advance_schedule(step);parent.advance_schedule(step)
    cfg=candidate.get_forward_args()
    assert candidate.train_loader_send_args==parent.train_loader_send_args
    assert (cfg.ws_short,cfg.ws_long)==(parent.ws_short,parent.ws_long)
    if indices:
        assert cfg.full_depth==(step>=1032)
        train=active(SimpleNamespace(training=True,num_layers=16),cfg)
        validation=active(SimpleNamespace(training=False,num_layers=16),cfg)
        assert train==[i for i in range(16) if step>=1032 or i not in indices]
        assert validation==list(range(16))
    if step<4150:targets+=ns['get_bs'](step)
assert targets==1905262592
candidate.reset()
if indices:assert not candidate.get_forward_args().full_depth
result=dict(complete=True,gpu_used=False,steps_checked=4151,actual_source_methods_executed=True,
            all_validation_full_depth=True,parent_loader_arguments_matched_all_steps=True,
            training_targets=targets,early_skipped_layers=list(indices),
            candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
if args.check:assert json.loads((root/'architecture-verification.json').read_text())==result
else:(root/'architecture-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
