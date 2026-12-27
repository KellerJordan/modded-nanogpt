"""Apply the predeclared fixed-n tests to verified eight-H100 raw logs."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import statistics

def verify_log(path, source, manifest, seed, arm, run):
    """Verify metrics and source identity from the actual complete raw log."""
    assert run['exit_code']==0
    assert math.isfinite(run['validation_loss'])
    assert math.isfinite(run['training_seconds']) and run['training_seconds']>0
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==run['log_sha256']
    text=raw.decode()
    trainer=source/('candidate_medium.py' if arm=='candidate' else 'upstream_medium.py')
    embedded=trainer.read_text()
    if arm=='candidate':
        embedded+='\n# === selective_fp8_mlp.py ===\n'+(source/'selective_fp8_mlp.py').read_text()
    assert text.startswith(embedded+'\n'+'='*100+'\n'),'Embedded source mismatch'
    marker=f"run_seed={seed} arm={arm} sha256_kernels={manifest['triton_kernels.py']}"
    assert text.splitlines().count(marker)==1,'Seed, arm or kernel identity mismatch'
    matches=re.findall(r'^step:4150/4150 val_loss:([0-9.]+) train_time:([0-9.]+)ms ',text,re.MULTILINE)
    assert len(matches)==1,'Missing or duplicate final metrics'
    loss,milliseconds=map(float,matches[0])
    assert loss==run['validation_loss'] and milliseconds/1000==run['training_seconds'],'Raw metrics mismatch'
    assert run['target_reached']==(loss<=2.92)
    initial=re.findall(r'^step:0/4150 val_loss:([0-9.]+) train_time:0ms ',text,re.MULTILINE)
    assert len(initial)==1,'Missing initial validation'
    return {'seed':seed,'arm':arm,'validation_loss':loss,
            'training_seconds':milliseconds/1000,'log_sha256':run['log_sha256']},float(initial[0])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=args.output
    state=json.loads((root/'confirmation-results.json').read_text())
    assert state['complete'] and state['seeds']==[841,842,843,844]
    assert state['new_host_raw_dataset_hashes_verified']
    losses,controls,times,savings=[],[],[],[]
    source=Path(__file__).parent/'source'
    manifest=json.loads((source/'manifest.json').read_text())
    for name,digest in manifest.items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest,name
    initial_losses={}
    individual_runs=[]
    for seed in state['seeds']:
        path=root/f'seed-{seed}'
        pair=json.loads((path/'pair-results.json').read_text())
        assert pair['complete'] and pair['seed']==seed
        assert pair['official_hardware_required']
        assert pair['steps']==4150 and pair['training_targets']==1905262592
        assert pair['validation_targets']==10485760 and pair['target_loss']==2.92
        assert pair['order']==(['candidate','control'] if seed%2 else ['control','candidate'])
        names=pair['environment']['gpu_names']
        assert len(names)==8 and all('H100' in name for name in names)
        assert manifest==pair['source_manifest']
        assert pair['source_pr']==440 and pair['control_commit']=='54f33f63bcf466c06389392f5b4f083fa480dff9'
        assert set(pair['runs'])=={'control','candidate'}
        initial_losses[seed]={}
        for arm,run in pair['runs'].items():
            assert run['exit_code']==0
            assert math.isfinite(run['validation_loss'])
            assert math.isfinite(run['training_seconds']) and run['training_seconds']>0
            logs=list((path/arm/'logs').glob('*.txt'))
            assert len(logs)==1
            result,initial=verify_log(logs[0],source,manifest,seed,arm,run)
            initial_losses[seed][arm]=initial
            individual_runs.append(result)
        assert initial_losses[seed]['control']==initial_losses[seed]['candidate'],'Initial model validation differs'
        control,candidate=(pair['runs'][a] for a in ['control','candidate'])
        losses.append(candidate['validation_loss'])
        controls.append(control['validation_loss'])
        times.append(candidate['training_seconds'])
        savings.append(control['training_seconds']-candidate['training_seconds'])

    from scipy import stats
    n=len(losses)
    test=stats.ttest_1samp(losses,popmean=2.92,alternative='less')
    loss_upper99=statistics.mean(losses)+float(stats.t.ppf(.99,n-1))*statistics.stdev(losses)/math.sqrt(n)
    half=float(stats.t.ppf(.975,n-1))*statistics.stdev(savings)/math.sqrt(n)
    time_ci=[statistics.mean(savings)-half,statistics.mean(savings)+half]
    out={'seeds':state['seeds'],'n':n,'source_manifest':manifest,'raw_log_hashes_verified':True,
     'raw_log_metrics_verified':True,'embedded_sources_verified':True,'initial_losses':initial_losses,
     'analysis_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
     'mean_candidate_loss':statistics.mean(losses),'mean_control_loss':statistics.mean(controls),
     'mean_loss_delta':statistics.mean(losses)-statistics.mean(controls),
     'loss_t_statistic':float(test.statistic),'loss_one_sided_p':float(test.pvalue),
     'loss_upper99':loss_upper99,'mean_candidate_training_seconds':statistics.mean(times),
     'mean_control_training_seconds':statistics.mean(times)+statistics.mean(savings),
     'training_latency_reduction_pct':100*statistics.mean(savings)/(statistics.mean(times)+statistics.mean(savings)),
     'mean_seconds_saved':statistics.mean(savings),'seconds_saved_paired95_ci':time_ci,
     'individual_losses':losses,'individual_seconds_saved':savings,
     'individual_runs':individual_runs,
     'target_statistically_confirmed':bool(test.pvalue<.01 and loss_upper99<=2.92),
     'paired_speed_improvement_confirmed':time_ci[0]>0,
     'material_loss_increase_needs_equal_loss_control':statistics.mean(losses)-statistics.mean(controls)>.001,
     'record_claim':False,'maintainer_merge_claim':False}
    (root/'statistics.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
