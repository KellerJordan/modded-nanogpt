"""Apply fixed-sample tests only after verifying exact sources and all raw logs."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import statistics


def verify_log(path,source,manifest,seed,arm,run,plan):
    assert run['exit_code']==0 and math.isfinite(run['validation_loss'])
    assert math.isfinite(run['training_seconds']) and run['training_seconds']>0
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==run['log_sha256']
    text=raw.decode()
    trainer=source/('candidate_medium.py' if arm=='candidate' else 'published_medium.py')
    embedded=trainer.read_text()+'\n# === selective_fp8_mlp.py ===\n'+(source/'selective_fp8_mlp.py').read_text()
    if arm=='candidate':
        embedded+='\n# === shape_aware_fp8_mlp.py ===\n'+(source/'shape_aware_fp8_mlp.py').read_text()
        assert len(re.findall(r'^warmup_reset_verified model_tensors=\d+ optimizer_tensors=\d+ yarn=True sparse_mask=True$',text,re.M))==1
        depth=re.findall(r'^depth_schedule step=(\d+) full_depth=(True|False) active_layers=(\d+) global_batch=(\d+)$',text,re.M)
        if plan['early_skipped_layers']:
            count=16-len(plan['early_skipped_layers'])
            assert depth==[('0','False',str(count),'131072'),('1032','True','16','524288')]
        else:
            assert not depth
    assert text.startswith(embedded+'\n'+'='*100+'\n'),'Embedded source mismatch'
    assert text.splitlines().count(f"run_seed={seed} arm={arm} sha256_kernels={manifest['triton_kernels.py']}")==1
    final=re.findall(r'^step:4150/4150 val_loss:([0-9.]+) train_time:([0-9.]+)ms ',text,re.M)
    assert len(final)==1
    loss,ms=map(float,final[0])
    assert loss==run['validation_loss'] and ms/1000==run['training_seconds']
    assert run['target_reached']==(loss<=2.92)
    first=re.findall(r'^step:0/4150 val_loss:([0-9.]+) train_time:[0-9.]+ms ',text,re.M)
    assert len(first)==1
    memory=re.findall(r'^formal_peak_bytes allocated=(\d+) reserved=(\d+) world_size=8$',text,re.M)
    assert len(memory)==1
    allocated,reserved=map(int,memory[0])
    assert allocated==run['formal_peak_allocated_bytes'] and reserved==run['formal_peak_reserved_bytes']
    return dict(seed=seed,arm=arm,validation_loss=loss,training_seconds=ms/1000,
                formal_peak_allocated_bytes=allocated,formal_peak_reserved_bytes=reserved,
                log_sha256=run['log_sha256']),float(first[0])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    package=Path(__file__).resolve().parent
    plan=json.loads((package/'plan.json').read_text())
    source=package/'source'
    manifest=json.loads((source/'manifest.json').read_text())
    for name,expected in manifest.items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==expected,name
    architecture=json.loads((package/'architecture-verification.json').read_text())
    assert architecture['complete'] and architecture['steps_checked']==4151
    assert architecture['parent_loader_arguments_matched_all_steps'] and architecture['all_validation_full_depth']
    assert architecture['candidate_sha256']==manifest['candidate_medium.py']
    state=json.loads((args.output/'confirmation-results.json').read_text())
    assert state['complete'] and state['seeds']==plan['seeds']
    assert state['source_manifest']==manifest
    assert state['plan_sha256']==hashlib.sha256((package/'plan.json').read_bytes()).hexdigest()
    assert set(state['runs'])=={str(s) for s in plan['seeds']}
    losses,controls,times,control_times,savings,allocated_savings=[],[],[],[],[],[]
    individual=[]
    initial_losses={}
    for seed in plan['seeds']:
        assert state['runs'][str(seed)]['exit_code']==0
        pair=json.loads((args.output/f'seed-{seed}/pair-results.json').read_text())
        assert pair['complete'] and pair['seed']==seed and pair['world_size']==8
        assert pair['source_manifest']==manifest and pair['public_raw_dataset_hashes_verified']
        assert pair['steps']==4150 and pair['training_targets']==1905262592
        assert pair['validation_targets']==10485760 and pair['target_loss']==2.92
        assert pair['order']==plan['order_by_seed'][str(seed)]
        assert pair['source_pr']==449 and pair['control_commit']=='759d97edd2b4f0f4d4b418187639d9c417661930'
        assert pair['control_memory_instrumentation_only']
        assert len(pair['environment']['gpu_names'])==8 and all('H100' in n for n in pair['environment']['gpu_names'])
        assert set(pair['runs'])=={'control','candidate'}
        initial_losses[seed]={}
        for arm,run in pair['runs'].items():
            logs=list((args.output/f'seed-{seed}'/arm/'logs').glob('*.txt'))
            assert len(logs)==1
            result,first=verify_log(logs[0],source,manifest,seed,arm,run,plan)
            individual.append(result)
            initial_losses[seed][arm]=first
        assert initial_losses[seed]['control']==initial_losses[seed]['candidate'] and pair['initial_validation_matched']
        control,candidate=(pair['runs'][a] for a in ['control','candidate'])
        losses.append(candidate['validation_loss']);controls.append(control['validation_loss'])
        times.append(candidate['training_seconds']);control_times.append(control['training_seconds'])
        savings.append(control['training_seconds']-candidate['training_seconds'])
        allocated_savings.append(control['formal_peak_allocated_bytes']-candidate['formal_peak_allocated_bytes'])
    from scipy import stats
    import scipy
    n=len(losses)
    assert n in (4,8) and n==len(plan['seeds'])
    test=stats.ttest_1samp(losses,popmean=2.92,alternative='less')
    upper=statistics.mean(losses)+float(stats.t.ppf(.99,n-1))*statistics.stdev(losses)/math.sqrt(n)
    half=float(stats.t.ppf(.975,n-1))*statistics.stdev(savings)/math.sqrt(n)
    time_ci=[statistics.mean(savings)-half,statistics.mean(savings)+half]
    result=dict(seeds=plan['seeds'],n=n,selected_pilot_arm=plan['selected_pilot_arm'],
                source_manifest=manifest,raw_log_hashes_verified=True,embedded_sources_verified=True,
                raw_metrics_verified=True,initial_losses=initial_losses,individual_runs=individual,
                scipy_version=scipy.__version__,analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                mean_candidate_loss=statistics.mean(losses),mean_control_loss=statistics.mean(controls),
                mean_loss_delta=statistics.mean(losses)-statistics.mean(controls),
                loss_t_statistic=float(test.statistic),loss_one_sided_p=float(test.pvalue),loss_upper99=upper,
                mean_candidate_training_seconds=statistics.mean(times),mean_control_training_seconds=statistics.mean(control_times),
                mean_seconds_saved=statistics.mean(savings),seconds_saved_paired95_ci=time_ci,
                training_latency_reduction_pct=100*statistics.mean(savings)/statistics.mean(control_times),
                mean_formal_peak_allocated_bytes_saved=statistics.mean(allocated_savings),
                formal_peak_allocated_bytes_saved_range=[min(allocated_savings),max(allocated_savings)],
                individual_losses=losses,individual_seconds_saved=savings,
                target_statistically_confirmed=bool(test.pvalue<.01 and upper<=2.92),
                paired_speed_improvement_confirmed=time_ci[0]>0,
                material_loss_increase_needs_equal_loss_control=statistics.mean(losses)-statistics.mean(controls)>.001,
                record_claim=False,maintainer_merge_claim=False)
    (args.output/'statistics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
