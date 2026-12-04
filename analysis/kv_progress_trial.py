"""Stage, rehearse and audit the conditional follow-up. These commands submit no jobs."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_measured_queue import inputs
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json
from analysis.kv_progress_smoke import audit,load,worker as integrity_worker,token_hash
from harness.kv_progress_pilot import execute


ROOT=PRIVATE/'progress-physical'
POLICIES=('count_metadata','remaining_metadata','remaining_history')


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);original=PRIVATE/'live-pilot-0'
    router=load(original/'router.json.gz');router.pop('traces')
    allowed_keys={'id','Z','A','B','A2','B2','Ahistory','Bhistory'}
    assert set(router)=={'fit','tau','scale','mapping','cases'} and all(set(e)==allowed_keys for e in router['cases'])
    atomic_json(ROOT/'router.json.gz',router)
    for name in ('worker-0.json.gz','worker-1.json.gz','kv_live_pilot.py','kv_executor.py','kv_long_dispatch.py','kv_packed_prefill.py'):
        copyfile(original/name,ROOT/name)
    for name in ('kv_progress_queue.py','kv_progress_pilot.py'):copyfile(Path('harness')/name,ROOT/name)
    copyfile('scripts/nano5/progress_live.sbatch',ROOT/'progress_live.sbatch')
    ids,measured,_=inputs();folds=read(OUT/'queued-repair-results.json')['folds'];trials=[]
    orders=[POLICIES,POLICIES[1:]+POLICIES[:1],POLICIES[2:]+POLICIES[:2],POLICIES[::-1]]
    for ix,seed in enumerate((837101,837113,837127,837139)):
        fold=ix%2;held=[ids.index(uid) for uid in folds[fold]['heldout']];train=[j for j in range(len(ids)) if j not in held]
        rng=np.random.default_rng(seed);gap=float(measured[train].mean())/(2*.7)
        intervals=np.rint(np.cumsum(rng.exponential(gap,32))*1e6).astype(np.int64).tolist()
        trials.append(dict(seed=seed,fold=fold,heldout=held,training_ids=[ids[j] for j in train],quadratic_ms=folds[fold]['coefficients']['shape'],
              mean_interarrival_ms=gap,order=list(orders[ix]),offsets_ns=intervals,stream=rng.choice(held,32).tolist()))
    plan=dict(kind='H100',protocol=digest(OUT/'progress-h100-design.md'),families=ids,ns_per_ms=1000000,warmup=4,trials=trials)
    atomic_json(ROOT/'progress-plan.json',plan);atomic_json(OUT/'progress-h100-plan.json',plan)
    names=['router.json.gz','worker-0.json.gz','worker-1.json.gz','kv_live_pilot.py','kv_executor.py','kv_packed_prefill.py','kv_long_dispatch.py',
           'kv_progress_queue.py','kv_progress_pilot.py','progress_live.sbatch','progress-plan.json']
    model=[s for s in (original/'checksums').read_text().splitlines() if '  model/' in s];assert len(model)==10
    manifest=''.join(digest(ROOT/n)+'  '+n+'\n' for n in names)+'\n'.join(model)+'\n';(ROOT/'checksums').write_text(manifest);(OUT/'progress-h100-inputs.sha256').write_text(manifest)
    return plan


def cpu(rank,requests,replies,root):integrity_worker(rank,requests,replies,root/f'worker-{rank}.json.gz')


def summarize(plan,raw,router):
    assert raw['kind']==plan['kind'] and len(raw['blocks'])==12
    expected=read(OUT/'row-history-lock.json')['arms']['development_median']['rows'];flags=read(OUT/'physical-swap-device-0.json')['rows']
    assert [e['id'] for e in expected]==[e['id'] for e in flags]==plan['families'];mapping=router['mapping'];checks=[];stats={}
    assert [e['id'] for e in router['cases']]==plan['families']
    calibration=read(OUT/'queued-repair-results.json')['folds']
    signatures=[token_hash(e['Z']['tokens']) for e in router['cases']] if plan['kind']=='CPU token integrity' else None
    if signatures is None:assert len({r['uuid'] for r in raw['workers']})==2 and raw['job']
    for i,trial in enumerate(plan['trials']):
        fold=calibration[trial['fold']]
        assert {plan['families'][f] for f in trial['heldout']}==set(fold['heldout'])
        assert set(trial['stream'])<=set(trial['heldout'])
        assert set(trial['training_ids'])==set(plan['families'])-set(fold['heldout'])
        assert len(trial['order'])==3 and set(trial['order'])==set(POLICIES)
        linear,quadratic=fold['coefficients']['shape']
        assert [linear,quadratic]==trial['quadratic_ms']
        expected_ns=[]
        for f in trial['stream']:
            k=len(router['cases'][f]['Z']['tokens'])/1000
            expected_ns.append(max(1,round(plan['ns_per_ms']*max(1,linear*k+quadratic*k*k))))
        group={}
        for j,arm in enumerate(trial['order']):
            b=raw['blocks'][i*3+j];assert (b['seed'],b['fold'],b['arm'])==(trial['seed'],trial['fold'],arm)
            assert b['queue_rule']==('count' if arm=='count_metadata' else 'remaining')
            rows=b['rows'];assert [r['f'] for r in rows]==trial['stream'] and [r['scheduled'] for r in rows]==trial['offsets_ns']
            assert [r['estimated_ns'] for r in rows]==expected_ns
            idx='mse' if arm=='remaining_history' else 'signed_metadata';choices=[r['choices'][idx]^m for r,m in zip(expected,mapping,strict=True)]
            checks.append(audit(b,choices,signatures))
            if signatures is None:
                for r in rows:
                    f=r['f'];w='AB'[r['worker']^mapping[f]]
                    assert r['result']['active']==flags[f]['flags'][w]['active'] and isinstance(r['result']['token'],int)
            kept=rows[plan['warmup']:];tail=lambda xs:float(np.quantile(xs,.95))
            group[arm]=dict(scored=len(kept),p95_ms=tail([(r['received']-r['scheduled'])*1e-6 for r in kept]),
                    p50_ms=float(np.median([(r['received']-r['scheduled'])*1e-6 for r in kept])),
                    p95_dispatch_late_ms=tail([(r['decision']-r['scheduled'])*1e-6 for r in kept]),
                    mean_queue_to_start_ms=mean((r['worker_start']-r['dispatched'])*1e-6 for r in kept),
                    mean_service_ms=mean((r['worker_end']-r['worker_start'])*1e-6 for r in kept),
                    intended_rps=(len(kept)-1)*1e9/(kept[-1]['scheduled']-kept[0]['scheduled']),
                    observed_rps=(len(kept)-1)*1e9/(kept[-1]['dispatched']-kept[0]['dispatched']))
        stats[str(trial['seed'])]=group
    result=dict(kind=raw['kind'],blocks=len(checks),decisions_verified=sum(c['decisions_verified'] for c in checks),
                cpu_digest_checks=sum(c['digest_checks'] for c in checks),per_block=checks,
                independently_verified_forecasts=sum(len(b['rows']) for b in raw['blocks']),
                gpu_active_row_checks=0 if signatures else sum(len(b['rows']) for b in raw['blocks']))
    if signatures is None:
        result.update(trials=stats,paired_p95_ms={k:dict(queue=v['count_metadata']['p95_ms']-v['remaining_metadata']['p95_ms'],
                      history=v['remaining_metadata']['p95_ms']-v['remaining_history']['p95_ms']) for k,v in stats.items()})
    return result


def smoke():
    plan=deepcopy(read(ROOT/'progress-plan.json'));router=load(ROOT/'router.json.gz');plan['kind']='CPU token integrity';plan['ns_per_ms']=40
    for t in plan['trials']:
        # Functional speed and branch coverage on CPU are independent of GPU service load.
        t['offsets_ns']=[(i//8)*75_000_000+(i%8)*100_000 for i in range(len(t['stream']))]
    path=ROOT/'progress-local-rehearsal.json';raw=execute(plan,router,cpu,ROOT,path);result=summarize(plan,raw,router)
    result.update(hardware_plan=digest(ROOT/'progress-plan.json'),runtime_sources=digest(ROOT/'checksums'),local_trace=digest(path));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('prepare','smoke','report'));parser.add_argument('--raw',type=Path);a=parser.parse_args()
    if a.stage=='prepare':print(len(prepare()['trials']),'paired arrival trials staged')
    elif a.stage=='smoke':
        d=smoke();atomic_json(OUT/'progress-h100-rehearsal.json',d);print(d['kind'],d['blocks'],d['decisions_verified'],d['cpu_digest_checks'])
    else:
        if not a.raw:parser.error('provide the collected raw GPU report with --raw')
        d=summarize(read(ROOT/'progress-plan.json'),read(a.raw),load(ROOT/'router.json.gz'));d['raw_sha256']=digest(a.raw);atomic_json(OUT/'progress-h100-result.json',d);print(d['paired_p95_ms'])
