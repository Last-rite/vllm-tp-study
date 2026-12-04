"""Prepare and score the two-device IPC pilot with frozen, causal model features."""
import argparse
from pathlib import Path
import shlex
from shutil import copyfile
from statistics import mean

import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_dispatch_cost import prepared
from analysis.kv_measured_queue import inputs,destination
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint,private_rows
from analysis.kv_rag_row_history import cohorts


def prepare(part):
    assert read(OUT/'physical-swap-result.json')['two_device_replication']
    if part:
        assert read(OUT/'live-pilot-0-summary.json')['all_three_p95_positive']
    ready,_=prepared('original');_,test=cohorts()
    lock=read(OUT/'row-history-lock.json');fit=lock['arms']['development_median'];tau=fit['threshold']
    root=PRIVATE/f'live-pilot-{part}';root.mkdir(exist_ok=True)
    ids,physical,_=inputs();assert ids==[e['id'] for e in test] and len(ready)==len(test)
    mapping=[(int(fingerprint('online-origin-assignment',id)[-1],16)%2)^part for id in ids]
    traces=[];service=float(physical.mean())
    for i in range(3):
        seed=72631+i+part*3;rng=np.random.default_rng(seed)
        ts=np.rint(np.cumsum(rng.exponential(service/(2*.70),64))*1.e6).astype(np.int64)
        arms=['mse','signed_metadata']
        if (int(fingerprint('first-live-order')[-1],16)+i+part)%2:arms.reverse()
        traces.append(dict(seed=seed,arrival_ns=ts.tolist(),families=rng.integers(0,17,64).tolist(),order=arms))
    router=[];residents=[[],[]]
    with np.load(OUT/'row-history-device-history-scores.npz') as history:
        for j,e in enumerate(test):
            v=e['views'];n=e['length']
            row={w:v[w] for w in ('A','B','A2','B2')};row.update(id=e['id'],Z=dict(v['Z'],length=n))
            for rank in (0,1):
                w='AB'[rank^mapping[j]]
                row[w+'history']=history[e['id']+'/'+w].tolist()
                residents[rank].append(dict(v[w],length=n))
            router.append(row)
    minimal=dict(models={'mse':fit['models']['mse']},signed_metadata=fit['signed_metadata'])
    atomic_json(root/'router.json.gz',dict(cases=router,traces=traces,tau=tau,scale=lock['scales'][0],fit=minimal,mapping=mapping))
    for rank in (0,1):atomic_json(root/f'worker-{rank}.json.gz',dict(donors=residents[rank],tau=tau))
    files={'live_pilot.sbatch':Path('scripts/nano5/live_pilot.sbatch'),'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py')}
    for n in ('kv_live_pilot.py','kv_packed_prefill.py','kv_long_dispatch.py'):files[n]=Path('harness')/n
    for n,p in files.items():copyfile(p,root/n)
    names=['router.json.gz','worker-0.json.gz','worker-1.json.gz',*files]
    model=[l for l in (OUT/'quality-inputs-0.sha256').read_text().splitlines() if '  model/' in l]
    text=''.join(f'{digest(root/n)}  {n}\n' for n in names)+'\n'.join(model)+'\n'
    (root/'checksums').write_text(text);(OUT/f'live-pilot-{part}-inputs.sha256').write_text(text)
    atomic_json(OUT/f'live-pilot-{part}-trace.json',dict(protocol=digest(OUT/'live-pilot-protocol.md'),ids=ids,mapping=mapping,
                traces=traces,service_for_arrival_ms=service,offered_load=.70))


def submit(part):
    root=PRIVATE/f'live-pilot-{part}';assert not (root/'job').exists()
    base=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(base+'/overnight-live-XXXXXXXX'));(root/'remote').write_text(remote+'\n')
    scp([*[p for p in sorted(root.iterdir()) if p.name not in ('remote','job')],'nano5:'+remote+'/'])
    job=ssh('cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --parsable live_pilot.sbatch > submitted-id && cat submitted-id')
    assert job.isdigit();(root/'job').write_text(job+'\n');print(job)


def collect(part):
    root=PRIVATE/f'live-pilot-{part}';remote=(root/'remote').read_text().strip();job=(root/'job').read_text().strip()
    acct=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P');print(acct)
    f=acct.split('|')
    if len(f)<5 or f[1] in ('PENDING','RUNNING','COMPLETING'):return
    assert f[0]==job and 'gres/gpu=2' in f[4]
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/f'live-pilot-{part}-{job}.txt'])
    sha=ssh('cd '+shlex.quote(remote)+' && if test -f live-result.json; then sha256sum live-result.json; else echo missing; fi').split()[0]
    if sha!='missing':
        p=OUT/f'live-pilot-{part}-raw.json';scp(['nano5:'+remote+'/live-result.json',p]);assert sha==digest(p)
    atomic_json(OUT/f'live-pilot-{part}-accounting.json',dict(job=job,state=f[1],exit=f[2],gpu_seconds=2*int(f[3]),tres=f[4],sha256=sha))
    if f[1:3]!=['COMPLETED','0:0']:raise RuntimeError(acct)


def summarize(part):
    from collections import deque
    raw=read(OUT/f'live-pilot-{part}-raw.json');trace=read(OUT/f'live-pilot-{part}-trace.json')
    assert len(raw['blocks'])==6 and len({s['uuid'] for s in raw['workers']})==2
    _,s,choices=inputs();expected=read(OUT/'physical-swap-device-0.json')['rows']
    traces={r['seed']:r for r in trace['traces']};mapping=trace['mapping'];group={};route_times={}
    for b in raw['blocks']:
        seed=b['seed'];arm=b['arm'];rows=b['rows'];sched=traces[seed]
        assert [r['f'] for r in rows]==sched['families'] and [r['scheduled'] for r in rows]==sched['arrival_ns']
        assert [r['ix'] for r in rows]==list(range(64))
        stations=[deque(),deque()];predicted=[];actual=[];coincide=[]
        for r in rows:
            f=r['f'];rank=r['rank'];logical=r['logical'];relative=r['scheduled']*1e-6
            assert logical==rank^mapping[f] and r['active']==expected[f]['flags']['AB'[logical]]['active']
            assert r['scheduled']<=r['decision_start']<=r['decided']<=r['worker_start']<=r['worker_end']<=r['received']
            if r['depths'][0]==r['depths'][1]:
                assert r['tie_choice']==choices[arm][f] and logical==r['tie_choice']
            else:assert r['tie_choice'] is None and rank==int(r['depths'][0]>r['depths'][1])
            for q in stations:
                while q and q[0]<=relative:q.popleft()
            pr=destination(tuple(map(len,stations)),int(choices[arm][f])^mapping[f],True)
            finish=max(relative,stations[pr][-1] if stations[pr] else relative)+s[f,pr,pr^mapping[f]]
            stations[pr].append(finish)
            predicted.append(finish-relative);actual.append((r['received']-r['scheduled'])*1.e-6)
            coincide.append(int(rank==pr))
        keep=rows[8:];tt=actual[8:];preds=predicted[8:];timing=[(r['decided']-r['decision_start'])*1e-3 for r in keep if r['tie_choice'] is not None]
        route_times.setdefault(arm,[]).extend(timing)
        group.setdefault(str(seed),{})[arm]=dict(requests=len(rows),scored=len(keep),mean_ms=mean(tt),p50_ms=float(np.median(tt)),p95_ms=float(np.quantile(tt,.95)),
            mean_service_ms=mean((r['worker_end']-r['worker_start'])*1e-6 for r in keep),mean_preworker_wait_ms=mean((r['worker_start']-r['decided'])*1e-6 for r in keep),
            simulated_p95_ms=float(np.quantile(preds,.95)),simulated_route_agreement=mean(coincide[8:]),tie_fraction=len(timing)/len(keep),
            p95_dispatch_lateness_ms=float(np.quantile([(r['decision_start']-r['scheduled'])*1e-6 for r in keep],.95)),
            intended_offered_rps=1e9*(len(keep)-1)/(keep[-1]['scheduled']-keep[0]['scheduled']),
            actual_offered_rps=1e9*(len(keep)-1)/(keep[-1]['decided']-keep[0]['decided']))
    diffs={seed:{k:arms['signed_metadata'][k]-arms['mse'][k] for k in ('p95_ms','p50_ms','mean_ms','mean_service_ms','simulated_p95_ms')} for seed,arms in group.items()}
    cpu={a:dict(ties=len(xs),p50_us=float(np.median(xs)),p95_us=float(np.quantile(xs,.95))) for a,xs in route_times.items()}
    return dict(protocol=digest(OUT/'live-pilot-protocol.md'),raw=digest(OUT/f'live-pilot-{part}-raw.json'),seeds=group,
                paired_savings=diffs,mean_paired_p95_saving_ms=mean(d['p95_ms'] for d in diffs.values()),
                all_three_p95_positive=all(d['p95_ms']>0 for d in diffs.values()),router_cpu=cpu)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','submit','collect','report'));p.add_argument('--part',type=int,choices=(0,1),default=0);a=p.parse_args()
    if a.stage=='report':
        d=summarize(a.part);atomic_json(OUT/f'live-pilot-{a.part}-summary.json',d);print(d['paired_savings'],d['router_cpu'])
    else:{'prepare':prepare,'submit':submit,'collect':collect}[a.stage](a.part)
