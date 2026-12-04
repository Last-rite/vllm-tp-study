"""Lock long-prompt service inputs, collect single-device physical timings, and score route decisions."""
import argparse
from pathlib import Path
import shlex
from shutil import copyfile
from statistics import mean,median

import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_row_history import cohorts


def prepare(i):
    _,test=cohorts();lock=read(OUT/'row-history-lock.json')['arms']['development_median']
    assert [e['id'] for e in test]==[r['id'] for r in lock['rows']]
    assert read(OUT/'row-history-results.json')['arms']['development_median']['passes_gate']
    skip=set()
    if i:
        earlier=read(OUT/'long-service-0.json')
        skip={r['id'] for r in earlier['rows']}
        assert len(skip)<len(test) and 'failed_control' not in earlier
    raw=[]
    with np.load(OUT/'row-history-device-reveal-scores.npz') as scores:
        for j,e in enumerate(test):
            if e['id'] in skip:continue
            flip=int(fingerprint('long-service-counterbalance',e['id'])[-1],16)%2
            a,b=('BAB','ABA') if flip else ('ABA','BAB')
            raw.append(dict(id=e['id'],length=e['length'],views={w:e['views'][w] for w in ('A','B','Z')},
                failed={w:(scores[e['id']+'/'+w]>lock['threshold']).tolist() for w in 'AB'},fresh_control=j==0,order=[a,b,b,a]))
    root=PRIVATE/f'long-service-{i}';root.mkdir(exist_ok=True);atomic_json(root/'probe.json.gz',dict(families=raw,threshold=lock['threshold']))
    files={'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py'),'kv_long_service.py':Path('harness/kv_long_service.py'),
          'kv_packed_prefill.py':Path('harness/kv_packed_prefill.py'),'long_service.sbatch':Path('scripts/nano5/long_service.sbatch')}
    for n,p in files.items():copyfile(p,root/n)
    model=[x for x in (OUT/'quality-inputs-0.sha256').read_text().splitlines() if '  model/' in x]
    assert len(model)==10
    checks=''.join(f'{digest(root/n)}  {n}\n' for n in ['probe.json.gz',*files])+'\n'.join(model)+'\n'
    (root/'checksums').write_text(checks);(OUT/f'long-service-{i}-inputs.sha256').write_text(checks)
    print(len(raw),'families')


def submit(i):
    root=PRIVATE/f'long-service-{i}';assert not (root/'job').exists()
    base=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(base+'/overnight-long-service-XXXXXXXX'));(root/'remote').write_text(remote+'\n')
    scp([*[root/n for n in ('checksums','probe.json.gz','kv_executor.py','kv_packed_prefill.py','kv_long_service.py','long_service.sbatch')],'nano5:'+remote+'/'])
    job=ssh('cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --parsable long_service.sbatch > submitted-id && cat submitted-id')
    assert job.isdigit();(root/'job').write_text(job+'\n');print(job)


def collect(i):
    root=PRIVATE/f'long-service-{i}';remote=(root/'remote').read_text().strip();job=(root/'job').read_text().strip()
    acct=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P');print(acct)
    f=acct.split('|')
    if len(f)<5 or f[1] in ('PENDING','RUNNING','COMPLETING'):return
    assert f[0]==job
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/f'long-service-{i}-{job}.txt'])
    has=ssh('cd '+shlex.quote(remote)+' && if test -f service.json; then sha256sum service.json; else echo missing; fi').split()[0]
    if has!='missing':
        dst=OUT/f'long-service-{i}.json';scp(['nano5:'+remote+'/service.json',dst]);assert digest(dst)==has
    atomic_json(OUT/f'long-service-{i}-accounting.json',dict(job=job,state=f[1],exit=f[2],gpu_seconds=int(f[3]),sha256=has,tres=f[4]))
    if f[1:3]!=['COMPLETED','0:0']:raise RuntimeError(acct)


def triplet_gaps(groups,metric):
    samples=[];repeats=[]
    for first,mid,last in groups:
        assert first['worker']==last['worker']!=mid['worker']
        sgn=1 if first['worker']=='A' else -1
        samples.append(sgn*((first[metric]+last[metric])/2-mid[metric]))
        repeats.append((first[metric]-last[metric])/2)
    return samples,repeats


def analyze():
    lock=read(OUT/'row-history-lock.json')['arms']['development_median']
    rules={r['id']:r['choices'] for r in lock['rows']}
    files=sorted(OUT.glob('long-service-[01].json'));chunks=[read(p) for p in files]
    assert not any('failed_control' in c for c in chunks)
    rows=[r for d in chunks for r in d['rows']]
    assert len(set(r['id'] for r in rows))==len(rows)
    assert set(rules)=={r['id'] for r in rows} and len(rows)==17
    out={}
    for metric in ('wall_ms','cuda_ms'):
        by={}
        for r in rows:
            assert all(d['disagree']==0 for d in r['flags'].values())
            samples,repeats=triplet_gaps(r['samples'],metric)
            assert len(samples)==4
            by[r['id']]=dict(gap=median(samples),mean_gap=mean(samples),first=median(samples[:2]),last=median(samples[2:]),
                              half_repeat=median(abs(v) for v in repeats),triplet_gaps=samples)
        effects={}
        for arm in ('signed_metadata','row_metadata','l1','shuffled'):
            a=[rules[k][arm] for k in by];b=[rules[k]['mse'] for k in by]
            mult=np.array(b)-np.array(a)  # A cost minus B cost times selected direction.
            diff=mult*np.array([x['gap'] for x in by.values()])
            noise=np.abs(mult)*np.array([x['half_repeat'] for x in by.values()])
            rng=np.random.default_rng(31859)
            null=(rng.choice([-1.,1.],size=(100000,len(by)))*noise).mean(axis=1)
            floor=float(np.quantile(abs(null),.95))
            halves=[float(np.mean(mult*np.array([x[k] for x in by.values()]))) for k in ('first','last')]
            eff=paired(diff.tolist());wins=int((diff>0).sum());losses=int((diff<0).sum())
            effects[arm]=dict(savings_ms=eff,switches=int(np.count_nonzero(mult)),wins=wins,losses=losses,
                halves_ms=halves,using_mean_triplet_ms=float(np.mean(mult*np.array([x['mean_gap'] for x in by.values()]))),
                null_floor_ms=floor,gate=eff['family_bootstrap_95'][0]>floor and wins+losses>=4 and min(halves)>0)
        out[metric]=dict(effects=effects,median_abs_family_donor_gap_ms=median(abs(r['gap']) for r in by.values()),rows=by)
    return dict(protocol=digest(OUT/'long-service-protocol.md'),timings={p.name:digest(p) for p in files},
                policy=digest(OUT/'row-history-lock.json'),families=len(rows),metrics=out,
                passes_two_device_gate=out['wall_ms']['effects']['signed_metadata']['gate'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','submit','collect','report'));p.add_argument('--part',type=int,choices=(0,1),default=0);a=p.parse_args()
    if a.stage=='report':
        d=analyze();atomic_json(OUT/'long-service-result.json',d);print(d['metrics']['wall_ms']['effects'])
    else:{'prepare':prepare,'submit':submit,'collect':collect}[a.stage](a.part)
