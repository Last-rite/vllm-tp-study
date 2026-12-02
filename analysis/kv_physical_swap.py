"""Physical device crossover controls and paired, measured routing effects."""
import argparse
from pathlib import Path
import shlex
from shutil import copyfile
from statistics import mean,median

import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_long_service import triplet_gaps
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows


def prepare():
    assert read(OUT/'long-service-result.json')['passes_two_device_gate']
    root=PRIVATE/'physical-swap';root.mkdir(exist_ok=True)
    previous=PRIVATE/'long-service-0'
    for name in ('probe.json.gz','kv_executor.py','kv_long_service.py','kv_packed_prefill.py'):copyfile(previous/name,root/name)
    for name,src in [('kv_physical_swap.py','harness'),('physical_swap.sbatch','scripts/nano5')]:copyfile(Path(src)/name,root/name)
    assert len(private_rows(root/'probe.json.gz')['families'])==17
    model=[l for l in (previous/'checksums').read_text().splitlines() if '  model/' in l]
    files=['probe.json.gz','kv_executor.py','kv_long_service.py','kv_packed_prefill.py','kv_physical_swap.py','physical_swap.sbatch']
    text=''.join(f'{digest(root/n)}  {n}\n' for n in files)+'\n'.join(model)+'\n'
    (root/'checksums').write_text(text);(OUT/'physical-swap-inputs.sha256').write_text(text)


def submit():
    root=PRIVATE/'physical-swap';assert not (root/'job').exists()
    base=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(base+'/overnight-physical-swap-XXXXXXXX'));(root/'remote').write_text(remote+'\n')
    scp([*[root/n for n in ('checksums','probe.json.gz','kv_executor.py','kv_packed_prefill.py','kv_long_service.py','kv_physical_swap.py','physical_swap.sbatch')],'nano5:'+remote+'/'])
    job=ssh('cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --parsable physical_swap.sbatch > submitted-id && cat submitted-id')
    assert job.isdigit();(root/'job').write_text(job+'\n');print(job)


def collect():
    root=PRIVATE/'physical-swap';remote=(root/'remote').read_text().strip();job=(root/'job').read_text().strip()
    acct=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P');print(acct)
    f=acct.split('|')
    if len(f)<5 or f[1] in ('PENDING','RUNNING','COMPLETING'):return
    assert f[0]==job and 'gres/gpu=2' in f[4]
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/f'physical-swap-{job}.txt'])
    record={}
    for rank in range(2):
        n=f'device-{rank}.json'
        sha=ssh('cd '+shlex.quote(remote)+' && if test -f '+n+'; then sha256sum '+n+'; else echo missing; fi').split()[0]
        if sha!='missing':
            dst=OUT/('physical-swap-'+n);scp(['nano5:'+remote+'/'+n,dst]);assert digest(dst)==sha;record[n]=sha
    atomic_json(OUT/'physical-swap-accounting.json',dict(job=job,state=f[1],exit=f[2],wall_seconds=int(f[3]),gpu_seconds=int(f[3])*2,tres=f[4],files=record))
    if f[1:3]!=['COMPLETED','0:0']:raise RuntimeError(acct)


def report():
    devices=[read(OUT/f'physical-swap-device-{rank}.json') for rank in range(2)]
    assert len({d['uuid'] for d in devices})==2 and all(d.get('failed_control') is None for d in devices)
    lock=read(OUT/'row-history-lock.json')['arms']['development_median']
    rules={r['id']:r['choices'] for r in lock['rows']}
    for rank,d in enumerate(devices):
        assert d['rank']==rank and list(rules)==[r['id'] for r in d['rows']]
        assert all(f['disagree']==0 for r in d['rows'] for f in r['flags'].values())
    estimates={}
    for metric in ('wall_ms','cuda_ms'):
        family={};all_null=[]
        for a,b in zip(*(d['rows'] for d in devices)):
            ga,na=triplet_gaps(a['samples'],metric);gb,nb=triplet_gaps(b['samples'],metric)
            fixed=[[],[]];null=[]
            for g,h in zip(a['samples'],b['samples']):
                for left,right in zip(g,h):
                    assert left['worker']!=right['worker']
                    d=left[metric]-right[metric]
                    fixed[0 if left['worker']=='A' else 1].append(d if left['worker']=='A' else -d)
            for x,y in zip(a['same_device_controls'],b['same_device_controls']):
                assert x['worker']==y['worker'];null.append(x[metric]-y[metric])
            all_null.extend(null)
            g0=median(ga);g1=median(gb)
            family[a['id']]=dict(gap=(g0+g1)/2,by_card=[g0,g1],
                 by_half=[(median(ga[i:i+2])+median(gb[i:i+2]))/2 for i in (0,2)],
                 by_mapping=[median(xs) for xs in fixed],same_donor_cross_card_ms=null,
                 noise=(median(abs(x) for x in na)+median(abs(x) for x in nb))/2)
        effects={}
        for arm in ('signed_metadata','row_metadata','l1','shuffled'):
            sign=np.array([rules[k]['mse']-rules[k][arm] for k in family])
            delta=sign*np.array([r['gap'] for r in family.values()])
            noise=abs(sign)*np.array([r['noise'] for r in family.values()])
            rng=np.random.default_rng(31859);floor=float(np.quantile(abs((rng.choice([-1.,1.],size=(100000,len(sign)))*noise).mean(axis=1)),.95))
            summary=paired(delta.tolist());win=int((delta>0).sum());loss=int((delta<0).sum())
            sensitivity={k:[float(np.mean(sign*np.array([r[k][j] for r in family.values()]))) for j in range(2)] for k in ('by_card','by_half','by_mapping')}
            gate=summary['family_bootstrap_95'][0]>floor and min(sensitivity['by_card']+sensitivity['by_half'])>0 and win+loss>=4
            effects[arm]=dict(savings_ms=summary,switches=int(np.count_nonzero(sign)),wins=win,losses=loss,noise_floor_ms=floor,passes=gate,**sensitivity)
        estimates[metric]=dict(effects=effects,same_donor_bias_ms=median(all_null),median_abs_card_gap_difference_ms=median(abs(r['by_card'][0]-r['by_card'][1]) for r in family.values()),family=family)
    return dict(protocol=digest(OUT/'physical-swap-protocol.md'),accounting=digest(OUT/'physical-swap-accounting.json'),families=len(rules),
              two_device_replication=estimates['wall_ms']['effects']['signed_metadata']['passes'],metrics=estimates)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','submit','collect','report'));a=p.parse_args()
    if a.action=='report':
        d=report();atomic_json(OUT/'physical-swap-result.json',d);print(d['metrics']['wall_ms']['effects'])
    else:{'prepare':prepare,'submit':submit,'collect':collect}[a.action]()
