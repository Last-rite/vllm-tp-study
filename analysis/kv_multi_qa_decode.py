"""Stage a sequence of bounded H100 QA checks and join predictions to a local answer key."""
import argparse
from collections import Counter
from pathlib import Path
import shlex
from shutil import copyfile
from statistics import mean

import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_multi_qa import words
from analysis.kv_multi_qa_h100_prior import inputs,FIT,QA,SEAL
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint


def label(i):return f'multi-qa-part{i}'
def folder(i):return PRIVATE/label(i)


def prepare():
    lock=read(SEAL);assert lock['qa']==digest(QA) and lock['fit']==digest(FIT)
    tasks=inputs('dispatch')
    assert [r['id'] for r in tasks]==[r['id'] for r in lock['arms']['development_median']]
    pairs=[[{**r,'spans':[{**s,'views':{w:s['views'][w] for w in ('A','B','Z')}} for s in r['spans']]} for r in tasks[i:i+2]]
           for i in range(0,len(tasks),2)]
    assert len(pairs)==24 and all(q[0]['request']==q[1]['request'] for q in pairs)
    thresholds={t:m['tau'] for t,m in read(FIT)['operating_points'].items()}
    model=[line for line in (OUT/'quality-inputs-0.sha256').read_text().splitlines() if '  model/' in line]
    assert len(model)==10
    for i in range(4):
        root=folder(i);root.mkdir(exist_ok=True)
        data=dict(pairs=pairs[6*i:6*i+6],thresholds=thresholds,lock=digest(SEAL),shard=i)
        atomic_json(root/'probe.json.gz',data)
        copies={name:Path('harness')/name for name in ('kv_multi_qa_gpu.py','kv_packed_prefill.py','kv_paired_run.py','kv_multi_origin.py')}
        copies.update({'multi_qa.sbatch':Path('scripts/nano5/multi_qa.sbatch'),'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py')})
        for name,file in copies.items():copyfile(file,root/name)
        manifest=''.join(f'{digest(root/name)}  {name}\n' for name in ('probe.json.gz',*copies))+'\n'.join(model)+'\n'
        (root/'checksums').write_text(manifest);(OUT/(label(i)+'-inputs.sha256')).write_text(manifest)
    print('48 wrapped targets staged in 4 bounded shards, gold key kept local')


def submit(i):
    root=folder(i);marker=root/'job';assert not marker.exists()
    if (root/'attempted').exists():raise RuntimeError('reconcile existing Slurm receipt in '+str(root/'remote'))
    if i:
        assert read(OUT/(label(i-1)+'-accounting.json'))['state']=='COMPLETED'
        assert len(read(OUT/(label(i-1)+'-answers.json'))['rows'])==12
    parent=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(parent+'/two-passage-qa-XXXXXXXX'));(root/'remote').write_text(remote+'\n')
    files=['probe.json.gz','checksums','multi_qa.sbatch','kv_multi_qa_gpu.py','kv_multi_origin.py','kv_executor.py','kv_paired_run.py','kv_packed_prefill.py']
    scp([*[root/f for f in files],'nano5:'+remote+'/'])
    (root/'attempted').write_text(remote+'\n')
    job=ssh('cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --parsable multi_qa.sbatch > submitted-id && cat submitted-id',timeout=115)
    assert job.isdigit();marker.write_text(job+'\n')
    atomic_json(OUT/(label(i)+'-submission.json'),dict(job=job,request_gpus=1,maximum_wall_seconds=360,checksums=digest(root/'checksums')))
    print(job,remote,flush=True)


def score(raw,golds):
    a=words(raw['text']).split();pairs=[]
    for ref in golds:
        b=words(ref).split();both=sum((Counter(a)&Counter(b)).values())
        pairs.append((a==b,2*both/(len(a)+len(b)) if a or b else 1.))
    return dict(em=any(v for v,_ in pairs),f1=max(f for _,f in pairs),sequence_sha256=fingerprint(raw['ids']),
                tokens=len(raw['ids']),truncated=raw['truncated'])


def publish(i):
    root=folder(i);private=root/'output.json'
    d=read(private);assert d['lock']==digest(SEAL) and d['job']==(root/'job').read_text().strip() and d['shard']==i
    key={r['id']:r['answers'] for r in inputs('reference')}
    expected=inputs('dispatch')[12*i:12*i+12]
    assert [r['id'] for r in d['rows']]==[r['id'] for r in expected]
    out=[]
    with np.load(root/'current.npz') as vectors:
        assert len(vectors)==24
        for raw,task in zip(d['rows'],expected,strict=True):
            ident=raw['id'];gold=key[ident];z=task['spans'][0]['views']['Z']['tokens']
            assert raw['request']==task['request'] and len(z)==raw['n']
            dense=score(raw['dense'],gold);arms={}
            for arm,val in raw['arms'].items():
                w,t=arm.split('/');y=vectors[ident+'/'+w];tau=read(FIT)['operating_points'][t]['tau']
                assert np.isfinite(y).all() and len(y)==sum(s['length'] for s in task['spans'])
                failures=int((y>tau).sum());assert val['failed']==failures and val['active']==len(z)-len(y)+failures
                v=score(val,gold);arms[arm]=dict(**v,failed=failures,same_tokens=v['sequence_sha256']==dense['sequence_sha256'])
            row=dict(id=ident,request=task['request'],dense=dense,arms=arms)
            if 'control' in raw:
                c=raw['control'];assert c['fresh_tokens_same'] and c['all_rows'] and c['matched_mask_first_same']
                assert max(c['fresh_error'],c['matched_mask_error'])<=c['tolerance']
                row['control']=c
            out.append(row)
    assert sum('control' in r for r in out)==1
    return dict(shard=i,lock=d['lock'],job=d['job'],gpu=d['gpu'],rows=out,peak_allocated_gib=d['peak_allocated_gib'])


def collect(i):
    root=folder(i);job=(root/'job').read_text().strip();remote=(root/'remote').read_text().strip()
    acct=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P')
    print(acct,flush=True);f=acct.split('|')
    if len(f)<5 or f[1] in ('RUNNING','PENDING','COMPLETING'):return
    assert f[0]==job
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/(label(i)+'-'+job+'.txt')])
    if f[1:3]!=['COMPLETED','0:0']:
        info=ssh('cd '+shlex.quote(remote)+' && if test -f control-failure.json; then cat control-failure.json; fi')
        atomic_json(OUT/(label(i)+'-failure.json'),dict(job=job,state=f[1],exit=f[2],gpu_seconds=int(f[3]),tres=f[4],diagnostic=info))
        raise RuntimeError(acct+' '+info)
    remote_hash=ssh('cd '+shlex.quote(remote)+' && sha256sum output.json current.npz').splitlines()
    for line in remote_hash:
        sha,name=line.split();assert name in ('output.json','current.npz')
        scp(['nano5:'+remote+'/'+name,root/name]);assert digest(root/name)==sha
    assert len(remote_hash)==2
    public=OUT/(label(i)+'-answers.json');atomic_json(public,publish(i))
    current=OUT/(label(i)+'-current.npz');copyfile(root/'current.npz',current)
    atomic_json(OUT/(label(i)+'-accounting.json'),dict(job=job,state=f[1],exit=f[2],gpu_seconds=int(f[3]),tres=f[4],
                inputs=digest(root/'checksums'),private_output=digest(root/'output.json'),files={'answers.json':digest(public),'current.npz':digest(current)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','submit','collect'));p.add_argument('--part',type=int,choices=range(4),default=0);a=p.parse_args()
    prepare() if a.stage=='prepare' else {'submit':submit,'collect':collect}[a.stage](a.part)
