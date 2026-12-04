"""Sealed target-cluster probability samples and budgeted H100 census of a frozen routing path."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import shlex
from shutil import copyfile
import tarfile
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_downstream_terms import ROOT,POP
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_long_downstream import FROZEN,PRED
from analysis.kv_onpolicy import TAU
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint,private_rows
from analysis.kv_path_pairing_diagnostic import known_ids
from analysis.kv_trace_census import renderer

PROTO=OUT/'paired-path-census-protocol.md'
SEAL=OUT/'paired-path-census-design.json'
BUDGET=1440


def frame(pairs):
    by=defaultdict(list)
    for k,v in pairs.items():by[v['target']].append(k)
    strata=defaultdict(list)
    for h,ids in by.items():
        longest=max(max(pairs[k]['origin_size'],pairs[k]['target_size']) for k in ids)
        p=sum(pairs[k]['positive'] for k in ids);n=sum(pairs[k]['negative'] for k in ids)
        sign='positive' if not n else 'negative' if not p else 'both'
        size='short' if longest<=6144 else 'middle' if longest<=12288 else 'long'
        strata[size+'/'+sign].append(h)
    for k,items in strata.items():items.sort(key=lambda h:fingerprint('paired-target-sample-v1',h))
    return by,strata


def sample(strata,n):
    N=sum(map(len,strata.values()))
    if n>=N:return {k:len(v) for k,v in strata.items()}
    exact={k:n*len(v)/N for k,v in strata.items()}
    quota={k:min(len(v),max(2,int(exact[k]))) for k,v in strata.items()}
    while sum(quota.values())<n:
        k=max((k for k in strata if quota[k]<len(strata[k])),key=lambda k:(exact[k]-quota[k],k));quota[k]+=1
    while sum(quota.values())>n:
        k=max((k for k in strata if quota[k]>2),key=lambda k:(quota[k]-exact[k],k));quota[k]-=1
    return quota


def design():
    a=read(POP)['pairs'];by,groups=frame(a);known,_=known_ids()
    all_ids=set(known)&set(a)
    old=np.load(OUT/'downstream-device-reveal-scores.npz')
    short=sorted([k[:-2] for k in old.files if k.endswith('/A')],key=lambda k:fingerprint('paired-census-short-check',k))[:24];old.close()
    subset=[]
    for shard in (0,1):
        with np.load(OUT/f'downstream-long{shard}-device-reveal-scores.npz') as f:subset.extend(k[:-2] for k in f.files if k.endswith('/A'))
    long=sorted(subset,key=lambda k:fingerprint('paired-census-long-check',k))[:24]
    assert set(short+long)<=all_ids
    levels=[64,1024,2048,4096,len(by)]
    quotas={str(n):sample(groups,n) for n in levels};ordering=[];seen=set()
    for n in levels:
        new={h for k,v in groups.items() for h in v[:quotas[str(n)][k]]}
        assert new>=seen and len(new)==n
        ordering+=sorted(new-seen,key=lambda h:fingerprint('paired-census-work-order',h));seen=new
    obj=dict(protocol=digest(PROTO),population=digest(POP),control_fit=digest(FROZEN),targets=len(by),
             frame_sha256=fingerprint(groups),quotas=quotas,ordering=ordering,short_control=short,long_control=long)
    if SEAL.exists():assert read(SEAL)==obj
    else:atomic_json(SEAL,obj)
    return obj


def cost(picks,by,a):
    targets=sum(a[by[h][0]]['target_size'] for h in picks);source={};target={}
    for h in picks:
        for k in by[h]:
            r=a[k];source[r['origin']]=r['origin_size'];target[h]=r['target_size']
    # Independent source replay is a conservative upper estimate; the runner reuses earlier targets as sources.
    lengths=list(source.values())+list(target.values())
    return dict(prompts=len(lengths),tokens=sum(lengths),work_units=sum(v*(1+v/8192) for v in lengths),
                distinct_sources=len(source),targets=len(picks),target_tokens=targets,pairs=sum(len(by[h]) for h in picks))


def folder(kind):return PRIVATE/('paired-census-'+kind)


def prepare(kind):
    d=design();a=read(POP)['pairs'];by,groups=frame(a);base=d['ordering']
    if kind=='pilot':
        n=64;picks=list(dict.fromkeys(base[:n]+[a[k]['target'] for k in d['short_control']+d['long_control']]))
        wall=4;soft=180
    else:
        calibration=read(OUT/'paired-census-pilot-evaluation.json');assert calibration['passes']
        receipt=read(OUT/'paired-census-pilot-accounting.json')
        charge=receipt['gpu_seconds'];remaining=BUDGET-charge;wall=(remaining-40)//60
        candidates=[int(x) for x in d['quotas'] if int(x)>=1024]
        speed=calibration['estimated_work_rate'];allow=wall*60-40
        estimates={i:1.25*cost(base[:i],by,a)['work_units']/speed+25 for i in candidates}
        viable=[n for n in candidates if estimates[n]<=allow]
        if not viable:
            atomic_json(OUT/'paired-census-choice.json',dict(eligible=False,remaining_s=remaining,estimates=estimates));return
        n=max(viable);picks=base[:n];soft=allow
        atomic_json(OUT/'paired-census-choice.json',dict(eligible=True,n=n,pilot=digest(OUT/'paired-census-pilot-evaluation.json'),
                   budget_gpu_seconds=BUDGET,pilot_gpu_seconds=charge,predicted_s=estimates,wall_minutes=wall))
    local=folder(kind);local.mkdir(parents=True,exist_ok=True)
    spec=OUT/f'paired-census-{kind}-selection.json';stats=cost(picks,by,a)
    selection=dict(design=digest(SEAL),nominal=n,targets=picks,cost=stats,wall_minutes=wall,soft_limit=soft)
    if spec.exists():assert read(spec)==selection
    else:atomic_json(spec,selection)
    parts=private_rows(ROOT/'parts.json.gz');keys=[k for h in picks for k in by[h]]
    if kind=='pilot':assert set(d['short_control']+d['long_control'])<=set(keys)
    wanted={a[k][s] for k in keys for s in ('origin','target')}
    sizes=source_lengths(read(OUT/'rag-residency.json'));_,component,_=renderer({},sizes)
    needed=sorted({int(i) for h in wanted for i in parts[h]})
    tok={k:component(k) for k in needed}
    for k in keys:
        r=a[k]
        for side in ('origin','target'):
            seq=parts[r[side]];assert sum(sizes[i] for i in seq)==r[side+'_size']
            pos=0;seen=False
            for i in seq:
                if i==r['component'] and pos==r['start_'+side]:seen=True;break
                pos+=sizes[i]
            assert seen and len(tok[r['component']])==r['n']
    rows=[[k,*[a[k][v] for v in ('origin','target','component','n','start_origin','start_target')]] for k in keys]
    packet=dict(selection_sha256=digest(spec),targets=picks,parts={h:parts[h] for h in sorted(wanted)},tokens=tok,pairs=rows,tau=TAU,soft_limit=soft)
    atomic_json(local/'population.json.gz',packet)
    files={'kv_path_census.py':Path('harness/kv_path_census.py'),'kv_long_context_labels.py':Path('harness/kv_long_context_labels.py'),
           'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py'),'kv_packed_prefill.py':Path('harness/kv_packed_prefill.py'),
           'submit.sbatch':Path('scripts/nano5/path_census.sbatch')}
    for s,p in files.items():copyfile(p,local/s)
    ref=(OUT.parent/'paired_executor/test-articles/run-513062/input-sha256').read_text().splitlines()
    checks=[f'{digest(local/s)}  {s}' for s in ['population.json.gz',*files]]
    checks.extend(l for l in ref if l.endswith(('  model/config.json','  model/model-00001-of-00005.safetensors')))
    assert len(checks)==8
    (local/'checksums').write_text('\n'.join(checks)+'\n');copyfile(local/'checksums',OUT/f'paired-census-{kind}-inputs.sha256')
    print(kind,n,'including controls',len(picks),'work',stats,'wall',wall)


def submit(kind):
    f=folder(kind);s=read(OUT/f'paired-census-{kind}-selection.json')
    assert not (f/'submit-attempt').exists()
    base=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(base+'/paired-path-'+kind+'-XXXXXXXX'))
    (f/'remote').write_text(remote+'\n')
    files=[f/n for n in ('checksums','population.json.gz','kv_path_census.py','kv_long_context_labels.py','kv_executor.py','kv_packed_prefill.py','submit.sbatch')]
    scp([*files,'nano5:'+remote+'/'])
    (f/'submit-attempt').write_text(remote+'\n')
    job=ssh('cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --parsable --time='+str(s['wall_minutes'])+' submit.sbatch > submitted-id && cat submitted-id',timeout=115)
    assert job.isdigit();(f/'job').write_text(job+'\n');print(kind,job)


def collect(kind):
    f=folder(kind);job=(f/'job').read_text().strip();remote=(f/'remote').read_text().strip();prefix='paired-census-'+kind
    acct=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P');print(acct)
    z=acct.split('|')
    if len(z)<5 or z[1] in ('RUNNING','PENDING','COMPLETING'):return
    assert z[:3]==[job,'COMPLETED','0:0']
    meta=OUT/(prefix+'-metrics.json');scp(['nano5:'+remote+'/metrics.json',meta])
    info=read(meta);assert info['job']==job and info['selection_sha256']==digest(OUT/(prefix+'-selection.json'))
    # Packaging multiple small files after allocation performs ordinary file I/O only.
    blocks=info['blocks'];assert blocks==[f'masks-{i:03}.npz' for i in range(len(blocks))]
    check=ssh('cd '+shlex.quote(remote)+' && tar cf bundle.tar '+' '.join(blocks)+' && sha256sum bundle.tar metrics.json').splitlines()
    dst=OUT/(prefix+'-masks.tar');scp(['nano5:'+remote+'/bundle.tar',dst])
    assert digest(dst)==check[0].split()[0] and digest(meta)==check[1].split()[0]
    with tarfile.open(dst) as tar:assert [x.name for x in tar.getmembers()]==blocks and all(x.isfile() for x in tar.getmembers())
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/(prefix+'-'+job+'.txt')])
    files={s:digest(OUT/(prefix+'-'+s)) for s in ('masks.tar','metrics.json','inputs.sha256')}
    atomic_json(OUT/(prefix+'-accounting.json'),dict(job=job,state=z[1],exit=z[2],gpu_seconds=int(z[3]),tres=z[4],files=files))


def masks(kind):
    prefix='paired-census-'+kind;rc=read(OUT/(prefix+'-accounting.json'));f=OUT/(prefix+'-masks.tar')
    assert digest(f)==rc['files']['masks.tar'];out={}
    from io import BytesIO
    with tarfile.open(f) as tar:
        for member in tar.getmembers():
            with np.load(BytesIO(tar.extractfile(member).read())) as z:
                for k in z.files:assert k not in out;out[k]=z[k]
    return out


def evaluate_pilot():
    d=read(SEAL);a=read(POP)['pairs'];raw=masks('pilot');known,_=known_ids();groups={}
    meta=read(OUT/'paired-census-pilot-metrics.json');sel=read(OUT/'paired-census-pilot-selection.json')
    assert meta['completed']==sel['targets'] and meta['pairs']==len(raw) and meta['target_count']==len(sel['targets'])
    for group in ('short','long'):
        n=0;bad=0;worst=0
        for k in d[group+'_control']:
            y=known[k]<=TAU;size=len(y);m=np.unpackbits(raw[k],bitorder='little',count=size).astype(bool)
            assert size==a[k]['n'];different=int((m!=y).sum());n+=size;bad+=different;worst=max(worst,different/size)
        groups[group]=dict(rows=n,flips=bad,rate=bad/n,max_pair=worst)
    # Charge startup against the pilot to obtain a conservative throughput before choosing the larger allocation.
    rate=sel['cost']['work_units']/meta['elapsed_seconds']
    out=dict(design=digest(SEAL),metrics=digest(OUT/'paired-census-pilot-metrics.json'),control=groups,
             passes=groups['short']['flips']==0 and groups['long']['rate']<=.01,estimated_work_rate=rate)
    atomic_json(OUT/'paired-census-pilot-evaluation.json',out);print(out)


def report():
    d=read(SEAL);pc=read(POP);pairs=pc['pairs'];by,groups=frame(pairs);sel=read(OUT/'paired-census-main-selection.json')
    known=masks('main');meta=read(OUT/'paired-census-main-metrics.json')
    assert meta['completed']==sel['targets'][:len(meta['completed'])] and set(known)=={k for h in meta['completed'] for k in by[h]}
    levels=[int(s) for s in d['quotas'] if int(s)<=len(meta['completed'])]
    if not levels:raise RuntimeError('No sealed sample endpoint completed')
    n=max(levels);picked=set(d['ordering'][:n]);quotas=d['quotas'][str(n)]
    f=read(FROZEN);assert f['key_order']==fingerprint(list(pairs)) and digest(PRED)==f['predictions']
    prior=dict(zip(pairs,np.load(PRED),strict=True))
    expected={h:sum(prior[k] for k in keys) for h,keys in by.items()};actual={}
    with np.load(ROOT/'signed.npz') as signed:
        for h in picked:
            actual[h]=sum(int(signed[k]@np.unpackbits(known[k],bitorder='little',count=pairs[k]['n']).astype(np.int32)) for k in by[h])
    res={};base=pc['exact_prefix_delta']+pc['exact_passage_delta']
    for estimator in ('direct','model_assisted'):
        total=base;var=0.;rows={}
        for s,lst in groups.items():
            seen=[h for h in lst if h in picked];size=len(seen);N=len(lst);assert size==quotas[s]
            residual=estimator=='model_assisted' and size<N
            v=np.array([actual[h]-(expected[h] if residual else 0.) for h in seen])
            est=v.mean()*N+(sum(expected[h] for h in lst) if residual else 0.)
            sv=(1-size/N)*np.var(v,ddof=1)*N*N/size if size<N else 0.
            total+=est;var+=sv;rows[s]=dict(population=N,sampled=size,contribution=est,se=sv**.5)
        result=total/pc['arrivals'];se=var**.5/pc['arrivals']
        res[estimator]=dict(accepted_rows_per_arrival=result,se=se,normal_95=[result-1.96*se,result+1.96*se],total=total,strata=rows)
    out=dict(selection=digest(OUT/'paired-census-main-selection.json'),targets_in_estimate=n,all_targets=len(by),full_census=n==len(by),
             actual_labeled_pairs=len(known),arrivals=pc['arrivals'],implemented_rules='dense<=6144; chunk512 thereafter',estimate=res)
    atomic_json(OUT/'paired-path-effective-coverage.json',out);print('paired-cluster',n,'/',len(by),[(k,v['accepted_rows_per_arrival'],v['normal_95']) for k,v in res.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit','collect','evaluate','report']);p.add_argument('kind',nargs='?',choices=['pilot','main']);a=p.parse_args()
    if a.action in {'prepare','submit','collect'}:{'prepare':prepare,'submit':submit,'collect':collect}[a.action](a.kind)
    elif a.action=='evaluate':evaluate_pilot()
    else:report()
