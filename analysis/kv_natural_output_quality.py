"""Stage a stratified, checked next-action fidelity evaluation for two real cached donor routes."""
import argparse,json,shlex
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from analysis.kv_cache_residency import digest,read
from analysis.kv_chronological_history import ROLES,TOKENIZER
from analysis.kv_long_agent_external import keep,observations
from analysis.kv_long_agent_replication import get_chunks
from analysis.kv_natural_close_confirmation import CHOICES
from analysis.kv_natural_decision_loss import COHORT,LAYOUT,JOINT,data
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import DIRS,OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_selective_work import TAU

PROTO=OUT/'natural-output-quality-protocol.md';STAGE='natural-output-quality';SEAL=OUT/(STAGE+'-design.json');ROOT=PRIVATE/STAGE


def prepare():
    es=data();closed={r['id']:r['choices'] for r in read(CHOICES)['rows']}
    tokenizer=Tokenizer.from_file(str(TOKENIZER));by=defaultdict(lambda:defaultdict(list))
    for e in es:by[e['shard']][e['chunk']].append(e)
    samples=defaultdict(list);labels={};files={};reasons=defaultdict(int)
    role=tokenizer.encode('\n\n[assistant]\n',add_special_tokens=False).ids
    for s,chunks in by.items():
        p=Path('..')/DIRS[s]/f'shard{s}.parquet';files[str(s)]=digest(p)
        for c,batch in get_chunks(pq.ParquetFile(p),list(chunks)):
            for e in chunks[c]:
                rec=batch[e['row']-c*256];assert rec['instance_id']==e['task']
                trace=rec['trajectory'];trace=json.loads(trace) if isinstance(trace,str) else trace
                i=e['pos'];assert trace[i]['role']=='user'
                if i+1==len(trace) or trace[i+1]['role']!='ai':reasons['no_immediate_assistant']+=1;continue
                text=(trace[i+1]['text'] or '').strip()
                content=tokenizer.encode(text,add_special_tokens=False).ids
                if len(content)<8:reasons['fewer_than_eight_response_tokens']+=1;continue
                # Recreate the sliding window backwards without requiring any distant trajectory text.
                tokens=[]
                for msg in reversed(trace[1:i+1]):
                    tag=ROLES.get(msg['role'],msg['role'])
                    part=tokenizer.encode('\n\n['+tag+']\n'+(msg['text'] or '').strip(),add_special_tokens=False).ids
                    tokens=(part+tokens)[-4096:]
                    if len(tokens)==4096:break
                assert tokens==e['views']['Z']['tokens']
                k=e['id'];labels[k]=content[:8];g='different' if closed[k]['base']!=closed[k]['close_history'] else 'same'
                samples[g].append(e)
    selections=[];groups={};priv=[]
    for g,entries in sorted(samples.items()):
        group=sorted(entries,key=lambda e:fingerprint('tool-output-fidelity-v1',e['id']))[:24];groups[g]=dict(eligible=len(entries),sample=len(group))
        for j,e in enumerate(group):
            k=e['id'];selections.append(dict(id=k,group=g,choice=closed[k],control=j==0))
            priv.append(dict(id=k,length=e['length'],gold=labels[k],views={w:e['views'][w] for w in 'ABZ'},control=j==0))
    assert set(groups)=={'same','different'} and sum(g['eligible'] for g in groups.values())+sum(reasons.values())==256
    keep(SEAL,dict(protocol=digest(PROTO),policy=digest(CHOICES),cohort=digest(COHORT),source=files,strata=groups,exclusions=dict(reasons),rows=selections))
    ROOT.mkdir(exist_ok=True);atomic_json(ROOT/'probe.json.gz',dict(design=digest(SEAL),cases=priv,tau=TAU,role=role))
    src={'kv_natural_output_quality.py':Path('harness/kv_natural_output_quality.py'),'kv_long_service.py':Path('harness/kv_long_service.py'),
         'kv_packed_prefill.py':Path('harness/kv_packed_prefill.py'),'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py')}
    for name,p in src.items():copyfile(p,ROOT/name)
    sh=Path('scripts/nano5/path_census.sbatch').read_text().replace('kv_path_census.py','kv_natural_output_quality.py').replace('kv-path-census','kv-tool-quality')
    (ROOT/'submit.sbatch').write_text(sh)
    sums=[f'{digest(ROOT/n)}  {n}' for n in ['probe.json.gz',*src,'submit.sbatch']]
    sums.extend(l for l in (OUT.parent/'paired_executor/test-articles/run-513062/input-sha256').read_text().splitlines() if l.endswith(('  model/config.json','  model/model-00001-of-00005.safetensors')))
    (ROOT/'checksums').write_text('\n'.join(sums)+'\n');copyfile(ROOT/'checksums',OUT/(STAGE+'-inputs.sha256'))
    print('fidelity sampling',groups,dict(reasons))


def submit(root=ROOT,stage=STAGE,minutes=7,*,publication=OUT):
    assert not (root/'attempt').exists()
    base=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(base+'/natural-tool-quality-XXXXXXXX'));(root/'remote').write_text(remote+'\n')
    names=[v.split('  ',1)[1] for v in (root/'checksums').read_text().splitlines() if '  model/' not in v]
    scp([*[root/n for n in ['checksums',*names]],'nano5:'+remote+'/'])
    (root/'attempt').write_text(remote+'\n')
    job=ssh('cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --time='+str(minutes)+' --parsable submit.sbatch > submitted-id && cat submitted-id',timeout=115)
    assert job.isdigit();(root/'job').write_text(job+'\n')
    atomic_json(publication/(stage+'-submission.json'),dict(job=job,request_gpus=1,maximum_wall_seconds=minutes*60,checksums=digest(root/'checksums')))
    print('natural quality',job)


def collect(root=ROOT,stage=STAGE,design=SEAL,output="quality.json",*,publication=OUT):
    remote=(root/'remote').read_text().strip();job=(root/'job').read_text().strip()
    query='sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P'
    line=ssh(query)
    if not line:
        # Nano5's default accounting window can omit a just-finished job near a date boundary.
        line=ssh(query+' -S now-2days -E now+1day')
    print(line)
    g=line.split('|')
    if len(g)<5 or g[1] in ('RUNNING','PENDING','COMPLETING'):return
    assert g[:3]==[job,'COMPLETED','0:0']
    dst=publication/(stage+'-raw.json');sha=ssh('cd '+shlex.quote(remote)+' && sha256sum '+shlex.quote(output)).split()[0]
    scp(['nano5:'+remote+'/'+output,dst]);assert digest(dst)==sha
    scp(['nano5:'+remote+'/slurm-'+job+'.log',publication/(stage+'-'+job+'.txt')])
    r=read(dst);assert r['job']==job and r['design']==digest(design) and len(r['rows'])==len(read(design)['rows'])
    receipts={'raw.json':sha,'inputs.sha256':digest(root/'checksums')}
    atomic_json(publication/(stage+'-accounting.json'),dict(job=job,state=g[1],exit=g[2],gpu_seconds=int(g[3]),tres=g[4],files=receipts))


def report():
    raw=OUT/(STAGE+'-raw.json');r=read(raw);seal=read(SEAL);assert r['design']==digest(SEAL)
    _,observed=observations('reveal',LAYOUT,data,JOINT);pooled=defaultdict(lambda:defaultdict(list));controls=[];flags=0
    for row,s in zip(r['rows'],seal['rows'],strict=True):
        k=row['id'];assert k==s['id']
        for w,v in row['arms'].items():
            y=observed[k+'/'+w]>TAU;assert int(y.sum())==v['failed'] and sha256(np.packbits(y,bitorder='little').tobytes()).hexdigest()==v['flags_sha256']
            flags+=len(y)
        if s['control']:controls.append(row['control'])
        for a in ('base','history','close_history','close_order','order'):
            v=row['arms']['AB'[s['choice'][a]]]
            assert v['tokens']==8
            pooled[a][s['group']].append([v['extra_nll'],v['sum_kl']/8,v['equal_argmax']/8,(v['correct']-v['dense_correct'])/8])
    assert len(controls)==2 and all(c['dense_repeat_max']==0 and c['next_dense_repeat']==0 for c in controls)
    for a,b in [('close_history','base'),('close_history','close_order')]:
        for g in seal['strata']:pooled[a+'_minus_'+b][g]=np.asarray(pooled[a][g])-pooled[b][g]
    weights={k:v['eligible']/sum(q['eligible'] for q in seal['strata'].values()) for k,v in seal['strata'].items()}
    names=('extra_nll_nats','dense_kl_nats','top1_agreement','gold_accuracy_change')
    rng=np.random.default_rng(547391);ix={g:rng.integers(0,v['sample'],(10000,v['sample'])) for g,v in seal['strata'].items()};stats={}
    for key,parts in pooled.items():
        xs={g:np.asarray(a) for g,a in parts.items()};mean=sum(weights[g]*v.mean(axis=0) for g,v in xs.items())
        boot=sum(weights[g]*v[ix[g]].mean(axis=1) for g,v in xs.items())
        stats[key]={n:dict(mean=float(mean[i]),repository_interval_95=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,n in enumerate(names)}
    keep(OUT/(STAGE+'-results.json'),dict(design=digest(SEAL),raw=digest(raw),hardware_flags_checked=flags,controls=controls,strata=seal['strata'],
         estimand='eligible-repository-weighted mean of eight observed-response content positions, conditional on matching the role',stats=stats))
    print('routed output quality',stats['close_history'],stats['close_history_minus_base'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','submit','collect','report']);a=ap.parse_args()
    {'prepare':prepare,'submit':submit,'collect':collect,'report':report}[a.action]()
