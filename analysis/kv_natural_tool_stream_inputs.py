"""Freeze complete software-agent segments, affinity controls, and bounded all-origin verifier measurements."""
import argparse
from array import array
from collections import defaultdict
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from shutil import copyfile
import json
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from analysis.kv_cache_residency import BLOCK,Event,digest,rank,read
from analysis.kv_chronological_history import TOKENIZER,ROLES
from analysis.kv_long_agent_replication import get_chunks
from analysis.kv_long_agent_screen import Arena,indices
from analysis.kv_overnight_screen import DIRS,OUT,PRIVATE,atomic_json,fingerprint,private_rows

PROTO=OUT/'natural-tool-path-protocol.md';ROOT=PRIVATE/'natural-tool-stream';SEAL=OUT/'natural-tool-path-design.json'


def select_segments():
    docs=read(OUT.parent/'chronological_history/shards.json');choices=[]
    for s in sorted(range(12),key=lambda s:fingerprint('natural-tool-path-shard-v1',s))[:4]:
        path=Path('..')/DIRS[s]/f'shard{s}.parquet';q=pq.ParquetFile(path)
        assert digest(path)==docs[s]['sha256']
        n=q.metadata.num_rows//256
        options=set(range(n))-set(indices(s,n))
        c=min(options,key=lambda i:fingerprint('natural-tool-path-segment-v1',s,i))
        choices.append((s,c,path))
    return choices


def parse(shard,chunk,path,*,storage=ROOT,reports=OUT):
    key=f'{shard:02}-{chunk:02}';data=storage/(key+'.json.gz');info=reports/('natural-tool-segment-'+key+'.json')
    if data.exists() and info.exists():
        old=read(info);assert old['private']==digest(data) and old['source']==digest(path) and old['protocol']==digest(PROTO)
        return old
    tok=Tokenizer.from_file(str(TOKENIZER));idx,raw=next(get_chunks(pq.ParquetFile(path),[chunk]));assert idx==chunk
    blocks={};views={};by_unit=defaultdict(set);records=[];streams=[];task_names=[]
    for off,r in sorted(enumerate(raw),key=lambda t:rank(shard,chunk*256+t[0])):
        task=r['instance_id'];task_names.append(task);events=[];past=[]
        traj=r['trajectory'];traj=json.loads(traj) if isinstance(traj,str) else traj
        for mi,m in enumerate(traj[1:],1):
            text=(m['text'] or '').strip();tokens=tok.encode('\n\n['+ROLES.get(m['role'],m['role'])+']\n'+text,add_special_tokens=False).ids
            past=(past+tokens[-4096:])[-4096:];n=len(past);size=len(tokens)
            if mi<2 or m['role']!='user' or not text:continue
            rawb=array('I',past).tobytes();h=sha256(rawb).hexdigest();par=0;ids=[]
            for k in range(0,n-BLOCK+1,BLOCK):
                par=blocks.setdefault((par,rawb[k*4:(k+BLOCK)*4]),len(blocks)+1);ids.append(par)
            unit=None
            if 256<=size<=2048 and size+32<=n:
                unit=sha256(array('I',tokens).tobytes()).hexdigest();by_unit[unit].add(h)
                if h in views:assert views[h]['unit']==unit
                else:views[h]=dict(tokens=past[:],start=n-size,unit=unit)
            events.append(len(records));records.append([task,n,ids,h,unit,size])
        streams.append(events)
    orders={}
    for width in (1,8,32):
        seq=[]
        for j in range(0,len(streams),width):
            for lane in zip_longest(*streams[j:j+width]):seq.extend(i for i in lane if i is not None)
        assert sorted(seq)==list(range(len(records)));orders[str(width)]=seq
    counts={};events=[Event(r[0],'background',r[1],tuple(r[2]),r[3],r[4],r[5],False) for r in records]
    for w,seq in orders.items():
        a=Arena(65536,True)
        for i,j in enumerate(seq):a.dispatch(events[j],i)
        counts[w]=dict(a.count)
    source=OUT/'long-agent-replication'/(key+'.json')
    if source.exists():
        other=read(source);assert all(v==other['conditions'][w+'/affinity']['counts'] for w,v in counts.items())
    repeated={u:sorted(ids) for u,ids in by_unit.items() if len(ids)>=2}
    hids=set().union(*[set(ids) for ids in repeated.values()])
    work=sum(len(views[h]['tokens'])*(1+len(views[h]['tokens'])/8192) for h in hids)
    pairs=sum(len(ids)*(len(ids)-1) for ids in repeated.values())
    packet=dict(views={h:views[h] for h in hids},units=repeated,records=records,orders=orders)
    atomic_json(data,packet)
    res=dict(protocol=digest(PROTO),source=digest(path),private=digest(data),segment=key,trajectories=len(raw),
             arrivals=len(records),all_tasks=len(set(task_names)),recurring_prompts=len(hids),groups=len(repeated),pairs=pairs,
             work=work,counts=counts,largest_group=max(map(len,repeated.values())))
    atomic_json(info,res);return res


def prepare(selection=None, design=SEAL, stage="natural-path-h100", protocol=PROTO, controls_name="natural-path-controls.json", confirmation=False):
    ROOT.mkdir(parents=True,exist_ok=True)
    selected=select_segments() if selection is None else selection;audit=[parse(s,c,path) for s,c,path in selected]
    rate=read(OUT/'paired-census-pilot-evaluation.json')['estimated_work_rate'];est={}
    for n in ([2,4,6,8] if confirmation else [1,2,4]):
        est[n]=60+1.4*sum(a['work'] for a in audit[:n])/rate+0.00022*sum(a['pairs'] for a in audit[:n])
    if confirmation:
        discovery=read(SEAL)
        old=sum(a['cost_work'] for a in discovery['audited'] if a['segment'] in discovery['segments'])
        reference=read(OUT/'natural-path-h100-metrics.json')['elapsed_s']
        est={n:45+1.2*reference*sum(a['work'] for a in audit[:n])/old+0.00022*sum(a['pairs'] for a in audit[:n]) for n in est}
    usable=[n for n in est if est[n]<(650 if confirmation else 660) and sum(a['pairs'] for a in audit[:n])<=(400000 if confirmation else 500000)]
    if not usable:raise RuntimeError('No source segment meets the advance GPU cap')
    n=max(usable);kept=audit[:n]
    manifest=dict(protocol=digest(protocol),segments=[r['segment'] for r in kept],audited=[dict(segment=r['segment'],cost_work=r['work'],pairs=r['pairs']) for r in audit],
               cost_estimates=est,wall_minutes=12,selection='fixed hash order',training=digest(OUT/'long-agent-cohort.json'))
    if design.exists():assert read(design)==json.loads(json.dumps(manifest))
    else:atomic_json(design,manifest)
    # Publish counts/hashes only. GPU receives human-readable token arrays in private scratch.
    chunks=[]
    for a in kept:
        packet=private_rows(ROOT/(a['segment']+'.json.gz'))
        chunks.append(dict(segment=a['segment'],units=packet['units'],views=packet['views']))
    from analysis.kv_long_agent_policy import roster,verified
    _,tests=roster();controls=sorted(tests,key=lambda e:fingerprint('natural-stream-mask-control',e['id']))[:8]
    units={e['id']:['A'+e['id'],'Z'+e['id']] for e in controls}
    views={w+e['id']:e['views'][w] for e in controls for w in 'AZ'}
    chunks.append(dict(segment='control',units=units,views=views))
    atomic_json(OUT/controls_name,dict(source=digest(verified('reveal')),ids=[e['id'] for e in controls]))
    local=PRIVATE/stage;local.mkdir(exist_ok=True)
    atomic_json(local/'population.json.gz',dict(design=digest(design),chunks=chunks,tau=read(OUT/'rag-fit-lock.json')['arms']['development_median']['threshold']))
    src={'kv_path_census.py':Path('harness/kv_path_census.py'),'kv_tool_pair_masks.py':Path('harness/kv_tool_pair_masks.py'),
        'kv_long_context_labels.py':Path('harness/kv_long_context_labels.py'),'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py'),
        'kv_packed_prefill.py':Path('harness/kv_packed_prefill.py'),'submit.sbatch':Path('scripts/nano5/path_census.sbatch')}
    for name,f in src.items():copyfile(f,local/name)
    batch=local/'submit.sbatch';batch.write_text(batch.read_text().replace('kv_path_census.py','kv_tool_pair_masks.py'))
    checks=[f'{digest(local/k)}  {k}' for k in ['population.json.gz',*src]]
    checks+=[v for v in (OUT.parent/'paired_executor/test-articles/run-513062/input-sha256').read_text().splitlines()
              if v.endswith(('  model/config.json','  model/model-00001-of-00005.safetensors'))]
    assert len(checks)==9;(local/'checksums').write_text('\n'.join(checks)+'\n')
    copyfile(local/'checksums',OUT/(stage+'-inputs.sha256'))
    print('natural paths',[(x['segment'],x['arrivals'],x['recurring_prompts'],x['pairs']) for x in audit],'selected',n,'predicted',est[n],flush=True)


if __name__=='__main__':prepare()
