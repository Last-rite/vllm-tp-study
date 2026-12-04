"""Whole-shard replicated concurrency sweep over real long SWE contexts, with resumable segment files."""
import argparse
from array import array
from collections import Counter
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import json,time
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from analysis.kv_cache_residency import BLOCK,Event,digest,read,rank
from analysis.kv_chronological_history import ROLES,TOKENIZER
from analysis.kv_long_agent_screen import Arena,indices,PUB as PRIMARY
from analysis.kv_overnight_screen import DIRS,OUT,PRIVATE,atomic_json,fingerprint,private_rows

PROTO=OUT/'long-agent-replication-protocol.md'
PUB=OUT/'long-agent-replication';ROOT=PRIVATE/'long-agent-replication'
WIDTHS=(1,8,32)


def extract(raw,shard,chunk,tok):
    states={(n,pol):Arena(65536,pol=='affinity') for n in WIDTHS for pol in ('round_robin','affinity')}
    steps={n:0 for n in WIDTHS};samples={};saved={};blocks={}
    ordered=sorted(enumerate(raw),key=lambda t:rank(shard,chunk*256+t[0]))
    @lru_cache(maxsize=192)
    def encode(role,text):return tok.encode('\n\n['+ROLES.get(role,role)+']\n'+text,add_special_tokens=False).ids
    for start in range(0,len(ordered),32):
        streams=[]
        for row,r in ordered[start:start+32]:
            tr=r['trajectory'];tr=json.loads(tr) if isinstance(tr,str) else tr;past=[];events=[];task=r['instance_id']
            for pos,m in enumerate(tr[1:],1):
                text=(m['text'] or '').strip();unit=encode(m['role'],text);past=(past+unit[-4096:])[-4096:]
                if pos<2 or m['role']!='user' or not text:continue
                size=len(unit);arr=array('I',past);buf=arr.tobytes();h=sha256(buf).digest();span=None
                if 256<=size<=2048 and size+32<=len(past):
                    span=sha256(array('I',unit).tobytes()).digest();saved[h]=(arr,len(arr)-size)
                ids=[];parent=0
                for k in range(0,len(past)-BLOCK+1,BLOCK):
                    parent=blocks.setdefault((parent,buf[4*k:4*(k+BLOCK)]),len(blocks)+1);ids.append(parent)
                events.append((row,pos,Event(task,'background',len(arr),tuple(ids),h,span,size,False)))
            streams.append(events);encode.cache_clear()
        for width in WIDTHS:
            for i in range(0,len(streams),width):
                for batch in zip_longest(*streams[i:i+width]):
                    for item in batch:
                        if item is None:continue
                        row,pos,e=item;ix=steps[width];steps[width]+=1
                        for pol in ('round_robin','affinity'):
                            seen=states[width,pol].dispatch(e,ix)
                            if width!=32 or pol!='round_robin' or not seen or e.length<2048:continue
                            key=fingerprint('replicate-long-agent-v1',shard,chunk,row,pos,e.span.hex(),[[x.hex() for x in p] for p in seen])
                            slot=(e.task,e.size-32>=1024)
                            if slot in samples and samples[slot]['id']<=key:continue
                            src=dict(A=seen[0][0],A2=seen[0][1],B=seen[1][0],B2=seen[1][1],Z=e.prompt)
                            views={w:dict(tokens=saved[h][0].tolist(),start=saved[h][1]) for w,h in src.items()}
                            assert all(v['tokens'][v['start']:]==views['Z']['tokens'][-e.size:] for v in views.values())
                            samples[slot]=dict(id=key,task=e.task,repo=e.task.rsplit('-',1)[0],unit=e.span.hex(),length=e.size-32,
                                               shard=shard,chunk=chunk,row=chunk*256+row,pos=pos,views=views)
        alive={h for o in states[32,'round_robin'].origins for rec in o.cache.values() for h in rec[:2] if h}
        saved={h:saved[h] for h in alive}
    assert len(set(steps.values()))==1
    return {str(w)+'/'+p:dict(counts=dict(a.count),tasks=sorted(a.tasks),repositories=sorted(a.repos)) for (w,p),a in states.items()},list(samples.values())


def get_chunks(p,targets):
    base=0;buffer=[];want=set(targets)
    for batch in p.iter_batches(batch_size=32,columns=['instance_id','trajectory']):
        off=0
        while off<len(batch):
            idx=base//256;n=min(len(batch)-off,256-base%256)
            if idx in want:buffer.extend(batch.slice(off,n).to_pylist())
            off+=n;base+=n
            if base%256==0 and idx in want:
                assert len(buffer)==256;yield idx,buffer;buffer=[];want.remove(idx)
        if not want:break
    assert not want


def main(deadline,shards):
    specs=read(OUT.parent/'chronological_history/shards.json');tok=Tokenizer.from_file(str(TOKENIZER))
    control=OUT/'long-agent-replication-control.json'
    if not control.exists():
        src=sorted(PRIMARY.glob('00-*.json'))[0];old=read(src);idx=old['segment'];p=Path('..')/DIRS[0]/'shard0.parquet'
        q=pq.ParquetFile(p);i,batch=next(get_chunks(q,[idx]));ref,_=extract(batch,0,i,tok)
        for pol in ('round_robin','affinity'):assert ref['8/'+pol]==old['conditions']['4096/broad/65536/'+pol]
        atomic_json(control,dict(protocol=digest(PROTO),original=digest(src),counters=ref,matched_both_8_streams=True))
    # Spread work across source shards early. Each pass covers one hash-ranked pair per shard.
    checked=set();ranked=sorted(shards,key=lambda s:fingerprint('long-agent-shard-order',s))
    for wave in range(11):
        for s in ranked:
            if time.time()>=deadline:return
            f=Path('..')/DIRS[s]/f'shard{s}.parquet'
            if s not in checked:assert digest(f)==specs[s]['sha256'];checked.add(s)
            q=pq.ParquetFile(f);n=q.metadata.num_rows//256;old=set(indices(s,n))
            queue=sorted(set(range(n))-old,key=lambda a:fingerprint('long-agent-independent-segments',s,a));assert len(queue)==22
            wanted=[i for i in queue[wave*2:wave*2+2] if not (PUB/f'{s:02}-{i:02}.json').exists()]
            if not wanted:continue
            for i,batch in get_chunks(q,wanted):
                if time.time()>=deadline:return
                data,rows=extract(batch,s,i,tok);name=f'{s:02}-{i:02}.json';detail=ROOT/(name+'.gz')
                atomic_json(detail,rows)
                atomic_json(PUB/name,dict(protocol=digest(PROTO),control=digest(control),source=specs[s]['sha256'],trajectories=256,shard=s,chunk=i,
                            private=digest(detail),conditions=data,candidates=[{k:v for k,v in r.items() if k!='views'} for r in rows]))
                print(datetime.now().isoformat(timespec='seconds'),name,data['8/round_robin']['counts']['arrivals'],len(rows),flush=True)


def report():
    totals={};tasks={};repos={};files={};candidates=[]
    for f in sorted(PUB.glob('*.json')):
        d=read(f);assert d['protocol']==digest(PROTO);files[f.name]=digest(f);candidates+=d['candidates']
        for k,r in d['conditions'].items():
            totals.setdefault(k,Counter()).update(r['counts']);tasks.setdefault(k,set()).update(r['tasks']);repos.setdefault(k,set()).update(r['repositories'])
    return dict(protocol=digest(PROTO),segments=len(files),expected=264,trajectories=256*len(files),sources=files,candidates=candidates,
                conditions={k:dict(totals=c,tasks=len(tasks[k]),repos=len(repos[k])) for k,c in totals.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','report']);p.add_argument('--deadline',default='2026-12-03T11:00:31+08:00')
    p.add_argument('--shards',type=int,nargs='+',default=list(range(12)));a=p.parse_args()
    if a.mode=='run':main(datetime.fromisoformat(a.deadline).timestamp(),a.shards)
    else:
        d=report();atomic_json(OUT/'long-agent-replication-results.json',d);print(d['segments'],d['conditions'])
