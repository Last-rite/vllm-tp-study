"""Paired-context screening on fresh SWE trajectory segments with bounded resident generations."""
import argparse
from array import array
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import json
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from analysis.kv_cache_residency import BLOCK,Event,Origins,PrefixCache,digest,preferred,rank,read
from analysis.kv_chronological_history import ROLES,TOKENIZER
from analysis.kv_overnight_screen import DIRS,OUT,PRIVATE,atomic_json,fingerprint,private_rows

PROTO=OUT/'long-agent-protocol.md'
PUB=OUT/'long-agent'
ROOT=PRIVATE/'long-agent'
PRIMARY=(4096,'broad',65536,'round_robin')


class Arena:
    def __init__(self,budget,affinity):
        self.dense=[PrefixCache(budget) for _ in 'AB'];self.local=[PrefixCache(budget//2) for _ in 'AB']
        self.origins=[Origins(budget//2) for _ in 'AB'];self.affinity=affinity;self.count=Counter();self.tasks=set();self.repos=set()
    def dispatch(self,e,ix):
        prefix=[s.match(e) for s in self.dense];local=[s.match(e) for s in self.local];rec=[s.cache.get(e.span) for s in self.origins]
        ready=None;z=self.count;z['arrivals']+=1
        if e.span is not None:
            z['accepted_size']+=1
            if all(rec) and len({r[0] for r in rec}|{e.prompt})==3:
                z['distinct_origins']+=1
                if max(prefix+local)*BLOCK<=e.length-e.size:
                    z['outside_prefix']+=1
                    if all(r[1] is not None and r[1]!=e.prompt for r in rec):
                        z['dual_changed']+=1;z['at_least_1024_rows']+=(e.size-32>=1024)
                        self.tasks.add(e.task);self.repos.add(e.task.rsplit('-',1)[0])
                        ready=[(r[0],r[1]) for r in rec]
        tie=ix%2;wd=preferred(prefix,tie);w=preferred([(v,int(r is not None)) for v,r in zip(local,rec)],tie) if self.affinity else tie
        hit=local[w]>0 and local[w]==e.usable
        if rec[w] is not None and not hit:self.origins[w].verify(e)
        else:self.local[w].dense_completion(e);self.origins[w].admit(e)
        self.dense[wd].dense_completion(e)
        return ready


def segment(raw,shard,chunk,tok):
    arenas={(cap,kind,b,pol):Arena(b,pol=='affinity') for cap in (1024,4096) for kind in ('broad','narrow')
            for b in (16384,65536) for pol in ('round_robin','affinity')}
    ordered=sorted(enumerate(raw),key=lambda x:rank(shard,chunk*256+x[0]))
    candidates={};archive={};block_ids={};ordinal=0
    for begin in range(0,len(ordered),8):
        streams=[]
        for row,record in ordered[begin:begin+8]:
            tr=record['trajectory'];tr=json.loads(tr) if isinstance(tr,str) else tr
            task=record['instance_id'];past=[];events=[]
            for pos,msg in enumerate(tr[1:],1):
                text=(msg['text'] or '').strip();unit=tok.encode('\n\n['+ROLES.get(msg['role'],msg['role'])+']\n'+text,add_special_tokens=False).ids
                past=(past+unit[-4096:])[-4096:]
                if pos<2 or msg['role']!='user' or not text:continue
                size=len(unit);span=sha256(array('I',unit).tobytes()).digest() if 256<=size<=2048 else None
                caps={}
                for cap in (1024,4096):
                    ids=array('I',past[-cap:]);bytes_=ids.tobytes();length=len(ids);h=sha256(bytes_).digest()
                    chain=[];parent=0
                    for k in range(0,length-BLOCK+1,BLOCK):
                        parent=block_ids.setdefault((parent,bytes_[4*k:4*(k+BLOCK)]),len(block_ids)+1);chain.append(parent)
                    live=span if size+32<=length else None
                    if live and cap==4096:archive[h]=(ids,length-size)
                    caps[cap]=Event(task,'background',length,tuple(chain),h,live,size,False)
                events.append((row,pos,caps))
            streams.append(events)
        for batch in zip_longest(*streams):
            for item in batch:
                if item is None:continue
                row,pos,caps=item
                for cap,e in caps.items():
                    for kind in ('broad','narrow'):
                        evt=e if kind=='broad' or 288<=e.size<=452 else Event(e.task,e.group,e.length,e.blocks,e.prompt,None,e.size,False)
                        for budget in (16384,65536):
                            for pol in ('round_robin','affinity'):
                                key=(cap,kind,budget,pol);found=arenas[key].dispatch(evt,ordinal)
                                if key!=PRIMARY or not found or e.length<2048:continue
                                ev=fingerprint('long-agent-v1',shard,chunk,row,pos,e.span.hex(),[[x.hex() for x in pair] for pair in found])
                                slot=(e.task,e.size-32>=1024)
                                if slot in candidates and candidates[slot]['id']<=ev:continue
                                keys=dict(A=found[0][0],A2=found[0][1],B=found[1][0],B2=found[1][1],Z=e.prompt)
                                views={r:dict(tokens=archive[v][0].tolist(),start=archive[v][1]) for r,v in keys.items()}
                                assert all(v['tokens'][v['start']:]==views['Z']['tokens'][-e.size:] for v in views.values())
                                candidates[slot]=dict(id=ev,task=e.task,repo=e.task.rsplit('-',1)[0],unit=e.span.hex(),length=e.size-32,views=views,
                                                      sources={r:v.hex() for r,v in keys.items()},shard=shard,chunk=chunk,row=chunk*256+row,pos=pos)
                ordinal+=1
        keep={h for s in arenas[PRIMARY].origins for rec in s.cache.values() for h in rec[:2] if h is not None}
        archive={h:archive[h] for h in keep}
    sums={'/'.join(map(str,k)):dict(counts=dict(a.count),tasks=sorted(a.tasks),repositories=sorted(a.repos)) for k,a in arenas.items()}
    assert len({v['counts']['arrivals'] for v in sums.values()})==1
    return sums,list(candidates.values())


def indices(s,groups):
    return sorted(range(groups),key=lambda n:fingerprint('cache-series-v1',s,n))[22:26]


def scan(shards):
    tok=Tokenizer.from_file(str(TOKENIZER));spec=read(OUT.parent/'chronological_history/shards.json')
    for s in shards:
        p=Path('..')/DIRS[s]/f'shard{s}.parquet';assert digest(p)==spec[s]['sha256'];pqf=pq.ParquetFile(p)
        choice=indices(s,pqf.metadata.num_rows//256);assert len(choice)==4
        pending={n for n in choice if not (PUB/f'{s:02}-{n:02}.json').exists()}
        if not pending:continue
        pos=0;pool=[]
        for batch in pqf.iter_batches(batch_size=32,columns=['instance_id','trajectory']):
            off=0
            while off<len(batch):
                idx=pos//256;take=min(len(batch)-off,256-pos%256)
                if idx in pending:pool+=batch.slice(off,take).to_pylist()
                pos+=take;off+=take
                if pos%256==0 and idx in pending:
                    assert len(pool)==256
                    summary,rows=segment(pool,s,idx,tok);base=f'{s:02}-{idx:02}.json';private=ROOT/(base+'.gz');atomic_json(private,rows)
                    atomic_json(PUB/base,dict(protocol=digest(PROTO),shard=spec[s]['sha256'],segment=idx,trajectories=256,
                                private=digest(private),conditions=summary,candidates=[{k:v for k,v in r.items() if k!='views'} for r in rows]))
                    print(base,len(rows),summary['4096/broad/65536/round_robin']['counts'],flush=True);pending.remove(idx);pool=[]
            if not pending:break
        assert not pending


def summary():
    files=list(sorted(PUB.glob('[0-9][0-9]-[0-9][0-9].json')));totals={};ts={};repos={};all_cases=[];sources={}
    for p in files:
        d=read(p);assert d['protocol']==digest(PROTO);sources[p.name]=digest(p)
        for k,v in d['conditions'].items():
            totals.setdefault(k,Counter()).update(v['counts']);ts.setdefault(k,set()).update(v['tasks']);repos.setdefault(k,set()).update(v['repositories'])
        all_cases+=d['candidates']
    return dict(sources=sources,segments=len(files),trajectories=256*len(files),all_candidates=all_cases,
                conditions={k:dict(counts=v,tasks=len(ts[k]),repositories=len(repos[k])) for k,v in totals.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['scan','report']);p.add_argument('--shards',nargs='+',type=int,default=list(range(12)));a=p.parse_args()
    if a.mode=='scan':scan(a.shards)
    else:
        s=summary();atomic_json(OUT/'long-agent-screen-results.json',s);print(s['segments'],s['conditions'].get('4096/broad/65536/round_robin',{}))
