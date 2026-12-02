"""Two-replica residency and dispatch after ordinary prefix caching in RAGPulse ID space."""
from collections import Counter,OrderedDict
from dataclasses import dataclass
from hashlib import blake2b
from itertools import groupby
from pathlib import Path
from struct import pack

from analysis.kv_cache_residency import BLOCK,COMPONENTS,Event,PrefixCache,preferred,digest,read
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json
from analysis.kv_overnight_trace_controls import quantiles
from analysis.ragpulse_history_replay import read_records

SOURCE=Path('../RAGPulse-kv-study/data/0_trace.jsonl')
FILES={'sys_prompt':'1_sys_prompt','passages_ids':'2_passages','history':'3_history',
       'web_search':'5_web_search','user_input':'4_user_input'}


@dataclass
class Request:
    full: Event
    passages: dict
    session: str
    stated: int


def request(record,lengths):
    h=blake2b(digest_size=16);parent=bytes(16);n=0;used=0;parts=[];blocks=[];passages={}
    keys=record['hash_ids']; assert tuple(keys)==COMPONENTS
    for role in COMPONENTS:
        for ident in keys[role]:
            size=lengths[ident]
            if size<=0:continue
            start=n;n+=size
            h.update(pack('!II',ident,size))
            if role=='passages_ids' and 288<=size<=452 and ident not in passages:
                passages[ident]=(start,size,h.copy().digest())
            offset=0
            while offset<size and len(blocks)<65536//BLOCK:
                take=min(size-offset,BLOCK-used)
                parts.append(pack('!III',ident,offset,take))
                used+=take;offset+=take
                if used==BLOCK:
                    parent=blake2b(parent+b''.join(parts),digest_size=16).digest()
                    blocks.append(parent);used=0;parts=[]
    e=Event('','',n,tuple(blocks),h.digest(),None,0,False)
    return Request(e,passages,record['session_id'],record['input_length'])


class State:
    def __init__(self,budget,placement,observe=None,origin_capacity=None):
        self.observe=observe
        self.budget=budget;self.place=placement
        self.origin_capacity=budget//2 if origin_capacity is None else origin_capacity
        assert 0<=self.origin_capacity<=budget
        self.dense=[PrefixCache(budget) for _ in range(2)]
        self.local=[PrefixCache(budget-self.origin_capacity) for _ in range(2)]
        self.origins=[OrderedDict(),OrderedDict()];self.used=[0,0]
        self.count=Counter();self.lengths=[];self.positions=[];self.sessions=set();self.chunks=set()
        self.reported_lengths=[];self.length_errors=[]

    def choose_local(self,turn,local,sizes):
        return turn%2 if self.place=='round_robin' else preferred(list(zip(local,sizes)),turn%2)

    def dispatch(self,r,turn):
        e=r.full
        dense=[c.match(e) if e.length else 0 for c in self.dense]
        local=[c.match(e) if e.length else 0 for c in self.local]
        matches=[{k:c[k] for k in r.passages if k in c} for c in self.origins]
        tie=turn%2
        dw=preferred(dense,tie)
        sizes=[sum(r.passages[k][1] for k in m) for m in matches]
        worker=self.choose_local(turn,local,sizes)
        covered=max(max(dense),max(local))*BLOCK
        self.length_errors.append(e.length-r.stated)
        full_hit=local[worker]>0 and local[worker]==e.usable
        threshold=None;qualify=[];same=False
        both_any=False;distinct_any=False;outside_any=False;observed_any=False;exact_any=False
        for k in matches[0].keys() & matches[1].keys():
            both_any=True
            start,size,current=r.passages[k]
            a,b=matches[0][k],matches[1][k]
            if len({a[0],b[0],current})!=3:continue
            distinct_any=True
            if start<covered:continue
            outside_any=True
            prior=[x for x in (a[1],b[1]) if x is not None]
            observed_any|=bool(prior)
            if any(x[0]==e.prompt for x in prior):
                exact_any=True;continue
            threshold=max(len(prior),threshold or 0)
            if len(prior)==2:
                qualify.append(k)
                same|=any(ref[1]==r.session for ref in prior)
        self.count.update(dict(arrivals=1,eligible_passage=bool(r.passages),two_local=both_any,distinct=distinct_any,
                outside_prefix=outside_any,observed_outside=observed_any,any_exact=exact_any,
                changed_0=threshold==0,changed_1=threshold==1,changed_2=bool(qualify),same_session=bool(qualify) and same,
                visible_input_tokens=e.length,dense_prefix_tokens=max(dense)*BLOCK,hybrid_prefix_tokens=max(local)*BLOCK,
                length_discrepancy=e.length!=r.stated))
        if qualify:
            if self.observe is not None:
                self.observe(r,[(k,matches[0][k],matches[1][k]) for k in sorted(qualify)])
            self.lengths.append(e.length);self.reported_lengths.append(r.stated);self.positions.append(min(r.passages[k][0] for k in qualify))
            self.sessions.add(r.session);self.chunks.update(qualify)
        return dw,worker,full_hit,matches[worker]

    def publish_observation(self,worker,key,generation,observation):
        generation[1]=observation

    def complete(self,r,action):
        dw,w,hit,observed=action
        e=r.full
        self.dense[dw].dense_completion(e)
        cache=self.origins[w]
        if observed and not hit:
            for k,generation in observed.items():
                if cache.get(k) is generation:
                    self.publish_observation(w,k,generation,(e.prompt,r.session))
                    cache.move_to_end(k)
                else:self.count['stale_completion']+=1
        else:
            self.local[w].dense_completion(e)
            for k,(_,size,context) in r.passages.items():
                if k not in cache:
                    cache[k]=[context,None,size,e.prompt]
                    self.used[w]+=size
                cache.move_to_end(k)
                while self.used[w]>self.origin_capacity:
                    _,old=cache.popitem(last=False);self.used[w]-=old[2]

    def result(self):
        return dict(budget=self.budget,placement=self.place,counts=self.count,qualifying_lengths=quantiles(self.lengths),
                    qualifying_first_positions=quantiles(self.positions),qualifying_reported_lengths=quantiles(self.reported_lengths),
                    length_difference_component_minus_reported=quantiles(self.length_errors),
                    qualifying_at_calibrated_length=self.lengths.count(1024),qualified_sessions=len(self.sessions),qualified_passages=len(self.chunks))


def run():
    assert digest(SOURCE)==read(OUT.parent/'e0.json')['sha256'][SOURCE.name]
    lengths={};sources={}
    for name,file in FILES.items():
        path=PRIVATE/'rag'/(file+'.jsonl')
        data=read_records(path);field=next(k for k in data[0] if k!='token_length')
        lengths[name]={r[field]:r['token_length'] for r in data}
        assert len(lengths[name])==len(data) and min(lengths[name].values())>=0
        sources[path.name]=digest(path)
    global_lengths={i:n for lookup in lengths.values() for i,n in lookup.items()}
    assert len(global_lengths)==sum(map(len,lengths.values()))
    foreign_ids=Counter()
    states=[State(b,p) for b in (16384,65536) for p in ('round_robin','affinity')]
    arrival=0;prev=-1
    for ts,grp in groupby(read_records(SOURCE),key=lambda r:int(r['timestamp'])):
        assert ts>prev;prev=ts
        batch=[]
        for record in grp:
            for field,ids in record['hash_ids'].items():
                foreign_ids[field]+=sum(k not in lengths[field] for k in ids)
            r=request(record,global_lengths)
            batch.append((r,[s.dispatch(r,arrival) for s in states]))
            arrival+=1
        for r,acts in batch:
            for s,a in zip(states,acts):s.complete(r,a)
    assert arrival==34987
    return dict(protocol=digest(OUT/'rag-residency-protocol.md'),trace=digest(SOURCE),dictionaries=sources,foreign_component_ids=foreign_ids,
                release='7da286becf0f049b2bcb1e5a11d9ba8eb638eff4',runs=[s.result() for s in states])


if __name__=='__main__':
    result=run();atomic_json(OUT/'rag-residency.json',result)
    for s in result['runs']:print(s['budget'],s['placement'],s['counts']['changed_2'])
