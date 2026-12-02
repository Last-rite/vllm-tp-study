"""Trace-prefix and interior-cache storage trade-offs at fixed total bytes per worker."""
import argparse
from collections import Counter
from itertools import groupby

from analysis.kv_cache_residency import BLOCK,digest,read
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json
from analysis.kv_rag_resident_changes import State,FILES,SOURCE,request
from analysis.ragpulse_history_replay import read_records

BUDGETS=(16384,32768,65536)
EIGHTHS=(0,1,2,4,6,8)


def union_length(spans,lower,upper):
    end=lower;total=0
    for start,size,_ in sorted(spans):
        right=min(upper,start+size);left=max(start,end)
        if right>left:
            total+=right-left;end=right
    return total


class Audited(State):
    def __init__(self,b,p,j):
        super().__init__(b,p,origin_capacity=b*j//8);self.audit=Counter();self.j=j

    def dispatch(self,r,turn):
        action=super().dispatch(r,turn);dw,w,hit,resident=action;e=r.full
        dense=self.dense[dw].match(e)*BLOCK if e.length else 0
        local=self.local[w].match(e)*BLOCK if e.length else 0
        intervals=[r.passages[k] for k in resident]
        eligible=max(0,e.length-32)
        all_interior=union_length(intervals,0,eligible)
        outside=union_length(intervals,local,eligible)
        assert 0<=outside<=all_interior
        base=36*dense;combined=36*local+31*outside;exclusive=max(36*local,31*all_interior)
        assert exclusive<=combined
        self.audit.update(arrivals=1,dense_prefix=dense,selected_prefix=local,interior=all_interior,outside=outside,
            base=base,combined=combined,exclusive=exclusive,won=combined>base,lost=combined<base,tied=combined==base)
        return action


def run(budget):
    upstream=read(OUT/'rag-residency.json');lengths={}
    for name in FILES.values():
        f=PRIVATE/'rag'/(name+'.jsonl');assert digest(f)==upstream['dictionaries'][f.name]
        records=read_records(f)
        field=next(k for k in records[0] if k!='token_length')
        lengths.update({r[field]:r['token_length'] for r in records})
    states=[Audited(budget,p,j) for p in ('round_robin','affinity') for j in EIGHTHS]
    turn=0
    for _,group in groupby(read_records(SOURCE),key=lambda r:int(r['timestamp'])):
        batch=[]
        for row in group:
            r=request(row,lengths)
            batch.append((r,[s.dispatch(r,turn) for s in states]));turn+=1
        for r,actions in batch:
            for s,act in zip(states,actions):s.complete(r,act)
    assert turn==34987
    results=[]
    for s in states:
        a=s.audit;c=s.count;assert a['arrivals']==turn==a['won']+a['lost']+a['tied']
        assert a['dense_prefix']==c['dense_prefix_tokens']
        if s.j==0 and s.place=='affinity':assert a['dense_prefix']==a['selected_prefix'] and a['tied']==turn
        if s.j==4 and budget in (16384,65536):
            ref=next(r for r in upstream['runs'] if r['budget']==budget and r['placement']==s.place)
            assert c==Counter(ref['counts'])
        results.append(dict(placement=s.place,interior_eighths=s.j,measured_trace_counts=a,two_histories=c['changed_2'],
            combined_advantage_rows_per_arrival=(a['combined']-a['base'])/turn,exclusive_advantage_rows_per_arrival=(a['exclusive']-a['base'])/turn,
            required_pass_rate=(36*(a['dense_prefix']-a['selected_prefix'])/(31*a['outside']) if a['outside'] else None)))
    return dict(protocol=digest(OUT/'byte-frontier-protocol.md'),source=digest(SOURCE),budget=budget,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--budget',type=int,choices=BUDGETS);a=p.parse_args()
    for b in ([a.budget] if a.budget else BUDGETS):
        result=run(b);atomic_json(OUT/f'byte-frontier-{b}.json',result);print(b,'complete',flush=True)
