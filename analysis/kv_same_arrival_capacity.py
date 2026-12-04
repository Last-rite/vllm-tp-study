"""Compare candidate eligibility and immutable origin provenance at identical trace arrivals."""
from collections import Counter
from itertools import groupby

from analysis.kv_cache_residency import BLOCK,digest,read
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json
from analysis.kv_rag_resident_changes import FILES,SOURCE,State,request
from analysis.ragpulse_history_replay import read_records


class Snapshot(State):
    def __init__(self,budget,place):
        self.current={}
        super().__init__(budget,place,observe=self.take)

    def take(self,r,eligible):
        self.current={p:tuple((side[0],side[3],side[1][0]) for side in (a,b)) for p,a,b in eligible}

    def dispatch(self,r,turn):
        self.current={}
        return super().dispatch(r,turn)


def why_missing(s,r,p):
    e=r.full;c=[w.get(p) for w in s.origins]
    if not all(c):return 'not_jointly_resident'
    start,_,current=r.passages[p]
    if len({c[0][0],c[1][0],current})!=3:return 'same_causal_origin'
    prefix=max([v.match(e) for v in (*s.dense,*s.local)])*BLOCK
    if start<prefix:return 'covered_by_prefix'
    priors=[v[1] for v in c if v[1] is not None]
    if any(old[0]==e.prompt for old in priors):return 'exact_record'
    if len(priors)<2:return 'missing_history'
    raise AssertionError('both snapshots should qualify')


def count(states,r,c,reasons):
    small,big=states;lo,hi=small.current,big.current
    category='both' if lo and hi else 'only_small' if lo else 'only_large' if hi else 'neither'
    c[category]+=1
    if category=='only_large':
        c['only_large_length_domain']+=3072<=r.full.length<=6144
    if lo and not hi:
        rr=[why_missing(big,r,p) for p in lo]
        order=['not_jointly_resident','same_causal_origin','covered_by_prefix','missing_history','exact_record']
        reasons['per_passage'].update(rr);reasons['per_arrival'][min(rr,key=order.index)]+=1
    if not(lo and hi):return
    same=lo.keys()&hi.keys();c['both_same_passage']+=bool(same)
    exact=swapped=orig=orig_swap=causal=False
    for p in same:
        a,b=lo[p],hi[p]
        orig|=tuple(v[1] for v in a)==tuple(v[1] for v in b)
        orig_swap|=sorted(v[1] for v in a)==sorted(v[1] for v in b)
        causal|=sorted(v[0] for v in a)==sorted(v[0] for v in b)
        exact|=a==b;swapped|=a==b[::-1]
    c.update(same_causal_origin_pair=causal,same_origin_prompts_ordered=orig,same_origin_prompts_any_order=orig_swap,
             same_whole_state_ordered=exact,same_whole_state_any_order=exact or swapped)


def run():
    lengths={}
    for f in FILES.values():
        rows=read_records(PRIVATE/'rag'/(f+'.jsonl'));key=next(k for k in rows[0] if k!='token_length')
        lengths.update({r[key]:r['token_length'] for r in rows})
    arms={a:[Snapshot(b,a) for b in (16384,65536)] for a in ('round_robin','affinity')}
    counts={a:Counter() for a in arms};reasons={a:{key:Counter() for key in ('per_passage','per_arrival')} for a in arms}
    turn=0
    for _,rows in groupby(read_records(SOURCE),key=lambda r:int(r['timestamp'])):
        batch=[]
        for row in rows:
            r=request(row,lengths);acts={}
            for a,ss in arms.items():
                acts[a]=[s.dispatch(r,turn) for s in ss];count(ss,r,counts[a],reasons[a])
            batch.append((r,acts));turn+=1
        for r,acts in batch:
            for a,actions in acts.items():
                for s,v in zip(arms[a],actions):s.complete(r,v)
    ref=read(OUT/'rag-residency.json')['runs']
    for a,c in counts.items():
        for i,only in enumerate(['only_small','only_large']):
            b=[16384,65536][i];rr=next(k for k in ref if k['budget']==b and k['placement']==a)
            assert c['both']+c[only]==rr['counts']['changed_2']
        assert sum(c[k] for k in ('both','neither','only_small','only_large'))==turn==34987
    return dict(protocol=digest(OUT/'capacity-overlap-protocol.md'),trace=digest(SOURCE),arrivals=turn,counts=counts,small_only_explanations=reasons)


if __name__=='__main__':
    d=run();atomic_json(OUT/'capacity-overlap.json',d);print(d['counts'])
