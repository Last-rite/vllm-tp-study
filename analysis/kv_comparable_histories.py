"""Count naturally comparable verifier targets at existing pre-dispatch two-donor opportunities."""
from collections import Counter
from itertools import groupby

from analysis.kv_cache_residency import digest,read
from analysis.kv_capacity_transfer import cases as larger_cases
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json
from analysis.kv_question_opportunity import roles
from analysis.kv_rag_resident_changes import FILES,SOURCE,State,request
from analysis.kv_rag_row_history import cohorts
from analysis.ragpulse_history_replay import read_records


def flags(whole,prefix,anchors):
    if whole:assert prefix and anchors
    return dict(same_complete_prompt=whole,same_prior_prefix_through_passage=prefix,
                same_final_anchors=anchors,same_prefix_and_anchors=prefix and anchors)


class Comparison(State):
    def __init__(self,budget,placement,known):
        self.known=known;self.longest=Counter();self.any_passage=Counter();super().__init__(budget,placement,self.observe_pair)

    def comparison(self,placement):
        passage,a,b=placement;left,ls=a[1];right,rs=b[1];u,ta=self.known[left];v,tb=self.known[right]
        return dict(flags(left==right,u[passage]==v[passage],ta==tb),same_prior_session=ls==rs)

    def observe_pair(self,req,eligible):
        p=min(eligible,key=lambda t:(-req.passages[t[0]][1],t[0]));all_flags=[self.comparison(e) for e in eligible]
        chosen=self.comparison(p);self.longest['eligible']+=1;self.any_passage['eligible']+=1
        self.longest.update(chosen);self.any_passage.update({k:any(v[k] for v in all_flags) for k in chosen})


def trace():
    lengths={};known={}
    for name in FILES.values():
        rows=read_records(PRIVATE/'rag'/(name+'.jsonl'));key=next(k for k in rows[0] if k!='token_length')
        lengths.update({r[key]:r['token_length'] for r in rows})
    arms=[Comparison(b,a,known) for b in (16384,65536) for a in ('round_robin','affinity')];n=0
    for _,rows in groupby(read_records(SOURCE),key=lambda r:int(r['timestamp'])):
        changes=[]
        for row in rows:
            r=request(row,lengths);facts=({k:p[2] for k,p in r.passages.items()},roles(row,lengths)[1]);key=r.full.prompt
            if key in known:assert known[key]==facts
            known[key]=facts;changes.append((r,[s.dispatch(r,n) for s in arms]));n+=1
        for r,actions in changes:
            for s,a in zip(arms,actions):s.complete(r,a)
    target=read(OUT/'rag-residency.json')['runs'];res=[]
    for s in arms:
        baseline=next(x for x in target if x['budget']==s.budget and x['placement']==s.place)
        assert s.longest['eligible']==s.any_passage['eligible']==baseline['counts']['changed_2']
        res.append(dict(budget=s.budget,placement=s.place,longest=dict(s.longest),any_qualifying=dict(s.any_passage)))
    return dict(arrivals=n,source=digest(SOURCE),arms=res)


def measured(tag,articles):
    raw=[]
    for e in articles:
        u,v=(e['views'][k] for k in ('A2','B2'));a,b=u['tokens'],v['tokens'];n=e['length']
        assert a[u['start']:u['start']+n]==b[v['start']:v['start']+n]
        raw.append((e['id'],flags(a==b and u['start']==v['start'],a[:u['start']+n]==b[:v['start']+n],a[-32:]==b[-32:])))
    table={r['id']:r for r in read(OUT/(tag+'-results.json'))['arms']['development_median']['rows']}
    assert set(table)=={i for i,v in raw};out={}
    for k in raw[0][1]:
        by={}
        for which in (True,False):
            xx=[table[i] for i,v in raw if v[k]==which];by[str(which)]={'articles':len(xx)}
            if len(xx)>=8:
                by[str(which)]['historical_row_saving_vs_signed_metadata']=paired([r['failed'][r['choices']['signed_metadata']]-r['failed'][r['choices']['mse']] for r in xx])
        out[k]=by
    return out


if __name__=='__main__':
    natural=trace();small=cohorts()[1];large=larger_cases()
    answer=dict(protocol=digest(OUT/'comparable-histories-protocol.md'),natural=natural,
                measured={k:measured(k,v) for k,v in [('row-history',small),('capacity-transfer',large)]})
    atomic_json(OUT/'comparable-histories-results.json',answer)
    for arm in natural['arms']:print(arm['budget'],arm['placement'],arm['longest'])
