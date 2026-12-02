"""Measure jointly usable passage multiplicity and raw worker coverage on the released trace."""
from collections import Counter
import numpy as np

from analysis.kv_byte_frontier import union_length
from analysis.kv_cache_residency import BLOCK, digest, read
from analysis.kv_feedback_lag import LaggedState, replay_states, source_lengths
from analysis.kv_overnight_screen import OUT, atomic_json, fingerprint
from analysis.kv_rag_resident_changes import SOURCE


class MultiPassage(LaggedState):
    def __init__(self,budget,placement,lag):
        super().__init__(budget,placement,lag,'full_completion')
        self.measured=[]

    def qualify(self,req,pairs):
        super().qualify(req,pairs)
        e=req.full
        lower=BLOCK*max(c.match(e) for c in (*self.dense,*self.local))
        upper=max(0,e.length-32)
        keys=[];sizes=[];n_full=0
        for key,_,_ in pairs:
            start,size,_=req.passages[key]
            assert start>=lower
            rows=max(0,min(start+size,upper)-start)
            if rows:
                keys.append(key);sizes.append(rows);n_full+=rows==size
        if not keys:return
        spans=[req.passages[k] for k in keys]
        total=union_length(spans,lower,upper)
        assert total==sum(sizes)
        coverage=[union_length([req.passages[k] for k in req.passages.keys() & worker.keys()],lower,upper)
                  for worker in self.origins]
        assert min(coverage)>=total
        self.measured.append(dict(ordinal=self.ordinal,session=fingerprint(req.session),passages=keys,
                                  n=e.length,full=n_full,union=total,largest=max(sizes),coverage=coverage))


def dist(values):
    if not values:return None
    x=np.array(values)
    q=np.quantile(x,[.5,.9,.99])
    return dict(mean=float(x.mean()),median=float(q[0]),p90=float(q[1]),p99=float(q[2]),maximum=int(x.max()))


def group(rows):
    gaps=[abs(r['coverage'][0]-r['coverage'][1]) for r in rows]
    return dict(arrivals=len(rows),union_rows=dist([r['union'] for r in rows]),
                largest=dist([r['largest'] for r in rows]),extra_rows=dist([r['union']-r['largest'] for r in rows]),
                raw_coverage_gap=dist(gaps),equal_coverage=gaps.count(0),within_32=sum(g<=32 for g in gaps))


def fresh_screen(rows,old_sessions,old_passages):
    selected=[];sessions=set();passages=set()
    full=[r for r in rows if r['full']>=2]
    equal=[r for r in full if r['coverage'][0]==r['coverage'][1]]
    visible=[r for r in equal if 3072<=r['n']<=6144]
    # Distinguish absence of a new session from reuse of the previously probed passages.
    novel_sessions=[r for r in visible if r['session'] not in old_sessions]
    novel_passages=[r for r in visible if not old_passages.intersection(r['passages'])]
    candidates=[r for r in novel_sessions if not old_passages.intersection(r['passages'])]
    funnel=dict(full=len(full),equal=len(equal),in_length_range=len(visible),new_session_in_range=len(novel_sessions),
                all_passages_new_in_range=len(novel_passages),both_new=len(candidates))
    for r in sorted(candidates,key=lambda r:fingerprint('multiple-shared-spans-v1',r['session'],r['ordinal'],r['passages'])):
        if r['session'] in sessions or passages.intersection(r['passages']):continue
        selected.append(r);sessions.add(r['session']);passages.update(r['passages'])
    return dict(events=len(candidates),independent=len(selected),selected=selected,eligibility=funnel)


def run():
    upstream=read(OUT/'rag-residency.json');assert upstream['trace']==digest(SOURCE)
    references=read(OUT/'feedback-lag-results.json')['conditions']
    cohorts=('rag-transfer','transport','row-history','capacity-transfer')
    past=[r for c in cohorts for r in read(OUT/(c+'-cohort.json'))['rows']]
    sessions={r['session_sha256'] for r in past};passages={r['passage'] for r in past}
    assert len(sessions)==len(passages)==len(past)==177
    states=[MultiPassage(b,p,lag) for b in (16384,65536) for p in ('round_robin','affinity') for lag in (0,8)]
    count=replay_states(states,source_lengths(upstream));assert count==34987
    results=[]
    for s in states:
        ref=next(r for r in references if (r['mode'],r['placement'],r['budget'],r['lag'])==(s.mode,s.place,s.budget,s.lag))
        assert sorted(s.eligible)==ref['qualified_ordinals']
        single=[r for r in s.measured if len(r['passages'])==1]
        multiple=[r for r in s.measured if len(r['passages'])>=2]
        assert len(single)+len(multiple)==len(s.measured)
        results.append(dict(budget=s.budget,placement=s.place,lag=s.lag,original=len(s.eligible),
                            vanished_after_anchors=len(s.eligible)-len(s.measured),
                            multiplicity=dict(Counter(len(r['passages']) for r in s.measured)),
                            single=group(single),multiple=group(multiple),all_eligible=group(s.measured),
                            fresh_screen=fresh_screen(multiple,sessions,passages)))
    return dict(protocol=digest(OUT/'multi-passage-protocol.md'),trace=digest(SOURCE),
                lag_control=digest(OUT/'feedback-lag-results.json'),arrivals=count,conditions=results)


if __name__=='__main__':
    data=run();atomic_json(OUT/'multi-passage-results.json',data)
    for r in data['conditions']:
        print(r['budget'],r['placement'],r['lag'],r['multiple']['arrivals'],r['multiplicity'],r['fresh_screen']['independent'])
