"""Audit provenance and novelty of pairs of complete shared passages without model labels."""
from collections import Counter
from itertools import combinations
from statistics import median

from analysis.kv_cache_residency import digest, read
from analysis.kv_feedback_lag import replay_states, source_lengths
from analysis.kv_multiple_passages import MultiPassage
from analysis.kv_overnight_screen import OUT, atomic_json, fingerprint
from analysis.kv_rag_resident_changes import SOURCE


class PairState(MultiPassage):
    def __init__(self,budget,placement,lag,catalog,sessions,old):
        super().__init__(budget,placement,lag)
        self.catalog=catalog;self.old_sessions=sessions;self.old=old
        self.pairs=[];self.eligible_source=Counter();self.old_frequency=Counter()

    def dispatch(self,r,turn):
        if r.full.prompt not in self.catalog:
            self.catalog[r.full.prompt]=(r.full.length,{k:(v[0],v[1]) for k,v in r.passages.items()})
        return super().dispatch(r,turn)

    def qualify(self,req,pairs):
        super().qualify(req,pairs)
        if not self.measured or self.measured[-1]['ordinal']!=self.ordinal:return
        row=self.measured[-1]
        if row['full']<2 or not 3072<=row['n']<=6144 or row['coverage'][0]!=row['coverage'][1]:return
        if row['session'] in self.old_sessions:return
        ids=set(row['passages'])&set(self.old)
        for cohort in {self.old[key] for key in ids}:self.eligible_source[cohort]+=1
        self.old_frequency.update(ids)
        full=[(k,a,b) for k,a,b in pairs if req.passages[k][0]+req.passages[k][1]<=row['n']-32]
        assert len(full)==row['full']
        for left,right in combinations(full,2):
            keys=(left[0],right[0]);length=sum(req.passages[k][1] for k in keys)
            origin=history=joint=0;bounded=True
            for w in (1,2):
                origins=[p[w][3] for p in (left,right)]
                historical=[p[w][1][0] for p in (left,right)]
                origin+=origins[0]==origins[1];history+=historical[0]==historical[1]
                joint+=origins[0]==origins[1] and historical[0]==historical[1]
                for key,ori,h in zip(keys,origins,historical,strict=True):
                    for old in (ori,h):
                        prompt,spans=self.catalog[old]
                        s,n=spans[key];assert n==req.passages[key][1]
                        bounded &= prompt<=6144 and s+n<=prompt-32
            self.pairs.append(dict(ordinal=row['ordinal'],session=row['session'],focal=list(keys),rows=length,
                                   unused=sum(k not in self.old for k in keys),both_origins=origin,
                                   both_histories=history,joint=joint,bounded=bool(bounded)))


def aggregate(candidates):
    pairs={tuple(sorted(r['focal'])) for r in candidates}
    ids={k for pair in pairs for k in pair}
    sessions={r['session'] for r in candidates}
    reps=[];used=set();ss=set()
    for row in sorted(candidates,key=lambda r:fingerprint('pair-selection-v1',r['session'],r['ordinal'],r['focal'])):
        if row['session'] in ss or used.intersection(row['focal']):continue
        reps.append(row);ss.add(row['session']);used.update(row['focal'])
    return dict(pairs_with_repetition=len(candidates),distinct_pairs=len(pairs),distinct_focal_ids=len(ids),
                distinct_sessions=len(sessions),distinct_arrivals=len({r['ordinal'] for r in candidates}),
                rows_median=median(r['rows'] for r in candidates) if candidates else None,
                disjoint_upper_bound=min(len(sessions),len(ids)//2,len(pairs)),greedy_disjoint=len(reps),
                same_source_counts={k:dict(Counter(r[k] for r in candidates)) for k in ('both_origins','both_histories','joint')},
                roster=reps)


def run():
    controls=read(OUT/'multi-passage-results.json')['conditions']
    lengths=source_lengths(read(OUT/'rag-residency.json'))
    files=('rag-transfer','transport','row-history','capacity-transfer')
    catalog={};sessions=set();old={}
    for cohort in files:
        for r in read(OUT/(cohort+'-cohort.json'))['rows']:
            old[r['passage']]=cohort;sessions.add(r['session_sha256'])
    assert len(old)==len(sessions)==177
    states=[PairState(r['budget'],r['placement'],r['lag'],catalog,sessions,old) for r in controls]
    n=replay_states(states,lengths);assert n==34987
    out=[]
    for s,ref in zip(states,controls,strict=True):
        avail={r['ordinal'] for r in s.pairs}
        assert len(avail)==ref['fresh_screen']['eligibility']['new_session_in_range']
        by_class={i:dict(all_inputs=aggregate([r for r in s.pairs if r['unused']==i]),
                         bounded=aggregate([r for r in s.pairs if r['unused']==i and r['bounded']])) for i in (0,1,2)}
        out.append(dict(budget=s.budget,placement=s.place,lag=s.lag,eligible_requests=len(avail),
                        familiar_studies=dict(s.eligible_source),familiar_counts=s.old_frequency.most_common(),
                        by_unused_focal_ids=by_class))
    return dict(protocol=digest(OUT/'multi-passage-pair-protocol.md'),reference=digest(OUT/'multi-passage-results.json'),
                trace=digest(SOURCE),arrivals=n,conditions=out)


if __name__=='__main__':
    d=run();atomic_json(OUT/'multi-passage-pair-results.json',d)
    for x in d['conditions']:
        print(x['budget'],x['placement'],x['lag'],[(k,v['bounded']['distinct_pairs'],v['bounded']['greedy_disjoint'])
                                                   for k,v in x['by_unused_focal_ids'].items()])
