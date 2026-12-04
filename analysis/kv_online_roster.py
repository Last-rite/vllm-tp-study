"""Certify independent two-passage sample sizes under three nested exclusions."""
from math import floor
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from analysis.kv_cache_residency import digest, read
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_joint_opportunity import weights
from analysis.kv_multi_online import Audit
from analysis.kv_overnight_screen import OUT, atomic_json
from analysis.kv_rag_resident_changes import SOURCE, read_records, request


def solve(candidates, excluded):
    unique = {}
    for rank,i,s,p,q in sorted(candidates):
        if p in excluded or q in excluded:
            continue
        unique.setdefault((s,p,q),(rank,i))
    if not unique:
        return dict(available_triples=0,eligible_arrivals=0,maximum=0,upper=0,proven=True,roster=[])
    keys = list(unique)
    group = {}
    rr,cc = [],[]
    for j,(s,p,q) in enumerate(keys):
        assert p<q
        for k in (('session',s),('passage',p),('passage',q)):
            rr.append(group.setdefault(k,len(group)))
            cc.append(j)
    A=csc_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(group),len(keys)))
    fit=milp(-np.ones(len(keys)),integrality=np.ones(len(keys)),bounds=Bounds(0,1),
             constraints=LinearConstraint(A,0,1),options=dict(mip_rel_gap=0.,time_limit=30.))
    if fit.x is None or fit.mip_dual_bound is None:
        raise ValueError('set packing did not produce a feasible solution and a bound')
    x=np.rint(fit.x).astype(int)
    assert np.abs(fit.x-x).max()<1e-5 and np.all((A@x)<=1)
    n=int(x.sum());upper=floor(-float(fit.mip_dual_bound)+1e-6)
    assert n<=upper and abs(float(fit.fun)+n)<1e-5
    selected=[dict(ordinal=unique[keys[j]][1],session=keys[j][0],focal=list(keys[j][1:])) for j in np.flatnonzero(x)]
    assert len({r['session'] for r in selected})==len(selected)
    assert len({k for r in selected for k in r['focal']})==len(selected)*2
    return dict(available_triples=len(unique),eligible_arrivals=len({i for _,i,_,p,q in candidates if p not in excluded and q not in excluded}),
                maximum=n if upper==n else None,feasible=n,upper=upper,proven=n==upper,roster=selected)


def run():
    cohort=read(OUT/'multi-passage-cohort.json')['rows']
    selected={r['ordinal']:r for r in cohort}
    seen_sessions={r['session'] for r in cohort}
    staged={s['passage'] for r in cohort for s in r['spans']}
    previous=set()
    for name in ('rag-transfer','transport','row-history','capacity-transfer'):
        for r in read(OUT/(name+'-cohort.json'))['rows']:
            seen_sessions.add(r['session_sha256']);previous.add(r['passage'])
    assert len(staged)==48 and len(previous)==177 and staged<=previous
    geometry=read(OUT/'multi-passage-online-results.json')['conditions']
    refs={r['load_percent']:r for r in geometry if r['budget']==65536 and r['queue']=='remaining'}
    queue=read(OUT/'joint-opportunity-results.json')['conditions']
    control={r['load_percent']:r for r in queue if r['budget']==65536 and r['queue']=='remaining' and r['duration_law']=='clipped_length'}
    traces=read_records(SOURCE);lengths=source_lengths(read(OUT/'rag-residency.json'))
    work=weights(traces,lengths)['clipped_length'];ts=[int(r['timestamp']) for r in traces];span=ts[-1]-ts[0]
    catalog={}
    states=[Audit(65536,'remaining','clipped_length',p,100*sum(work),2*p*span,
                  catalog=catalog,staged=selected,old_sessions=seen_sessions) for p in sorted(refs)]
    for i,raw in enumerate(traces):
        r=request(raw,lengths)
        loc=(r.full.length,{k:a for k,(a,_,_) in r.passages.items()})
        assert catalog.setdefault(r.full.prompt,loc)==loc
        for s in states:s.arrive(r,i,ts[i]-ts[0],work[i])
    out=[]
    for s in states:
        proof=s.report(span,len(traces),control[s.offered]);assert proof==refs[s.offered]
        scopes={name:solve(s.examples,forbid) for name,forbid in [('all',set()),('exclude_staged_48',staged),('exclude_all_177',previous)]}
        assert len(proof['greedy_roster'])<=scopes['all']['upper']
        out.append(dict(load=s.offered,event_sha256=proof['event_sha256'],greedy=len(proof['greedy_roster']),scopes=scopes))
    return dict(protocol=digest(OUT/'online-roster-protocol.md'),source=digest(OUT/'multi-passage-online-results.json'),conditions=out)


if __name__=='__main__':
    d=run();atomic_json(OUT/'online-roster-results.json',d)
    for s in d['conditions']:print(s['load'],s['greedy'],{k:(v['eligible_arrivals'],v['maximum'],v['upper']) for k,v in s['scopes'].items()})
