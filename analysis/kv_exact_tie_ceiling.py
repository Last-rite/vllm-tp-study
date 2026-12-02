"""Exhaustive attainable latency for tie-breakers on the fixed 32-arrival test schedules."""
from itertools import product
from statistics import mean
import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_measured_queue import inputs
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_progress_trial import ROOT,load
from analysis.kv_remaining_queue import replay


LIMIT=2_000_000


def percentile_key(latencies):
    if len(latencies)!=28:raise ValueError('frozen pilot expects 28 scored arrivals')
    x=sorted(latencies)
    return 35*x[25]+65*x[26]


def available(state,t,margin_ns=0):
    live=tuple(tuple(x for x in q if x[1]>t) for q in state)
    if bool(live[0])!=bool(live[1]):return live,(int(bool(live[0])),)
    values=[]
    for q in live:
        if not q:values.append(0);continue
        start,_,forecast=q[0];assert start<=t
        values.append(max(0,forecast-(t-start))+sum(job[2] for job in q[1:]))
    return live,(0,1) if abs(values[0]-values[1])<=margin_ns else (int(values[0]>values[1]),)


def send(state,w,t,duration,forecast):
    q=state[w];begin=q[-1][1] if q else t;finish=begin+duration
    queue=q+((begin,finish,forecast),)
    updated=(queue,state[1]) if w==0 else (state[0],queue)
    return updated,finish-t


def independent_price(rows,route):
    end=[0,0];lat=[]
    for (t,_,cost,_),w in zip(rows,route,strict=True):
        end[w]=max(t,end[w])+cost[w]
        lat.append(end[w]-t)
    result=percentile_key(lat[4:])
    assert abs(result/100.-np.quantile(lat[4:],.95))<1e-4
    return result


def policy(rows,pref):
    q=((),());route=[];ties=0
    for t,f,cost,estimate in rows:
        live,opts=available(q,t)
        if len(opts)==2:
            ties+=1;w=int(cost[0]>cost[1]) if pref is None else pref[f]
        else:w=opts[0]
        q,_=send(live,w,t,cost[w],estimate);route.append(w)
    return dict(p95_ms=independent_price(rows,route)/1e8,route=route,ties=ties)


def tree(rows):
    leaves=0;decisions=0;min_value=max_value=None;best=None
    def visit(i,q,prefix,lat):
        nonlocal leaves,decisions,min_value,max_value,best
        if leaves>=LIMIT:return
        if i==len(rows):
            leaves+=1;v=percentile_key(lat[4:])
            if min_value is None or v<min_value:min_value=v;best=prefix
            if max_value is None or v>max_value:max_value=v
            return
        t,f,cost,estimate=rows[i];live,opts=available(q,t)
        decisions+=len(opts)==2
        for w in opts:
            state,elapsed=send(live,w,t,cost[w],estimate)
            visit(i+1,state,prefix+[w],lat+[elapsed])
    visit(0,((),()),[],[])
    assert min_value==independent_price(rows,best)
    return dict(complete=leaves<LIMIT,leaves=leaves,branch_points=decisions,
                best_observed_p95_ms=min_value/1e8,worst_observed_p95_ms=max_value/1e8,best_observed_route=best)


def trial_inputs():
    plan=read(OUT/'progress-h100-plan.json');router=load(ROOT/'router.json.gz')
    ids,service,choices=inputs();mapping=np.array(router['mapping'])
    assert ids==plan['families'] and [r['id'] for r in router['cases']]==ids
    lengths=np.array([len(row['Z']['tokens']) for row in router['cases']])/1000.

    for trial in plan['trials']:
        linear,quadratic=trial['quadratic_ms']
        predictions=np.maximum(1.,linear*lengths+quadratic*lengths**2)
        ts=trial['offsets_ns'];fam=trial['stream']
        rows=[(t,f,[round(1e6*service[f,w,w^int(mapping[f])]) for w in (0,1)],round(1e6*predictions[f])) for t,f in zip(ts,fam,strict=True)]
        yield trial, rows, service, mapping, predictions, choices


def run():
    plan=read(OUT/'progress-h100-plan.json')
    trials=[];work=[]
    for trial,rows,service,mapping,predictions,choices in trial_inputs():
        ts=trial['offsets_ns'];fam=trial['stream']
        ordinary={}
        for arm in ('signed_metadata','mse'):
            choice={f:int(v)^int(mapping[f]) for f,v in enumerate(choices[arm])}
            measured=policy(rows,choice)
            reference=replay(np.array(ts)/1e6,fam,mapping,service,predictions,choices[arm],'tokens',warmup=4,prefer_idle=True)
            assert abs(reference['p95_ms']-measured['p95_ms'])<.00005
            ordinary[arm]=measured
        ordinary['greedy_known_service']=policy(rows,None)
        exact=tree(rows)
        if exact['complete']:
            assert all(exact['best_observed_p95_ms']<=v['p95_ms']+1e-9<=exact['worst_observed_p95_ms']+1e-8 for v in ordinary.values())
            base=ordinary['signed_metadata']['p95_ms'];best=exact['best_observed_p95_ms']
            exact['maximum_p95_saving_ms']=base-best;exact['maximum_p95_saving_percent']=100*(base-best)/base
        trials.append(dict(seed=trial['seed'],fold=trial['fold'],ordinary=ordinary,tie_tree=exact))
        work.append(rows)
    groups=[]
    for fold in (0,1):
        indices=[i for i,s in enumerate(plan['trials']) if s['fold']==fold]
        held=plan['trials'][indices[0]]['heldout'];assert sorted(held)==sorted(plan['trials'][indices[1]]['heldout'])
        best=None;best_r=None;count=0
        for logical in product((0,1),repeat=len(held)):
            count+=1
            physical={f:w^int(mapping[f]) for f,w in zip(held,logical,strict=True)}
            p=[policy(work[i],physical)['p95_ms'] for i in indices];value=mean(p)
            if best is None or value<best:
                best=value;best_r=dict(logical=list(logical),heldout=held,per_trial=p)
        base=mean(trials[i]['ordinary']['signed_metadata']['p95_ms'] for i in indices)
        groups.append(dict(fold=fold,tables=count,validation_seeds=[trials[i]['seed'] for i in indices],
                           best_table=best_r,best_mean_p95_ms=best,baseline_mean_p95_ms=base,
                           maximum_mean_saving_ms=base-best,maximum_mean_saving_percent=100*(base-best)/base))
    return dict(protocol=digest(OUT/'exact-tie-ceiling-protocol.md'),plan=digest(OUT/'progress-h100-plan.json'),
                empirical_service=digest(OUT/'physical-swap-result.json'),rounding='service table to nearest nanosecond',
                trials=trials,fixed_tables=groups)


if __name__=='__main__':
    d=run();atomic_json(OUT/'exact-tie-ceiling-results.json',d)
    print('trace ceilings',[(s['seed'],s['tie_tree']['leaves'],s['tie_tree'].get('maximum_p95_saving_ms')) for s in d['trials']])
    print('fixed rule ceilings percent',[s['maximum_mean_saving_percent'] for s in d['fixed_tables']])
