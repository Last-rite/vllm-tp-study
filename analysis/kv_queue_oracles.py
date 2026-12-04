"""Cost-aware donor decisions with separate diagnostic access to measured time."""
from collections import deque
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_measured_queue import inputs,trace,WARM
from analysis.kv_remaining_queue import calibrate,paired_seeds,remaining
from analysis.kv_overnight_screen import OUT,atomic_json


ARMS=('meta_tie','mse_tie','meta_sum','mse_sum','known_service_tie','known_service_sum','known_backlog_meta','known_backlog_and_service')


def select(debt,busy,preferred,service_gap=0.):
    if busy[0]!=busy[1]:return int(busy[0])
    delta=debt[0]-debt[1]+service_gap
    return int(delta>0) if delta else preferred


def simulate(arrivals,families,assignment,cost,est,choices,gaps,slope,arm):
    completions=[deque(),deque()];forecasts=[deque(),deque()];since=[0.,0.]
    lat=[];wait=[];svc=[];routes=[];overrides=0;soft_avail=0
    actual_queue=arm in ('known_backlog_meta','known_backlog_and_service')
    actual_new=arm in ('known_service_tie','known_service_sum','known_backlog_and_service')
    use_sum=arm in ('meta_sum','mse_sum','known_service_sum','known_backlog_and_service')
    model='mse' if arm.startswith('mse') else 'signed_metadata'
    for i,(t,f) in enumerate(zip(arrivals,families,strict=True)):
        for w in (0,1):
            while completions[w] and completions[w][0]<=t:
                since[w]=completions[w].popleft();forecasts[w].popleft()
        busy=[bool(q) for q in completions];m=int(assignment[f]);preferred=int(choices[model][f])^m
        if actual_queue:debt=[q[-1]-t if q else 0. for q in completions]
        else:debt=[remaining(q,since[w],t,'tokens') for w,q in enumerate(forecasts)]
        ordinary=select(debt,busy,preferred)
        if actual_new:
            gap=cost[f,0,m]-cost[f,1,1^m]
            if gap:preferred=int(gap>0)
        else:gap=slope*gaps[model][f]*(1-2*m)
        worker=select(debt,busy,preferred,gap if use_sum else 0.)
        # Only the event engine prices a selected real service for deployable arms.
        q=completions[worker];start=q[-1] if q else t
        if not q:since[worker]=t
        dur=cost[f,worker,worker^m];stop=start+dur;q.append(stop);forecasts[worker].append(est[f])
        if i>=WARM:
            soft_avail+=busy==[True,True] and debt[0]!=debt[1]
            overrides+=busy==[True,True] and debt[0]!=debt[1] and worker!=ordinary
            lat.append(stop-t);svc.append(dur);wait.append(start-t);routes.append(worker)
    return dict(p95_ms=float(np.quantile(lat,.95)),mean_wait_ms=float(np.mean(wait)),mean_service_ms=float(np.mean(svc)),
                busy_unequal_rate=soft_avail/len(lat),overturn_nonzero_rate=overrides/len(lat)),np.array(routes)


def slope_from_training(indices,rows,gpu):
    xx=rows[indices];yy=gpu[indices];return max(0.,float(xx@yy/(xx@xx))) if np.any(xx) else 0.


def run():
    ids,device,pref=inputs();p=read(OUT/'row-history-results.json')['arms']['development_median']['rows']
    assert [r['id'] for r in p]==ids
    gap={m:np.array([r['gap'][m] for r in p]) for m in ('signed_metadata','mse')}
    observed=np.array([r['failed'][0]-r['failed'][1] for r in p]);h=read(OUT/'physical-swap-result.json')['metrics']['wall_ms']['family'];physical_gap=np.array([h[i]['gap'] for i in ids]);n=np.array([r['n'] for r in read(OUT/'physical-swap-device-0.json')['rows']]);halves=[np.argsort(ids)[k::2] for k in (0,1)]
    folds=[];data=[]
    for k,held in enumerate(halves):
        train=halves[1-k];slope=slope_from_training(train,observed,physical_gap);est=calibrate(train,n,device)['tokens'];seeds=[]
        folds.append(dict(heldout=[ids[i] for i in held],ms_per_row=slope))
        for seed in range(96741,96741+64):
            t,fs,m=trace(seed,held,.70,device);arms={}
            for orientation in (m,1-m):
                base=None
                for a in ARMS:
                    r,dest=simulate(t,fs,orientation,device,est,pref,gap,slope,a)
                    if base is None:base=dest
                    r['route_change_vs_meta_tie']=float(np.mean(dest!=base));arms.setdefault(a,[]).append(r)
            seeds.append({a:{k:mean(r[k] for r in pair) for k in pair[0]} for a,pair in arms.items()})
        data.append(seeds)
    def summary(samples):
        mu={a:{v:mean(s[a][v] for s in samples) for v in samples[0][a]} for a in ARMS}
        comparators=[('meta_tie',a) for a in ARMS[1:]]+[('meta_sum','mse_sum'),('mse_tie','mse_sum'),('known_backlog_meta','known_backlog_and_service')]
        dif={a+'__minus__'+b:{k:paired_seeds([s[a][k]-s[b][k] for s in samples]) for k in ('p95_ms','mean_wait_ms','mean_service_ms')} for a,b in comparators}
        return dict(means=mu,savings=dif)
    all_seeds=[{a:{k:sum(len(h)*d[i][a][k] for h,d in zip(halves,data))/len(ids) for k in data[0][i][a]} for a in ARMS} for i in range(64)]
    both=summary(all_seeds);check=read(OUT/'idle-queue-results.json')['loads']['0.7']['pooled']['means']
    for a,key in [('meta_tie','idle_tokens_signed_metadata'),('mse_tie','idle_tokens_mse')]:assert abs(both['means'][a]['p95_ms']-check[key]['p95_ms'])<1e-8
    return dict(protocol=digest(OUT/'queue-oracle-protocol.md'),physical=digest(OUT/'physical-swap-result.json'),folds=folds,
                families=len(ids),arrival_seeds=64,pooled=both,by_fold=[summary(s) for s in data])


if __name__=='__main__':
    d=run();atomic_json(OUT/'queue-oracle-results.json',d)
    for a,v in d['pooled']['means'].items():print(a,round(v['p95_ms'],3),round(v['overturn_nonzero_rate'],5))
