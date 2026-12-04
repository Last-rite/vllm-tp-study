"""Bound how much changing the final question can move a frozen history router."""
import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import digest, read
from analysis.kv_multiple_policy import FIT
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, private_rows
from analysis.kv_rag_row_history import metadata_rows
from analysis.kv_wrapped_quality_policy import signed_input


def bound(x0,x1,co,drift_max):
    dx=x1-x0
    dd=dx[:,12]
    delta=dx@co[:13]
    # Main v and margin terms are the same in the two counterfactuals.
    candidates=np.stack([np.abs(delta+dd*(co[15]*v+co[16]*m)) for v in (0.,drift_max) for m in (-10.,1.)])
    boxed=np.tanh(candidates.max(axis=0)/4.)
    base=np.maximum(abs(delta-10*dd*co[16]),abs(delta+dd*co[16]))
    universal=np.where(dd*co[15]!=0.,1.,np.tanh(base/4.))
    return float(boxed.sum()),float(universal.sum())


def actual_prob(x,v,m,coef,intercept):
    d=x[:,12]
    return expit(intercept+x@coef[:13]+coef[13]*v+coef[14]*m+d*(coef[15]*v+coef[16]*m))


def stats(xs):
    return dict(min=float(min(xs)),median=float(np.median(xs)),p90=float(np.quantile(xs,.9)),max=float(max(xs)))


def run():
    qa=read(OUT/'multi-qa-feasibility-results.json');source=PRIVATE/'multi-qa'/'dispatch.json.gz'
    assert digest(source)==qa['private']['dispatch'] and digest(FIT)==qa['fit']
    tasks=private_rows(source);program=read(FIT);n=len(tasks)//2
    assert n==qa['selected'] and len(tasks)==2*n
    past=OUT/'row-history-device-history-scores.npz'
    assert digest(past)==program['sources'][past.name]
    with np.load(past) as histories:
        train=np.concatenate([histories[k+'/'+w] for k in program['train_ids'] for w in 'AB'])
    limits={arm:float(np.log1p(train[:,j].max()/program['scales'][j-1])) for j,arm in ((1,'mse'),(2,'l1'))}
    rng=np.random.default_rng(640037);details=[];checks=0
    for a,b in zip(tasks[::2],tasks[1::2],strict=True):
        assert a['request']==b['request'] and a['id']!=b['id']
        v0=set(a['spans'][0]['views']['Z']['tokens'][-32:]);v1=set(b['spans'][0]['views']['Z']['tokens'][-32:])
        entries=[]
        for orig,new in zip(a['spans'],b['spans'],strict=True):
            assert orig['id']==new['id'] and signed_input(orig)[0][0]==signed_input(new)[0][0]
            for w in 'AB':
                assert orig['views'][w]==new['views'][w] and orig['views'][w+'2']==new['views'][w+'2']
                entries.append((metadata_rows(orig,w),metadata_rows(new,w)))
        exact=all(np.array_equal(x,y) for x,y in entries)
        dis_same=sum(np.array_equal(x[:,12],y[:,12]) for x,y in entries)
        effects={}
        for t,cfg in program['operating_points'].items():
            effects[t]={}
            for arm,cap in limits.items():
                fit=cfg['models'][arm];co=np.array(fit['coef'])
                box=unrestricted=0.;delta_draw=np.zeros(16)
                for i,(x,y) in enumerate(entries):
                    local,universal=bound(x,y,co,cap)
                    assert local<=universal+1e-9
                    box+=local;unrestricted+=universal
                    for j in range(len(delta_draw)):
                        v=rng.uniform(0,cap,len(x));m=rng.uniform(-10,1,len(x))
                        gap=(actual_prob(y,v,m,co,fit['intercept'])-actual_prob(x,v,m,co,fit['intercept'])).sum()
                        assert abs(gap)<=local+1e-9
                        delta_draw[j]+=gap*(1 if i%2==0 else -1)
                        checks+=1
                assert np.max(abs(delta_draw))<=box+1e-9
                if exact:assert box==unrestricted==0 and np.all(delta_draw==0)
                effects[t][arm]=dict(training_range_bound_rows=box,unrestricted_bound_rows=unrestricted)
        details.append(dict(request=a['request'],exact_feature_identity=exact,unchanged_dissimilarities=dis_same,
                            same_length=len(a['spans'][0]['views']['Z']['tokens'])==len(b['spans'][0]['views']['Z']['tokens']),
                            last32_set_jaccard=len(v0&v1)/len(v0|v1),bounds=effects))
    summary={t:{arm:{field:stats([r['bounds'][t][arm][field] for r in details])
                    for field in ('training_range_bound_rows','unrestricted_bound_rows')} for arm in limits}
             for t in program['operating_points']}
    return dict(protocol=digest(OUT/'multi-qa-invariance-protocol.md'),qa=digest(OUT/'multi-qa-feasibility-results.json'),
                fit=digest(FIT),training_source=digest(past),max_training_log_drift=limits,rows=details,summary=summary,
                requests=n,equal_length=sum(r['same_length'] for r in details),exact_pairs=sum(r['exact_feature_identity'] for r in details),
                dissimilarity_unchanged=sum(r['unchanged_dissimilarities'] for r in details),donor_span_pairs=4*n,
                anchor_set_overlap=stats([r['last32_set_jaccard'] for r in details]),functional_checks=checks)


if __name__=='__main__':
    d=run();atomic_json(OUT/'multi-qa-invariance-results.json',d)
    print(d['requests'],d['exact_pairs'],d['dissimilarity_unchanged'],d['anchor_set_overlap'],d['summary']['development_median'])
