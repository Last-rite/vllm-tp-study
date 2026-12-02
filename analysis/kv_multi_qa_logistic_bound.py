"""Bound signed question-induced changes with shared historical values and sigmoid saturation."""
import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import read, digest
from analysis.kv_multi_qa_invariance import stats
from analysis.kv_multiple_policy import FIT
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, private_rows
from analysis.kv_rag_row_history import metadata_rows


def extremes(a,b,c,v0,v1,m0,m1):
    return (a+np.minimum(b*v0,b*v1)+np.minimum(c*m0,c*m1),
            a+np.maximum(b*v0,b*v1)+np.maximum(c*m0,c*m1))


def per_row(x,y,fit,cap):
    co=np.array(fit['coef']);bias=fit['intercept']
    a,A=x@co[:13]+bias,y@co[:13]+bias
    b,B=co[13]+co[15]*x[:,12],co[13]+co[15]*y[:,12]
    c,C=co[14]+co[16]*x[:,12],co[14]+co[16]*y[:,12]
    grid=np.unique(np.r_[np.array([0.,.25,.5,.75]),np.geomspace(1.,4096.,57),cap])
    assert 0<=cap<4096
    v0=grid[:-1,None];v1=grid[1:,None]
    cap_n=np.count_nonzero(grid[1:]<=cap)
    result={tag:np.tile(np.array([np.inf,-np.inf,np.inf,-np.inf])[:,None],(1,len(x))) for tag in ('boxed','unrestricted')}
    def absorb(z,lo,hi,low_sample,high_sample):
        z[0]=np.minimum(z[0],lo);z[1]=np.maximum(z[1],hi)
        z[2]=np.minimum(z[2],low_sample);z[3]=np.maximum(z[3],high_sample)
    for m0 in range(-10,1):
        m1=m0+1
        l0,h0=extremes(a,b,c,v0,v1,m0,m1)
        l1,h1=extremes(A,B,C,v0,v1,m0,m1)
        dl,dh=extremes(A-a,B-b,C-c,v0,v1,m0,m1)
        lo=np.maximum(expit(l1)-expit(h0),np.tanh(np.minimum(0.,dl)/4.))
        hi=np.minimum(expit(h1)-expit(l0),np.tanh(np.maximum(0.,dh)/4.))
        sample=[expit(A+B*v+C*m)-expit(a+b*v+c*m) for v in (v0,v1) for m in (m0,m1)]
        mine=np.minimum.reduce(sample);maxe=np.maximum.reduce(sample)
        assert (lo<=mine+1e-12).all() and (maxe<=hi+1e-12).all()
        for tag,n in (('boxed',cap_n),('unrestricted',len(v0))):
            absorb(result[tag],lo[:n].min(axis=0),hi[:n].max(axis=0),mine[:n].min(axis=0),maxe[:n].max(axis=0))
    # The infinite interval is monotone in v for each individual probability.
    tail=grid[-1]
    def tail_interval(intercept,slope,margin):
        min_z=intercept+slope*tail+np.minimum(-10*margin,margin)
        max_z=intercept+slope*tail+np.maximum(-10*margin,margin)
        return np.where(slope<0,0.,expit(min_z)),np.where(slope>0,1.,expit(max_z))
    low0,high0=tail_interval(a,b,c);low1,high1=tail_interval(A,B,C)
    z=result['unrestricted']
    z[0]=np.minimum(z[0],low1-high0);z[1]=np.maximum(z[1],high1-low0)
    # Exact feature equality forces exact equality even in the omitted infinite tail.
    equal=(a==A)&(b==B)&(c==C)
    for z in result.values():z[:,equal]=0.
    return result


def study():
    earlier=read(OUT/'multi-qa-invariance-results.json')
    program=read(FIT);source=PRIVATE/'multi-qa'/'dispatch.json.gz'
    assert digest(source)==read(OUT/'multi-qa-feasibility-results.json')['private']['dispatch']
    tasks=private_rows(source);all_rows=[]
    for r,q,baseline in zip(tasks[::2],tasks[1::2],earlier['rows'],strict=True):
        assert r['request']==q['request']==baseline['request']
        entries=[(metadata_rows(x,w),metadata_rows(y,w)) for x,y in zip(r['spans'],q['spans'],strict=True) for w in 'AB']
        data={}
        for t,models in program['operating_points'].items():
            data[t]={}
            for arm,cap in earlier['max_training_log_drift'].items():
                sides=[per_row(x,y,models['models'][arm],cap) for x,y in entries];effects={}
                for tag,k in [('boxed','training_range_bound_rows'),('unrestricted','unrestricted_bound_rows')]:
                    # Keep each row's earlier numeric terms identical across question variants.
                    change=np.zeros(4)
                    for i,d in enumerate(sides):
                        vals=d[tag].sum(axis=1)
                        change+=vals if i%2==0 else -vals[[1,0,3,2]]
                    bound=max(-change[0],change[1]);attain=max(-change[2],change[3])
                    assert -1e-8<=attain<=bound+1e-8 and bound<=baseline['bounds'][t][arm][k]+1e-7
                    effects[tag]=dict(signed_interval=change[:2].tolist(),finite_grid_extremes=change[2:].tolist(),
                                      absolute_upper_rows=float(bound),finite_grid_witness_rows=float(attain))
                data[t][arm]=effects
        all_rows.append(dict(request=r['request'],results=data))
    summaries={t:{a:{tag:{f:stats([r['results'][t][a][tag][f] for r in all_rows]) for f in ('absolute_upper_rows','finite_grid_witness_rows')}
                         for tag in ('boxed','unrestricted')} for a in earlier['max_training_log_drift']} for t in program['operating_points']}
    return dict(protocol=digest(OUT/'multi-qa-logistic-bound-protocol.md'),earlier=digest(OUT/'multi-qa-invariance-results.json'),
                rows=all_rows,summary=summaries)


if __name__=='__main__':
    d=study();atomic_json(OUT/'multi-qa-logistic-bound-results.json',d)
    print(d['summary']['development_median']['mse'])
