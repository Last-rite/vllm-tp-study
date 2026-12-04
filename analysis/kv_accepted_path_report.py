"""Combine stratified probability samples and publish a comparison in accepted rows per arrival."""
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_downstream_sampling import SAMPLE, prior_vectors, stratum
from analysis.kv_downstream_terms import ROOT,POP
from analysis.kv_long_downstream import LOCK,FROZEN,CONTROL,PRED,scores,split_length
from analysis.kv_onpolicy import TAU
from analysis.kv_overnight_screen import OUT,atomic_json,fingerprint


def estimate():
    raw=read(POP);pairs=raw['pairs'];small=read(SAMPLE);long=read(LOCK);fit=read(FROZEN);cal=read(CONTROL)
    assert cal['passes'] and fit['key_order']==fingerprint(list(pairs)) and fit['predictions']==digest(PRED)
    known,proof=prior_vectors();assert small['existing_sources']==proof
    fixed=small['known_contribution']+small['exact_prefix_and_causal'];N=raw['arrivals']
    m=dict(zip(pairs,np.load(PRED),strict=True));packs={};artifacts={};repeats={}
    for layout in ['downstream','downstream-long0','downstream-long1']:
        p=OUT/(layout+'-device-reveal-scores.npz')
        artifacts[layout]=digest(p)
        if layout=='downstream':
            rc=read(OUT/(layout+'-device-reveal-accounting.json'));assert digest(p)==rc['scores_sha256']
            f=np.load(p)
        else:f=scores(layout,FROZEN)
        with f:
            for name in f.files:
                k,side=name.rsplit('/',1)
                if side=='A':assert k not in packs;packs[k]=f[name]<=TAU
                elif side=='B':assert np.array_equal(f[name],f[k+'/A'])
                else:
                    assert side=='alt';a,b=f[k+'/A'],f[name];assert a.shape==b.shape
                    repeats[k]=dict(rows=len(a),strict_flips=int(np.sum((a>TAU)!=(b>TAU))),score_mae=float(np.abs(a-b).mean()))
    assert set(repeats)==set(long['repeats'])
    gs={**small['picked'],**{'long/'+k:v for k,v in long['groups'].items()}}
    assert set(packs)=={z['id'] for g in gs.values() for z in g['draws']}
    population={}
    for k,r in pairs.items():
        if k in known:continue
        name=stratum(r)
        if name.startswith('long/'):name='long/'+str(split_length(r))+'/'+name.rsplit('/',1)[1]
        population.setdefault(name,[]).append(k)
    assert set(population)==set(gs)
    with np.load(ROOT/'signed.npz') as coeff:
        assert digest(ROOT/'signed.npz')==raw['private_weights']
        terms={k:int(coeff[k]@v.astype(np.int32)) for k,v in packs.items()}
    stats={};totals={}
    for name,group in gs.items():
        frame=population[name];draws=group['draws'];census=group['census'];M=sum(pairs[k]['positive']+pairs[k]['negative'] for k in frame)
        for d in draws:
            k=d['id'];assert k in frame
            assert abs(d['probability']-(pairs[k]['positive']+pairs[k]['negative'])/M)<1e-14
        stats[name]={}
        for method in ('direct','model_assisted'):
            model=method=='model_assisted'
            fixed_part=sum(m[k] for k in frame) if model else 0
            values=[(terms[d['id']]-(m[d['id']] if model else 0))/(1 if census else d['probability']) for d in draws]
            point=fixed_part+(sum(values) if census else mean(values))
            variance=0 if census else float(np.var(values,ddof=1)/len(draws))
            stats[name][method]=dict(total=point,se=variance**.5,draws=len(values),unique=len({d['id'] for d in draws}),population=len(frame))
    for method in ('direct','model_assisted'):
        point=fixed+sum(v[method]['total'] for v in stats.values())
        se=sum(v[method]['se']**2 for v in stats.values())**.5
        totals[method]=dict(estimated_total=point,per_arrival=point/N,se_per_arrival=se/N,
                    normal_95_per_arrival=[(point-1.96*se)/N,(point+1.96*se)/N])
    unmeasured=set(pairs)-set(known)-set(terms)
    exact=fixed+sum(terms.values())
    bounds=[(exact-sum(pairs[k]['negative'] for k in unmeasured))/N,(exact+sum(pairs[k]['positive'] for k in unmeasured))/N]
    return dict(all_arrivals=N,whole_trace_paths=digest(OUT/'on-policy-final-paths.json'),long_sample=digest(LOCK),
         bounded_sample=digest(SAMPLE),frozen_estimator=digest(FROZEN),chunk_agreement=digest(CONTROL),scores=artifacts,exact_prefix=raw['exact_prefix_delta'],
         exact_previous_verifier_pairs=small['known_pairs'],new_distinct_sampled_pairs=len(terms),chunk_size_sensitivity=repeats,
         all_pass_per_arrival=raw['all_pass_delta']/N,deterministic_all_unmeasured_bounds_per_arrival=bounds,estimates=totals,strata=stats)


if __name__=='__main__':
    d=estimate();atomic_json(OUT/'whole-path-accepted-rows.json',d);print('verified light-load effective coverage',d['estimates'])
