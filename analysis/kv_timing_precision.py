"""Two-level uncertainty on already measured counterbalanced H100 prefills."""
from itertools import product
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_long_service import triplet_gaps
from analysis.kv_overnight_screen import OUT,atomic_json


def interval(x):
    lo,hi=np.percentile(x,[2.5,97.5])
    return dict(interval=[float(lo),float(hi)],mean=float(np.mean(x)),sd=float(np.std(x,ddof=1)),width=float(hi-lo))


def run():
    references=read(OUT/'physical-swap-result.json')['metrics']['wall_ms'];held=references['family']
    traces=[read(OUT/f'physical-swap-device-{i}.json')['rows'] for i in range(2)]
    decisions=read(OUT/'row-history-lock.json')['arms']['development_median']['rows']
    assert [r['id'] for r in traces[0]]==[r['id'] for r in traces[1]]==[r['id'] for r in decisions]
    rng=np.random.default_rng(471903);draws=20000;full=[];short=[];fixed=[]
    for a,b in zip(*traces,strict=True):
        ga=np.array(triplet_gaps(a['samples'],'wall_ms')[0]);gb=np.array(triplet_gaps(b['samples'],'wall_ms')[0])
        by_order=[[i for i,t in enumerate(a['samples']) if t[0]['worker']==w] for w in 'AB']
        assert all(len(group)==2 for group in by_order)
        assert all(xx[0]['worker']!=yy[0]['worker'] for xx,yy in zip(a['samples'],b['samples'],strict=True))
        take=np.column_stack([rng.choice(g,size=(draws,2),replace=True) for g in by_order])
        full.append((np.median(ga[take],axis=1)+np.median(gb[take],axis=1))/2)
        options=np.array(list(product(*by_order)))
        variants=(np.mean(ga[options],axis=1)+np.mean(gb[options],axis=1))/2
        short.append(rng.choice(variants,draws))
        value=(np.median(ga)+np.median(gb))/2;assert abs(value-held[a['id']]['gap'])<1e-10
        fixed.append(value)
    fixed=np.array(fixed);full=np.stack(full,axis=1);short=np.stack(short,axis=1)
    n=len(fixed);articles=rng.integers(0,n,size=(draws,n));out={}
    for comparator in ('signed_metadata','row_metadata'):
        # A-minus-B contributes positively when comparator picks A and history picks B.
        sign=np.array([r['choices']['mse']-r['choices'][comparator] for r in decisions])
        effect=sign*fixed;point=float(effect.mean())
        expected=references['effects'][comparator]['savings_ms']['mean'];assert abs(point-expected)<1e-10
        family_only=effect[articles].mean(1)
        repeat_only=(full*sign).mean(1)
        inner=rng.integers(draws,size=articles.shape)
        both=(full[inner,articles]*sign[articles]).mean(1)
        cheaper=(short*sign).mean(1)
        out[comparator]=dict(articles=n,switched=int((sign!=0).sum()),published_ms=point,
            article_only=interval(family_only),timing_only=interval(repeat_only),article_and_timing=interval(both),
            two_triplets_each_card=interval(cheaper),two_triplet_change_from_published=interval(cheaper-point),
            empirical_article_planning={str(k):interval(rng.choice(effect,(draws,k)).mean(1)) for k in (24,48)})
    return dict(protocol=digest(OUT/'timing-precision-protocol.md'),physical_source=digest(OUT/'physical-swap-result.json'),
                raw_cards=[digest(OUT/f'physical-swap-device-{i}.json') for i in range(2)],draws=draws,comparisons=out)


if __name__=='__main__':
    d=run();atomic_json(OUT/'timing-precision-results.json',d)
    for comparator,v in d['comparisons'].items():
        print(comparator, {k:v[k]['interval'] for k in ('article_only','timing_only','article_and_timing','two_triplet_change_from_published')})
