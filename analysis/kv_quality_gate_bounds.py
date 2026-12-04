"""Article-paired F1 bounds for both measured choices, and rare-loss sensitivity."""
from statistics import mean
import numpy as np
from scipy.stats import beta
from analysis.kv_cache_residency import digest,read
from analysis.kv_overnight_screen import OUT,atomic_json


def summarize(dense,candidates):
    delta=np.asarray(candidates)-np.asarray(dense)[:,None]
    assert delta.shape==(len(dense),2)
    n=len(dense);risk=int((delta.min(1)<0).sum())
    rng=np.random.default_rng(43113);ix=rng.integers(0,n,(20000,n))
    out={}
    for name,x in [('equal_donor_mixture',delta.mean(1)),('best_available',delta.max(1)),('worst_available',delta.min(1))]:
        lower=float(np.quantile(x[ix].mean(1),.05))
        out[name]=dict(mean=float(x.mean()),one_sided_lower_95=lower,exceeds_minus_one_point=lower>-.01,
                       changed_articles=int((x!=0).sum()))
    event_upper=1. if risk==n else float(beta.ppf(.95,risk+1,n-risk))
    return dict(families=n,possible_loss_articles=risk,possible_loss_one_sided_upper_95=event_upper,
                differences=out)


def run():
    paths=[OUT/f'quality-{i}-answers.json' for i in (0,1)];data=[r for p in paths for r in read(p)['rows']]
    assert len(data)==len({r['id'] for r in data})==16
    dense=[r['dense']['f1'] for r in data];arms={}
    for threshold in ('fixed','development_median'):
        donors=[[r['arms'][w+'/'+threshold] for w in 'AB'] for r in data]
        values=[[d['f1'] for d in pair] for pair in donors]
        g=summarize(dense,values)
        g.update(different_sequence_by_donor=sum(a['sequence_sha256']!=b['sequence_sha256'] for a,b in donors),
                 different_f1_by_donor=sum(a['f1']!=b['f1'] for a,b in donors),dense_exact=sum(r['dense']['em'] for r in data))
        arms[threshold]=g
    return dict(sources={p.name:digest(p) for p in paths},protocol=digest(OUT/'qaf1-gate-protocol.md'),dense_f1=mean(dense),thresholds=arms)


if __name__=='__main__':
    d=run();atomic_json(OUT/'qaf1-gate-result.json',d)
    for k,v in d['thresholds'].items():print(k,v)
