"""Compute the complete per-article donor ordering across H100 verifier cutoffs."""
from contextlib import ExitStack
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json


QUANTILES=(.10,.25,.5,.75,.90)


def cutoffs(training):
    xs=np.concatenate(training);w=np.concatenate([np.full(len(a),1./len(a)) for a in training]);order=np.argsort(xs,kind='stable');total=np.cumsum(w[order]);total/=total[-1]
    return {f'q{int(v*100):02d}':float(xs[order[np.searchsorted(total,v)]]) for v in QUANTILES}


def counts(scores,t):return len(scores)-np.searchsorted(scores,t,side='right')


def order_across(a,b,lo,hi):
    points=np.unique(np.r_[lo,hi,a[(a>lo)&(a<=hi)],b[(b>lo)&(b<=hi)]])
    gap=counts(a,points)-counts(b,points);low=int(gap.min());high=int(gap.max())
    if low<0 and high>0:kind='crossing'
    elif low<0:kind='A_dominates'
    elif high>0:kind='B_dominates'
    else:kind='always_equal'
    return dict(order=kind,maximum_A_advantage=max(0,-low),maximum_B_advantage=max(0,high))


def evaluate(tag,thresholds):
    out={k:[] for k in thresholds};cases=[];raw=OUT/(tag+'-device-reveal-scores.npz')
    assert digest(raw)==read(OUT/(tag+'-device-reveal-accounting.json'))['scores_sha256']
    with np.load(raw) as scores:
        for uid in sorted({k.split('/')[0] for k in scores.files}):
            values=np.stack([scores[uid+'/'+w].astype(float) for w in 'AB']);a,b=np.sort(values,axis=1);n=len(a);per_cut={}
            for k,t in thresholds.items():
                failed=values>t;fa,fb=failed.sum(1).astype(int).tolist();per_cut[k]=[fa,fb]
                out[k].append(dict(reuse=1.-(fa+fb)/(2*n),differential_rows=float((failed[0]!=failed[1]).mean()),
                                    abs_gap=abs(fa-fb),oracle_over_uniform=abs(fa-fb)/2))
            m=np.array([v for k,v in per_cut.items() if k.startswith('q')]);j=order_across(a,b,thresholds['q10'],thresholds['q90'])
            j.update(id=uid,failed_by_threshold=per_cut,oracle_over_best_fixed=float(m.mean(axis=0).min()-m.min(axis=1).mean()),
                     named_reversal=(np.diff(per_cut['fixed'])[0]*np.diff(per_cut['development_median'])[0]<0).item())
            cases.append(j)
    cross=[min(x['maximum_A_advantage'],x['maximum_B_advantage']) for x in cases if x['order']=='crossing']
    return dict(source=digest(raw),n=len(cases),thresholds={k:{v:paired([r[v] for r in rows]) for v in rows[0]} for k,rows in out.items()},
                ranks={k:sum(x['order']==k for x in cases) for k in ('A_dominates','B_dominates','crossing','always_equal')},
                crossings_minimum_best_gap_median=float(np.median(cross)) if cross else None,
                crossings_both_advantages_ge_5=sum(v>=5 for v in cross),original_threshold_strict_reversals=sum(x['named_reversal'] for x in cases),
                global_vs_threshold_specific=paired([x['oracle_over_best_fixed'] for x in cases]),rows=cases)


def run():
    train=[];sources={}
    for t in ('rag','transport'):
        p=OUT/(t+'-device-reveal-scores.npz');sources[t]=digest(p);assert sources[t]==read(OUT/(t+'-device-reveal-accounting.json'))['scores_sha256']
        with np.load(p) as z:train.extend(z[k].astype(float) for k in z.files)
    assert len(train)==128
    ts=cutoffs(train);ts.update({k:m['threshold'] for k,m in read(OUT/'rag-fit-lock.json')['arms'].items()})
    panels={tag:evaluate(tag,ts) for tag in ('row-history','capacity-transfer')}
    return dict(protocol=digest(OUT/'threshold-frontier-protocol.md'),training=sources,thresholds=ts,panels=panels)


if __name__=='__main__':
    d=run();atomic_json(OUT/'threshold-frontier-results.json',d)
    for tag,v in d['panels'].items():print(tag,v['ranks'],v['crossings_both_advantages_ge_5'],v['global_vs_threshold_specific'])
