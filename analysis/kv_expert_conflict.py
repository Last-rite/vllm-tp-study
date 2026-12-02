"""Cross-fit the base experts before calibrating a switch-on-metadata-ambiguity rule."""
from contextlib import ExitStack
from statistics import mean,median

import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json,fingerprint
from analysis.kv_rag_row_history import cohorts
from analysis.kv_rag_row_robustness import fold
from analysis.kv_rag_transfer_eval import fit_model,pred


def normalize(row):
    choices=row['choices'];gap=row['gap'] if 'gap' in row else row['gaps']
    return dict(id=row['id'],m=choices['signed_metadata'],h=choices['mse'],mg=gap['signed_metadata'],hg=gap['mse'],f=row['failed'])


def delta(r):
    return r['f'][r['m']]-r['f'][r['h']]


def summarize(train,test):
    into=[r for r in train if r['m']!=r['h']]
    assert len(into)>=4
    low=median(abs(r['mg']) for r in into);high=median(abs(r['hg']) for r in into);assert min(low,high)>0
    def visible(r):return np.log1p([abs(r['mg']),abs(r['hg'])])
    X=np.array([visible(r) for r in into])
    model=fit_model(X,np.array([delta(r) for r in into]),True)
    frequency=mean(abs(r['mg'])<=low for r in into)
    masks={a:[] for a in ('never','always','close_metadata','relative_confidence','ridge','hash','oracle')}
    cases=[]
    for r in test:
        can=r['m']!=r['h'];g=delta(r);take=dict(never=False,always=True,close_metadata=abs(r['mg'])<=low,
                 relative_confidence=abs(r['hg'])/high>abs(r['mg'])/low,ridge=pred(model,visible(r))>0,
                 hash=int(fingerprint('retrospective-gate',r['id'])[:12],16)/16**12<frequency,oracle=g>0)
        for a,x in take.items():masks[a].append(bool(can and x))
        cases.append(dict(id=r['id'],disagreement=can,base_saving=g,take={a:masks[a][-1] for a in take}))
    stats={}
    for a,mask in masks.items():
        gains=[delta(r) if pick else 0 for r,pick in zip(test,mask)]
        conflict=[g for r,g in zip(test,gains) if r['m']!=r['h']]
        stats[a]=dict(vs_metadata=paired(gains),vs_history=paired([g-delta(r) for r,g in zip(test,gains)]),history_takeovers=sum(mask),
            wins=sum(g>0 for g in gains),losses=sum(g<0 for g in gains),saving_per_disagreement=mean(conflict) if conflict else None)
    return dict(train_disagreements=len(into),test_families=len(test),test_disagreements=sum(c['disagreement'] for c in cases),
                metadata_close_cutoff_rows=low,history_median_rows=high,ridge=model,stats=stats,cases=cases)


def run():
    dev,_=cohorts();results={}
    with ExitStack() as stack:
        def scores(n):
            a=stack.enter_context(np.load(OUT/(n+'.npz')));return {k:a[k] for k in a.files}
        h=scores('row-history-device-history-scores');y={**scores('rag-device-reveal-scores'),**scores('transport-device-reveal-scores')}
        old=read(OUT/'row-history-results.json');new=read(OUT/'capacity-transfer-results.json')
        for name,settings in read(OUT/'row-history-lock.json')['arms'].items():
            tau=settings['threshold'];train=[]
            for a,b in [(dev[:32],dev[32:]),(dev[32:],dev[:32])]:
                train.extend(normalize(r) for r in fold(a,b,h,y,tau))
            x1=[normalize(r) for r in old['arms'][name]['rows']];x2=[normalize(r) for r in new['arms'][name]['rows']]
            assert len({r['id'] for r in train+x1+x2})==177
            a=np.array([delta(r) for r in x1]);b=np.array([delta(r) for r in x2]);rng=np.random.default_rng(641796)
            da=rng.choice(a,(50000,len(a))).mean(axis=1);db=rng.choice(b,(50000,len(b))).mean(axis=1)
            bootstrap=rng.choice(b,(50000,len(a))).mean(axis=1)
            results[name]=dict(original=summarize(train,x1),transfer=summarize(train,x2),population_comparison=dict(
                original_minus_transfer=float(a.mean()-b.mean()),independent_bootstrap_95=np.quantile(da-db,[.025,.975]).tolist(),
                transfer_resamples_of_17_at_least_original_mean=float(np.mean(bootstrap>=a.mean()))))
    return dict(protocol=digest(OUT/'conflict-gate-protocol.md'),original=digest(OUT/'row-history-results.json'),
               transfer=digest(OUT/'capacity-transfer-results.json'),results=results)


if __name__=='__main__':atomic_json(OUT/'conflict-gate.json',run())
