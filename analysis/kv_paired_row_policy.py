"""Fit a worker-symmetric disagreement model and an antisymmetric loser model per shared row."""
import argparse
from contextlib import ExitStack
from statistics import mean

import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import digest, read
from analysis.kv_capacity_transfer import cases as larger_cases
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT, atomic_json
from analysis.kv_rag_row_history import cohorts, logit_fit, row_features
from analysis.kv_rag_transfer_eval import meta, pred, select


ARMS=('row_metadata','mse')
PANELS=('row-history','capacity-transfer')


def design(a,b):
    assert a.ndim==2 and a.shape==b.shape
    diff=a-b
    return np.column_stack(((a+b)*.5,abs(diff))),diff


def features(e,hist,scales,tau):
    sides=[row_features(e,w,hist[e['id']+'/'+w],scales,tau) for w in 'AB']
    return {m:design(sides[0][m],sides[1][m]) for m in ARMS}


def fit_pair(designs,labels):
    sym=[];all_y=[];size_weights=[];direction=[];loser=[];dec_weights=[]
    for (common,delta),(a,b) in zip(designs,labels,strict=True):
        d=a!=b;n=len(a);s=int(d.sum());sym.append(common);all_y.append(d);size_weights.append(np.full(n,1/n))
        if s:
            direction.extend((delta[d],-delta[d]));loser.extend((a[d],b[d]));dec_weights.extend([np.full(s,.5/s)]*2)
    mech=logit_fit(np.concatenate(sym),np.concatenate(all_y).astype(float),np.concatenate(size_weights))
    cond=logit_fit(np.concatenate(direction),np.concatenate(loser).astype(float),np.concatenate(dec_weights))
    assert abs(cond['intercept'])<1e-7
    return dict(disagreement=mech,direction=cond['coef'])


def probabilities(model,pair):
    sym,delta=pair
    p=expit(pred(model['disagreement'],sym));q=expit(delta @ np.asarray(model['direction']))
    return p,q,float(p@(2*q-1))


def freeze():
    first,small=cohorts();large=larger_cases();base=read(OUT/'row-history-lock.json')
    tau=base['arms']['development_median']['threshold'];scales=base['scales'];sources={};preds={};rows={}
    with ExitStack() as files:
        def scores(name):
            path=OUT/(name+'-scores.npz');sources[name]=digest(path)
            assert sources[name]==read(OUT/(name+'-accounting.json'))['scores_sha256']
            return files.enter_context(np.load(path))
        hist= scores('row-history-device-history');ys=[scores(t+'-device-reveal') for t in ('rag','transport')]
        truth={k:v[k] for v in ys for k in v.files}
        assert set(truth)=={e['id']+'/'+w for e in first for w in 'AB'}
        xx=[features(e,hist,scales,tau) for e in first]
        labels=[tuple(truth[e['id']+'/'+w]>tau for w in 'AB') for e in first]
        models={m:fit_pair([x[m] for x in xx],labels) for m in ARMS}
        for tag,articles,h in zip(PANELS,(small,large),(hist,scores('capacity-transfer-device-history'))):
            table=[];basearms=read(OUT/(tag+'-lock.json'))['arms']['development_median']['rows']
            for e,bas in zip(articles,basearms,strict=True):
                assert bas['id']==e['id'];xx=features(e,h,scales,tau);s=meta(e);fallback=int(s[0,0]<s[1,0]);gaps={};choices={}
                for m in ARMS:
                    p,q,g=probabilities(models[m],xx[m]);gaps[m]=g;choices[m]=select(g,fallback)
                    assert np.isclose(probabilities(models[m],(xx[m][0],-xx[m][1]))[2],-g)
                    preds[tag+'/'+e['id']+'/'+m]=np.asarray([p,q],dtype=np.float32)
                table.append(dict(id=e['id'],paired_choices=choices,paired_gaps=gaps,original_choices=bas['choices']))
            rows[tag]=table
    prob=OUT/'paired-row-probabilities.npz';np.savez_compressed(prob,**preds)
    return dict(training=len(first),threshold=tau,scales=scales,models=models,panels=rows,training_and_historical_sources=sources,
                probabilities=digest(prob),protocol=digest(OUT/'paired-row-protocol.md'))


def score():
    seal=OUT/'paired-row-lock.json';lock=read(seal);p=OUT/'paired-row-probabilities.npz';assert digest(p)==lock['probabilities']
    panels={};gate=True
    with np.load(p) as probabilities:
        for tag,rows in lock['panels'].items():
            path=OUT/(tag+'-device-reveal-scores.npz');assert digest(path)==read(OUT/(tag+'-device-reveal-accounting.json'))['scores_sha256']
            evidence=[]
            with np.load(path) as z:
                for r in rows:
                    a,b=(z[r['id']+'/'+w]>lock['threshold'] for w in 'AB');dec=a!=b;f=[int(a.sum()),int(b.sum())]
                    selectors={m:r['original_choices'][m] for m in ('signed_metadata','row_metadata','mse')};metrics={}
                    for m in ARMS:
                        p,q=probabilities[tag+'/'+r['id']+'/'+m].astype(float);arm='paired_'+m;selectors[arm]=r['paired_choices'][m]
                        metrics[arm]=dict(disagreement_brier=float(np.mean((dec-p)**2)),actual_disagreement=float(dec.mean()),
                            predicted_disagreement=float(p.mean()),conditional_brier=float(np.mean((a[dec]-q[dec])**2)) if dec.any() else None,
                            signed_mae=abs(r['paired_gaps'][m]-(f[0]-f[1])))
                    evidence.append(dict(id=r['id'],failed=f,choices=selectors,diagnostics=metrics))
            stats={};effects={}
            for arm in selectors:
                gains=[];regret=[];switches=0
                for e in evidence:
                    f=e['failed'];choice=e['choices'];chosen=choice[arm];novel=choice['paired_mse']
                    regret.append(f[chosen]-min(f));gains.append(f[chosen]-f[novel]);switches+=int(chosen!=novel)
                stats[arm]=dict(mean_regret=mean(regret))
                if arm.startswith('paired_'):
                    stats[arm].update({k:mean(e['diagnostics'][arm][k] for e in evidence if e['diagnostics'][arm][k] is not None)
                                       for k in evidence[0]['diagnostics'][arm]})
                effects[arm]=dict(saving=paired(gains),switches=switches,wins=sum(x>0 for x in gains),losses=sum(x<0 for x in gains))
            passes=all(effects[m]['saving']['family_bootstrap_95'][0]>0 for m in ('paired_row_metadata','signed_metadata'));gate &= passes
            panels[tag]=dict(families=len(rows),raw=digest(path),passes_gate=passes,arms=stats,effects=effects,rows=evidence)
    return dict(lock=digest(seal),panels=panels,passes_both=gate)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('freeze','report'));args=parser.parse_args()
    if args.stage=='freeze':
        d=freeze();atomic_json(OUT/'paired-row-lock.json',d);print('training',d['training'],{k:len(v) for k,v in d['panels'].items()})
    else:
        d=score();atomic_json(OUT/'paired-row-results.json',d)
        for t,p in d['panels'].items():print(t,p['effects'])
