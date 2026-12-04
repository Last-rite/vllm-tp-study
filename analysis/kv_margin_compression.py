"""Fixed-size summaries of the historical margin and exact float32 payload/routing comparisons."""
from collections import defaultdict
from statistics import mean
import time
import platform

import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import read,digest
from analysis.kv_capacity_transfer import cases as larger
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_rag_row_history import cohorts,logit_fit
from analysis.kv_rag_row_robustness import expand
from analysis.kv_rag_transfer_eval import select
from harness.kv_long_dispatch import overlap,prefix

SCHEMES=('exact','one_mean','global_quantiles','sixteen_means','four_by_four')


def synopsis(values,name):
    n=len(values);positions=np.arange(n,dtype=float)
    if name=='exact':return positions,values.astype(np.float32),np.ones(n)
    if name in ('one_mean','global_quantiles'):
        q=1 if name=='one_mean' else 16
        representatives=np.array([values.mean()]) if q==1 else np.quantile(values,(np.arange(q)+.5)/q)
        # Global distributions have no stored position identities.
        sample=(np.arange(16)+.5)*n/16-.5
        return np.repeat(sample,q),np.tile(representatives.astype(np.float32),16),np.full(16*q,n/(16*q))
    groups,q=(16,1) if name=='sixteen_means' else (4,4)
    loc=[];val=[];weight=[]
    for idx in np.array_split(np.arange(n),groups):
        means=np.array([values[idx].mean()]) if q==1 else np.quantile(values[idx],(np.arange(q)+.5)/q)
        val.extend(means);loc.extend([idx.mean()]*q);weight.extend([len(idx)/q]*q)
    assert abs(sum(weight)-n)<1.e-7
    return np.array(loc),np.array(val,dtype=np.float32),np.array(weight)


def score(model,target,workers,scheme):
    z=prefix(target);anchors=set(target['tokens'][-32:]);n=target['length'];coef=model['coef'];est=[];sx=[]
    center=z[3]-15.5
    for w in workers:
        prior=w['prior'];origin=w['origin'];a,b=overlap(z,origin);c,d=overlap(z,prior);sx.append(a)
        length=prior[3]-15.5
        x=[a,c,b,d,abs(z[2]-origin[2])/6144,abs(z[3]-origin[3])/6144,np.log(length/center),
            np.log((1+length-prior[2]-(n+1)/2)/(1+center-z[2]-(n+1)/2))]
        dis=1-len(anchors&w['anchors'])/max(1,len(anchors|w['anchors']))
        pos,margin,weight=w['summaries'][scheme];off=(pos+.5)/n
        g=(model['intercept']+np.dot(x,coef[:8])+dis*coef[12]+off*(coef[8]+coef[10]*a+coef[11]*c)+
               coef[9]*off*np.log((center-z[2]-pos)/1024)+(coef[13]+coef[14]*dis)*margin)
        est.append(float(weight@expit(g)))
    gap=est[0]-est[1];return select(gap,int(sx[0]<sx[1])),gap


def run():
    dev,small=cohorts();new=larger();fit=read(OUT/'row-history-lock.json');out={}
    sets=[('original',small,'row-history'),('large',new,'capacity-transfer')]
    with np.load(OUT/'row-history-device-history-scores.npz') as h,np.load(OUT/'rag-device-reveal-scores.npz') as tr1,np.load(OUT/'transport-device-reveal-scores.npz') as tr2:
        truths={k:a[k] for a in (tr1,tr2) for k in a.files}
        for name,method in fit['arms'].items():
            tau=method['threshold'];xx=[];ys=[];wt=[]
            for e in dev:
                for w in 'AB':
                    k=e['id']+'/'+w;xx.append(expand(e,w,h[k],fit['scales'],tau)['margin_only'])
                    ys.append(truths[k]>tau);wt.append(np.full(e['length'],1/e['length']))
            model=logit_fit(np.concatenate(xx),np.concatenate(ys),np.concatenate(wt));model['coef']=np.array(model['coef'])
            data={}
            for g,rows,src in sets:
                report=[];available=[]
                with np.load(OUT/(src+'-device-history-scores.npz')) as past,np.load(OUT/(src+'-device-reveal-scores.npz')) as target:
                    for e in rows:
                        v=e['views'];n=e['length'];z=dict(v['Z'],length=n);sides=[];direct=[];failed=[]
                        for w in 'AB':
                            k=e['id']+'/'+w;hist=past[k];margin=np.clip(1-hist[:,0]/tau,-10,10).astype(np.float32)
                            sides.append(dict(origin=prefix(v[w]),prior=prefix(v[w+'2']),anchors=set(v[w+'2']['tokens'][-32:]),
                                     summaries={k:synopsis(margin,k) for k in SCHEMES}))
                            x=expand(e,w,hist,fit['scales'],tau)['margin_only']
                            direct.append(float(expit(x@model['coef']+model['intercept']).sum()))
                            failed.append(int((target[k]>tau).sum()))
                        t={arm:score(model,z,sides,arm) for arm in SCHEMES};assert abs(t['exact'][1]-(direct[0]-direct[1]))<.001
                        report.append(dict(id=e['id'],eligible=n,failed=failed,picks={k:r[0] for k,r in t.items()},gap={k:r[1] for k,r in t.items()}))
                        available.append((z,sides))
                stats={}
                for arm in SCHEMES:
                    gain=[r['failed'][r['picks']['exact']]-r['failed'][r['picks'][arm]] for r in report]
                    stats[arm]=dict(disagree=sum(r['picks'][arm]!=r['picks']['exact'] for r in report),
                        signed_prediction_gap_mae=mean(abs(r['gap'][arm]-r['gap']['exact']) for r in report),
                        rows_saved_over_exact=paired(gain),oracle_excess=mean(r['failed'][r['picks'][arm]]-min(r['failed']) for r in report))
                timings=defaultdict(list)
                if name=='development_median':
                    rng=np.random.default_rng(512301)
                    for rep in range(21):
                        for j in rng.permutation(len(rows)):
                            z,sides=available[j]
                            for arm in rng.permutation(SCHEMES):
                                start=time.perf_counter_ns();score(model,z,sides,arm);elapsed=(time.perf_counter_ns()-start)/1000
                                if rep:timings[str(arm)].append(elapsed)
                local={a:dict(p50_us=float(np.median(t)),p95_us=float(np.quantile(t,.95)),calls=len(t)) for a,t in timings.items()}
                data[g]=dict(families=len(rows),mean_full_payload_bytes=mean(4*r['eligible'] for r in report),stats=stats,
                             dispatch=local,rows=report)
            out[name]=data
    return dict(protocol=digest(OUT/'compression-protocol.md'),fit=digest(OUT/'row-history-lock.json'),machine=platform.machine(),thresholds=out)


if __name__=='__main__':atomic_json(OUT/'compression-results.json',run())
