"""Fit article-isolated policies and estimate one-step costs with the full released trace denominator."""
import argparse
from collections import defaultdict
from statistics import mean
import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import digest,read
from analysis.kv_online_context_policy import features
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,atomic_json,fingerprint,private_rows
from analysis.kv_rag_attention_transport import independent
from analysis.kv_rag_row_history import logit_fit,row_features
from analysis.kv_rag_transfer_eval import cases,fit_model,pred,select
from analysis.kv_trace_census import PROTO,COHORT,ROOT
from analysis.kv_wrapped_quality_policy import signed_input

FIT=OUT/'trace-census-fit.json'
SEAL=OUT/'trace-census-lock.json'
ROW=('row_metadata','mse','l1')


def examples():
    path=ROOT/'inputs.json.gz';assert read(COHORT)['private']==digest(path)
    return private_rows(path)


def inputs(kind):
    roles=('A','B','A2','B2') if kind=='history' else ('A','B','Z')
    return [dict(e,views={w:e['views'][w] for w in roles}) for e in examples()]


def program(train,h,y,thresholds):
    ids=[r['id']+'/'+w for r in train for w in 'AB']
    values=np.concatenate([h[key] for key in ids]);scales=[float(np.median(s[s>0])) for s in values[:,1:].T]
    out={}
    for name,tau in thresholds.items():
        xx=defaultdict(list);yy=[];weights=[];gaps=[];signed=[];ctx=[];history=[]
        for e in train:
            uid=e['id'];signed.append(signed_input(e)[0]);d=features(e,h,tau)
            ctx.append(d['context']);history.append(d['context_history']);rates=[]
            for w in 'AB':
                k=uid+'/'+w;v=h[k]
                feat=row_features(e,w,v,scales,tau)
                for m in ROW:xx[m].append(feat[m])
                obs=y[k]>tau;yy.append(obs);weights.append(np.full(e['length'],1./e['length']));rates.append(obs.mean())
            gaps.append(rates[0]-rates[1])
        model={m:logit_fit(np.concatenate(xx[m]),np.concatenate(yy),np.concatenate(weights)) for m in ROW}
        model.update(signed_metadata=fit_model(signed,gaps,False),context=fit_model(ctx,gaps,False),context_history=fit_model(history,gaps,False))
        out[name]=dict(tau=tau,models=model)
    return dict(ids=[e['id'] for e in train],scales=scales,arms=out)


def train():
    c=read(COHORT);old=cases()+independent();xs=examples();lookup={r['id']:r for r in old}
    provenance={};targets={};fits={};groups={};tau={k:v['threshold'] for k,v in read(OUT/'rag-fit-lock.json')['arms'].items()}
    p=OUT/'row-history-device-history-scores.npz';provenance[p.name]=digest(p)
    with np.load(p) as f:h={k:f[k] for k in f.files if k.rsplit('/',1)[0] in lookup}
    for tag in ('rag','transport'):
        p=OUT/(tag+'-device-reveal-scores.npz');provenance[p.name]=digest(p)
        with np.load(p) as f:targets.update({k:f[k] for k in f.files if k.rsplit('/',1)[0] in lookup})
    lookup_group={}
    for e in xs:
        d=c['metadata'][e['id']]
        ids=[r['id'] for r in old if r['passage']!=d['component'] and r['session_sha256'] not in d['sessions'] and r['article_sha256']!=d['article']]
        assert len(ids)>=48
        group=fingerprint('trace-census-fit-v1',ids);groups[e['id']]=group;lookup_group[group]=ids
    for group,ids in lookup_group.items():fits[group]=program([lookup[k] for k in ids],h,targets,tau)
    return dict(protocol=digest(PROTO),cohort=digest(COHORT),provenance=provenance,assignment=groups,fits=fits)


def checked(kind):
    p=OUT/f'census-device-{kind}-scores.npz';rc=read(OUT/f'census-device-{kind}-accounting.json')
    local=stage_dir(kind,'census')
    assert digest(p)==rc['scores_sha256'] and digest(local/'checksums')==rc['inputs']
    payload=private_rows(local/'probe.json.gz');assert payload['cases']==inputs(kind)
    if kind=='reveal':assert payload['decision_sha256']==digest(SEAL)
    return p


def lock():
    fits=read(FIT);p=checked('history');assert fits['cohort']==digest(COHORT);rows={}
    with np.load(p) as f:
        h={k:f[k] for k in f.files}
    for e in examples():
        uid=e['id'];fit=fits['fits'][fits['assignment'][uid]];rows[uid]={}
        x,fallback=signed_input(e)
        for t,r in fit['arms'].items():
            m=r['models'];tau=r['tau'];feat=features(e,h,tau)
            gaps={a:float(pred(m[a],feat[a]))*e['length'] for a in ('context','context_history')}
            gaps['signed_metadata']=float(pred(m['signed_metadata'],x))*e['length']
            gaps['carry']=feat['carry']*e['length']
            for w in 'AB':
                hs=h[uid+'/'+w];assert hs.shape==(e['length'],3) and np.isfinite(hs).all()
                z=row_features(e,w,hs,fit['scales'],tau)
                for arm in ROW:gaps[arm]=gaps.get(arm,0.)+(1 if w=='A' else -1)*float(expit(pred(m[arm],z[arm])).sum())
            rows[uid][t]=dict(choices={a:select(g,fallback) for a,g in gaps.items()},gaps=gaps)
    d=dict(protocol=digest(PROTO),fit=digest(FIT),history=digest(p),arms=rows)
    if SEAL.exists():assert read(SEAL)==d
    else:atomic_json(SEAL,d)


def estimates(arr,session_index,n_pop,n_stream):
    x=np.array(arr,dtype=float);n=len(x)
    k=len(set(session_index));assert k>0
    groups=np.bincount(session_index,weights=x);sizes=np.bincount(session_index)
    rng=np.random.default_rng(369125);sample=rng.integers(0,k,size=(10000,k))
    b=groups[sample].sum(1)/sizes[sample].sum(1);ci=np.quantile(b,[.025,.975]).tolist()
    se=float(x.std(ddof=1)*np.sqrt((1-n/n_pop)/n)) if n>1 else 0. if n==n_pop else None
    return dict(per_opportunity=float(x.mean()),session_cluster_interval=ci,per_arrival=float(x.mean()*n_pop/n_stream),
                finite_population_sampling_se=se,per_arrival_sampling_se=None if se is None else se*n_pop/n_stream,
                positive=sum(int(v>0) for v in x),negative=sum(int(v<0) for v in x))


def report():
    c=read(COHORT);s=read(SEAL);fits=read(FIT);p=checked('reveal')
    assert s['fit']==digest(FIT) and s['history']==digest(checked('history'))
    labels={}
    with np.load(p) as f:
        for e in examples():
            uid=e['id'];fit=fits['fits'][fits['assignment'][uid]];arms={}
            for t,m in fit['arms'].items():
                failures=[]
                for w in 'AB':
                    v=f[uid+'/'+w];assert v.shape==(e['length'],) and np.isfinite(v).all();failures.append(int(np.count_nonzero(v>m['tau'])))
                arms[t]=failures
            labels[uid]=arms
    strata={}
    for rate,g in c['groups'].items():
        rows=g['rows'];session={v:i for i,v in enumerate(sorted({r['session'] for r in rows}))};ix=[session[r['session']] for r in rows]
        modes={}
        for t in next(iter(labels.values())):
            sums=defaultdict(list);oracle=defaultdict(list);switches=defaultdict(int);physical_ref=[]
            for r in rows:
                uid=r['uid'];y=labels[uid][t];choices=s['arms'][uid][t]['choices'];primary=choices['context_history']
                for a,v in choices.items():
                    sums[a].append(y[v]-y[primary]);oracle[a].append(y[v]-min(y));switches[a]+=v!=primary
                physical_ref.append(y[r['ref']]-y[primary])
            compare={k:dict(history_over=estimates(v,ix,g['n'],g['total']),oracle=estimates(oracle[k],ix,g['n'],g['total']),
                            changed_choices=switches[k]) for k,v in sums.items()}
            modes[t]=dict(comparators=compare,history_over_reference_tiebreak=estimates(physical_ref,ix,g['n'],g['total']))
        strata[rate]=dict(population=g['n'],sample=len(rows),sessions=len(session),component_ids=len({r['component'] for r in rows}),
                          all_arrivals=g['total'],fraction_eligible=g['n']/g['total'],modes=modes)
    b=strata['70']['modes']['development_median']['comparators']
    qualifies=all(b[a]['history_over']['per_opportunity']>=4 and b[a]['history_over']['per_arrival']>=.1 and b[a]['history_over']['session_cluster_interval'][0]>0
                  for a in ('signed_metadata','context')) and b['context']['history_over']['positive']+b['context']['history_over']['negative']>=8
    return dict(cohort=digest(COHORT),decisions=digest(SEAL),targets=digest(p),strata=strata,failures=labels,physical_timing_eligible=qualifies)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['fit','lock','history','reveal','report']);a=ap.parse_args().action
    if a=='fit':
        d=train();atomic_json(FIT,d);print('independent fits',len(d['fits']))
    elif a=='lock':lock()
    elif a=='report':
        d=report();atomic_json(OUT/'trace-census-results.json',d)
        for rate,g in d['strata'].items():print(rate,g['population'],g['modes']['development_median']['comparators']['context'])
    else:prepare_inputs(a,inputs(a),'census',digest(SEAL) if a=='reveal' else None)
