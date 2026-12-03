"""Fit absolute donor-level forecasts and evaluate summed accepted rows across unequal cached spans."""
import argparse
from collections import defaultdict
from functools import lru_cache
from statistics import mean
import numpy as np
from analysis.kv_asym_inputs import COHORT,PROTO,ROOT
from analysis.kv_cache_residency import digest,read
from analysis.kv_online_context_policy import context
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,atomic_json,fingerprint,private_rows
from analysis.kv_rag_attention_transport import independent
from analysis.kv_rag_transfer_eval import cases,fit_model,pred,select,suffix
from analysis.kv_trace_census_policy import estimates

FIT=OUT/'asymmetric-cache-fit.json'
SEAL=OUT/'asymmetric-cache-choice-lock.json'


def load():
    c=read(COHORT);p=ROOT/'views.json.gz';assert c['private']==digest(p)
    return c,private_rows(p)


def rows(c):
    for rate,g in c['groups'].items():
        for label,s in g['samples'].items():
            for event in s['rows']:yield rate,label,event


def pair(a,b):return fingerprint('asymmetric-pair-v1',a,b)


def tasks(kind):
    c,views=load();items={}
    def fill(origin,other,n):
        k=pair(origin,other);v={'A':views[origin],'B':views[origin]}
        if kind=='history':v.update(A2=views[other],B2=None)
        else:v['Z']=views[other]
        items[k]=dict(id=k,length=n,views=v)
    for rate,label,e in rows(c):
        for s in e['slots']:
            target=s['prior'] if kind=='history' else s['target']
            if target:fill(s['origin'],target,s['n'])
    if kind=='reveal':
        for s in c['controls']:fill(s['origin'],s['target'],s['n'])
    return [items[k] for k in sorted(items)]


def vector(z,origin,prior,n,frac):
    early=lambda v:tuple(v['tokens'][:v['start']]);t=early(z);o=early(origin)
    def meta(v,seq):
        a,b=set(t[-128:]),set(seq[-128:]);return [suffix(t,seq)/512,len(a&b)/max(1,len(a|b)),abs(len(t)-len(seq))/6144,abs(len(z['tokens'])-len(v['tokens']))/6144]
    raw=[n/1024,z['start']/6144,len(z['tokens'])/6144,*meta(origin,o)]
    lexical=raw+context(t,o)
    if prior is None:return dict(geometry=raw,context=lexical)
    p=early(prior);more=meta(prior,p);h=context(t,p);raw=raw+more;lexical=lexical+more+h
    return dict(geometry=raw,context=lexical,context_history=lexical+[frac,frac*h[0]])


def train():
    c,_=load();train=cases()+independent();truth={}
    for stem in ('rag','transport'):
        with np.load(OUT/(stem+'-device-reveal-scores.npz')) as f:truth.update({k:f[k] for k in f.files})
    with np.load(OUT/'row-history-device-history-scores.npz') as f:past={k:f[k][:,0] for k in f.files}
    features={};thresholds={k:v['threshold'] for k,v in read(OUT/'rag-fit-lock.json')['arms'].items()}
    for t,tau in thresholds.items():
        data={}
        for e in train:
            v=e['views'];d=[]
            for w in 'AB':
                k=e['id']+'/'+w;n=e['length'];rate=np.mean(past[k]>tau)
                d.append((vector(v['Z'],v[w],None,n,None),vector(v['Z'],v[w],v[w+'2'],n,rate),np.mean(truth[k]>tau)))
            data[e['id']]=d
        features[t]=data
    assignment={};groups={}
    for rate,label,e in rows(c):
        cells={s['k'] for s in e['slots']};titles={c['views'][s['target']]['title'] for s in e['slots']}
        ids=[v['id'] for v in train if v['passage'] not in cells and v['article_sha256'] not in titles and v['session_sha256']!=e['session']]
        assert len(ids)>=48;key=fingerprint('asymmetric-training',ids)
        assignment[rate+'/'+str(e['ordinal'])]=key
        if key in groups:continue
        programs={}
        for t,data in features.items():
            records=[r for i in ids for r in data[i]]
            model={}
            for ix,mode in enumerate(('cold','warm')):
                model[mode]={a:fit_model([r[ix][a] for r in records],[r[2] for r in records],True) for a in records[0][ix]}
            programs[t]=model
        groups[key]=dict(training=ids,programs=programs)
    return dict(cohort=digest(COHORT),thresholds=thresholds,assignment=assignment,groups=groups)


def measured(kind):
    rc=read(OUT/f'asym-device-{kind}-accounting.json');p=OUT/f'asym-device-{kind}-scores.npz';folder=stage_dir(kind,'asym')
    assert digest(p)==rc['scores_sha256'] and rc['inputs']==digest(folder/'checksums')
    data=private_rows(folder/'probe.json.gz')
    # Match the private manifest by a per-record canonical digest, without double-holding full JSON inputs.
    assert [fingerprint(e) for e in data['cases']]==[fingerprint(e) for e in tasks(kind)]
    if kind=='reveal':assert data['decision_sha256']==digest(SEAL)
    del data
    values={}
    with np.load(p) as f:
        for k in f.files:
            if not k.endswith('/A'):continue
            v=f[k];assert v.ndim==1 and np.isfinite(v).all()
            if kind=='reveal':assert np.array_equal(v,f[k[:-1]+'B'])
            values[k[:-2]]=v
    return p,values


def lock():
    c,views=load();fit=read(FIT);path,past=measured('history');assert fit['cohort']==digest(COHORT)
    out={}
    for rate,label,e in rows(c):
        uid=rate+'/'+str(e['ordinal']);model=fit['groups'][fit['assignment'][uid]]['programs'];choices={}
        for t,tau in fit['thresholds'].items():
            totals={a:np.asarray(e['fixed'],float).copy() for a in ('geometry','context','context_history','carry')}
            slot_values=[]
            for s in e['slots']:
                n=s['n'];w=s['w'];origin=views[s['origin']];z=views[s['target']]
                prior=views[s['prior']] if s['prior'] else None;fraction=None
                if prior is not None:
                    obs=past[pair(s['origin'],s['prior'])];assert obs.shape==(n,)
                    fraction=float(np.mean(obs>tau))
                v=vector(z,origin,prior,n,fraction);fit_=model[t]['warm' if prior is not None else 'cold'];est={}
                for arm in totals:
                    m=arm if arm in v else 'context'
                    fhat=fraction if arm=='carry' and fraction is not None else float(np.clip(pred(fit_[m],v[m]),0,1))
                    est[arm]=n*fhat;totals[arm][w]+=n-est[arm]
                slot_values.append(est)
            totals['raw']=np.array(e['raw'],float)-e['cancelled']
            picks={a:select(v[1]-v[0],e['ref']) for a,v in totals.items()}
            choices[t]=dict(choices=picks,accepted={k:x.tolist() for k,x in totals.items()},slot_failed_forecasts=slot_values)
        out[uid]=choices
    result=dict(protocol=digest(PROTO),cohort=digest(COHORT),fit=digest(FIT),history=digest(path),rows=out)
    if SEAL.exists():assert read(SEAL)==result
    else:atomic_json(SEAL,result)


def report():
    c=read(COHORT);seal=read(SEAL);fit=read(FIT);p,current=measured('reveal')
    assert seal['cohort']==digest(COHORT) and seal['fit']==digest(FIT)
    controls={}
    for tau_name,tau in fit['thresholds'].items():
        errors=[int(np.count_nonzero(current[pair(s['origin'],s['target'])]>tau)) for s in c['controls']]
        controls[tau_name]=dict(examples=len(errors),rows_failed=sum(errors))
        assert not any(errors)
    grouped=defaultdict(list)
    for rate,label,e in rows(c):
        uid=rate+'/'+str(e['ordinal'])
        for t,tau in fit['thresholds'].items():
            selected=seal['rows'][uid][t];actual=e['fixed'].copy();y=[]
            for s in e['slots']:
                arr=current[pair(s['origin'],s['target'])];assert arr.shape==(s['n'],)
                failures=int(np.count_nonzero(arr>tau));y.append(failures);actual[s['w']]+=s['n']-failures
            grouped[rate,label,t].append(dict(ordinal=e['ordinal'],session=e['session'],actual=actual,
                decisions=selected['choices'],forecast=selected['accepted'],slot_truth=y,slot_predictions=selected['slot_failed_forecasts']))
    groups={};records={}
    for (rate,label,t),arr in grouped.items():
        g=c['groups'][rate];n=g['samples'][label]['n'];sessions=sorted({a['session'] for a in arr});ix=[sessions.index(a['session']) for a in arr];tab={}
        for arm in arr[0]['decisions']:
            gains=[];regret=[];mae=[];gap=[];level=[];switches=0
            for a in arr:
                y=a['actual'];picks=a['decisions'];v=picks[arm];h=picks['context_history']
                gains.append(y[h]-y[v]);regret.append(max(y)-y[v]);switches+=v!=h
                err=np.array(a['forecast'][arm])-y
                mae.append(float(abs(err).mean()));gap.append(float(abs(err[0]-err[1])));level.append(float(abs(err.mean())))
                assert abs(mae[-1]-max(level[-1],gap[-1]/2))<1e-8
            tab[arm]=dict(history_over=estimates(gains,ix,n,g['funnel']['arrivals']),oracle=estimates(regret,ix,n,g['funnel']['arrivals']),
                          donor_accepted_mae=mean(mae),signed_accepted_gap_mae=mean(gap),mean_level_error=mean(level),choice_changes=switches)
        key='/'.join((rate,label,t));groups[key]=dict(sample=len(arr),population=n,sessions=len(sessions),comparators=tab);records[key]=arr
    trial=groups.get('70/close/development_median')
    passes=False if not trial else trial['sessions']>=8 and trial['comparators']['context']['history_over']['per_opportunity']>=4 and trial['comparators']['context']['history_over']['session_cluster_interval'][0]>0
    return dict(seal=digest(SEAL),current=digest(p),controls=controls,groups=groups,rows=records,physical_timing_eligible=passes)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','history','lock','reveal','report']);mode=p.parse_args().mode
    if mode=='fit':atomic_json(FIT,train())
    elif mode=='lock':lock()
    elif mode=='report':
        d=report();atomic_json(OUT/'asymmetric-cache-results.json',d);print('gate',d['physical_timing_eligible'])
        for k,g in d['groups'].items():
            if k.endswith('development_median'):print(k,g['sample'],g['comparators']['context']['history_over'])
    else:prepare_inputs(mode,tasks(mode),'asym',digest(SEAL) if mode=='reveal' else None)
