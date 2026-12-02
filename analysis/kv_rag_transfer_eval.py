"""Causally score the long reconstructed-RAG transfer panel using actual H100 verifier vectors."""
import argparse
from statistics import mean
import numpy as np

from analysis.kv_cache_residency import OUT as CACHE,digest,read
from analysis.kv_history_report import paired
from analysis.kv_overnight_device import prepare_inputs
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows


def cases():
    seal=read(OUT/'rag-transfer-cohort.json');path=PRIVATE/'rag-surrogate.json.gz'
    assert digest(path)==seal['private']
    data=private_rows(path)
    assert len(data)>=16 and len({r['article_sha256'] for r in data})==len(data)
    return data


def fixed_tau():
    return read(CACHE.parent/'exact_policy_confirmation/lock.json')['tau']


def prepare(stage):
    rows=cases();keys=('A','B','A2','B2') if stage=='history' else ('A','B','Z')
    data=[dict(id=r['id'],length=r['length'],views={k:r['views'][k] for k in keys}) for r in rows]
    prepare_inputs(stage,data,'rag',None if stage=='history' else digest(OUT/'rag-prior-lock.json'))


def suffix(a,b):
    for idx,(u,v) in enumerate(zip(reversed(a[-512:]),reversed(b[-512:]))):
        if u!=v:return idx
    return min(len(a),len(b),512)


def meta(e):
    z=e['views']['Z'];s=z['tokens'][:z['start']];out=[]
    for w in 'AB':
        src=e['views'][w];p=src['tokens'][:src['start']]
        past=e['views'][w+'2'];h=past['tokens'][:past['start']]
        def jac(a,b):
            aa,bb=set(a[-128:]),set(b[-128:])
            return len(aa&bb)/max(1,len(aa|bb))
        out.append([suffix(s,p)/512,suffix(s,h)/512,jac(s,p),jac(s,h),abs(len(s)-len(p))/6144,
                    abs(len(src['tokens'])-len(z['tokens']))/6144])
    return np.asarray(out)


def select(delta,fallback):
    return int(delta>0) if abs(delta)>1e-12 else fallback


def get(data,e,tau):
    v=[data[e['id']+'/'+w] for w in 'AB']
    assert all(a.shape==(e['length'],) and np.isfinite(a).all() for a in v)
    return np.asarray([np.count_nonzero(a>tau)/e['length'] for a in v])


def prior_lock():
    with np.load(OUT/'rag-device-history-scores.npz') as data:
        rows=[]
        for e in cases():
            x=meta(e);fallback=int(x[0,0]<x[1,0])
            frac=get(data,e,fixed_tau())
            rows.append(dict(id=e['id'],split=e['split'],suffix=fallback,carry=select(frac[0]-frac[1],fallback),
                             history=frac.tolist(),meta=x.tolist()))
    return dict(protocol=digest(OUT/'rag-fitting.md'),cohort=digest(OUT/'rag-transfer-cohort.json'),
                histories=digest(OUT/'rag-device-history-scores.npz'),threshold=fixed_tau(),rows=rows)


def fit_model(xs,ys,recenter):
    xt=np.asarray(xs);yt=np.asarray(ys)
    mu=xt.mean(axis=0) if recenter else np.zeros(xt.shape[1])
    intercept=float(yt.mean()) if recenter else 0.
    xc=xt-mu;scale=np.sqrt(np.mean(xc**2,axis=0));take=scale>1e-12
    u=xc[:,take]/scale[take]
    coef=np.zeros(xt.shape[1]);coef[take]=np.linalg.solve(u.T@u+4*np.eye(u.shape[1]),u.T@(yt-intercept))/scale[take]
    return dict(coef=coef.tolist(),intercept=intercept-float(mu@coef))


def pred(model,x):
    return np.asarray(x)@model['coef']+model['intercept']


def freeze():
    rows=cases();train=[r for r in rows if r['split']=='development'];test=[r for r in rows if r['split']=='holdout']
    seal=read(OUT/'rag-prior-lock.json');known={r['id']:r for r in seal['rows']}
    target=OUT/'rag-device-reveal-scores.npz';prior=OUT/'rag-device-history-scores.npz'
    with np.load(target) as dev,np.load(prior) as hist:
        sampled=[]
        for e in train:
            for w in 'AB':
                v=dev[e['id']+'/'+w];idx=np.linspace(0,len(v)-1,min(64,len(v)),dtype=int);sampled.extend(v[idx][v[idx]>0])
        thresholds={'fixed':fixed_tau()}
        if sampled:thresholds['development_median']=float(np.median(sampled))
        locked={}
        for method,tau in thresholds.items():
            xs={};rates={}
            for r in rows:
                p=get(hist,r,tau);x=np.asarray(known[r['id']]['meta'])
                xs[r['id']]={'metadata':x,'history':np.c_[x,p]};rates[r['id']]=p
            truth={r['id']:get(dev,r,tau) for r in train}  # no holdout arrays read before freeze
            models={}
            for arm in ('metadata','history'):
                xx=np.stack([xs[e['id']][arm] for e in train])
                yy=np.stack([truth[e['id']] for e in train])
                models[arm]=dict(gap=fit_model(xx[:,0,:]-xx[:,1,:],yy[:,0]-yy[:,1],False),
                    fraction=fit_model(xx.reshape(-1,xx.shape[-1]),yy.ravel(),True))
            result=[]
            for e in test:
                k=e['id'];ref=known[k]['suffix'];h=rates[k]
                choices=dict(suffix=ref,carry=select(h[0]-h[1],ref))
                forecasts={'carry':h.tolist()}
                for arm in ('metadata','history'):
                    x=xs[k][arm];m=models[arm];g=pred(m['gap'],x[0]-x[1]);choices[arm]=select(g,ref)
                    assert choices[arm]==1-select(-g,1-ref)
                    forecasts[arm]=np.clip(pred(m['fraction'],x),0,1).tolist()
                if method=='fixed':assert choices['carry']==known[k]['carry']
                result.append(dict(id=k,choices=choices,fractions=forecasts))
            locked[method]=dict(threshold=tau,models=models,holdout=result)
    return dict(protocol=digest(OUT/'rag-fitting.md'),prior_seal=digest(OUT/'rag-prior-lock.json'),
                development=len(train),holdout=len(test),arms=locked)


def report():
    es={r['id']:r for r in cases()};lock=read(OUT/'rag-fit-lock.json');results={}
    with np.load(OUT/'rag-device-reveal-scores.npz') as raw:
        for method,s in lock['arms'].items():
            rows=[]
            for r in s['holdout']:
                e=es[r['id']];assert e['split']=='holdout'
                fractions=get(raw,e,s['threshold']);failed=np.rint(e['length']*fractions).astype(int).tolist()
                rows.append(dict(r,failed=failed,eligible=e['length']))
            contrasts={}
            for left,right in (('suffix','carry'),('metadata','history'),('metadata','carry'),('suffix','metadata')):
                gains=[r['failed'][r['choices'][left]]-r['failed'][r['choices'][right]] for r in rows]
                contrasts[left+'_minus_'+right]=dict(saving_rows=paired(gains),wins=sum(x>0 for x in gains),losses=sum(x<0 for x in gains),
                        changed=sum(r['choices'][left]!=r['choices'][right] for r in rows),
                        min_leave_one_out= min((sum(gains)-v)/(len(gains)-1) for v in gains))
            stats={}
            for arm in ('suffix','carry','metadata','history'):
                item=dict(excess_rows=mean(r['failed'][r['choices'][arm]]-min(r['failed']) for r in rows))
                if arm!='suffix':item['count_mae']=mean(abs(p*r['eligible']-y) for r in rows for p,y in zip(r['fractions'][arm],r['failed']))
                stats[arm]=item
            results[method]=dict(threshold=s['threshold'],tasks=len(rows),all_zero_donors=sum(v==0 for r in rows for v in r['failed']),
                  tied_pairs=sum(r['failed'][0]==r['failed'][1] for r in rows),mean_absolute_donor_gap=mean(abs(r['failed'][0]-r['failed'][1]) for r in rows),
                  contrasts=contrasts,stats=stats,rows=rows)
    return dict(lock=digest(OUT/'rag-fit-lock.json'),scores=digest(OUT/'rag-device-reveal-scores.npz'),methods=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('history','reveal','lock','freeze','report'));a=p.parse_args()
    if a.action in ('history','reveal'):prepare(a.action)
    else:
        data={'lock':prior_lock,'freeze':freeze,'report':report}[a.action]()
        name={'lock':'rag-prior-lock','freeze':'rag-fit-lock','report':'rag-transfer-results'}[a.action]
        atomic_json(OUT/(name+'.json'),data);print(name)
