"""Fit and prospectively evaluate two matched selective feature acquisition policies."""
import argparse
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_long_agent_policy import roster,verified,SEAL as ORIGINAL
from analysis.kv_long_agent_external import data as external,observations as external_obs,LOCK as EXTERNAL,keep
from analysis.kv_online_context_policy import fraction_features
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_transfer_eval import meta,pred,select,fit_model
from analysis.kv_wrapped_quality_policy import signed_input
from analysis.kv_history_report import paired

PROTO=OUT/'selective-routing-protocol.md'
MODEL=OUT/'selective-routing-fit.json'
GRID=(0,1,2,4,8,16,32,64,128,256,512,None)
TAU=read(ORIGINAL)['models']['development_median']['tau']


def feature(e,obs):
    rates=np.array([np.mean(obs[e['id']+'/'+w][:,0]>TAU) for w in 'AB'])
    x,fb=signed_input(e);info=meta(e)
    h=np.r_[x,rates[0]-rates[1],rates[0]*info[0,3]-rates[1]*info[1,3]]
    return dict(geometry=x,history=h,context=fraction_features(e,rates)['context'],rates=rates.tolist(),n=e['length'],fb=fb)


def mean_cost_bound(gain):
    a=np.asarray(gain,dtype=float)
    boot=np.random.default_rng(629031).choice(a,(10000,len(a)),replace=True).mean(axis=1)
    return float(np.quantile(boot,.95))


def fit():
    dev,_=roster();past=verified('history')
    with np.load(past) as f:
        obs={k:f[k] for k in f.files}
    x=[feature(e,obs) for e in dev]
    ys=np.array([[int(np.sum(obs[e['id']+'/dev-truth/'+w][:,0]>TAU)) for w in 'AB'] for e in dev])
    n=np.array([e['length'] for e in dev]);gaps=ys[:,0]/n-ys[:,1]/n
    by=sorted(range(len(dev)),key=lambda i:fingerprint('selective-fivefold-v1',dev[i]['repo']))
    fold=np.empty(len(dev),dtype=int);fold[by]=np.arange(len(dev))%5
    predictions={a:np.empty(len(dev)) for a in ('context','geometry','history')};models={}
    for a,out in predictions.items():
        xx=np.array([row[a] for row in x])
        for j in range(5):
            train=fold!=j;hold=~train
            m=fit_model(xx[train],gaps[train],False)
            out[hold]=pred(m,xx[hold])*n[hold]
        models[a]=fit_model(xx,gaps,False)
    context=read(ORIGINAL)['models']['development_median']['fit']['context']
    assert models['context']==context
    ix=np.arange(len(x));full=np.array([select(v,x[i]['fb']) for i,v in enumerate(predictions['context'])])
    grid={};chosen={}
    for a in ('geometry','history'):
        v=predictions[a];arm=np.array([select(z,x[i]['fb']) for i,z in enumerate(v)]);records=[]
        for t in GRID:
            skip=(abs(v)>=t) if t is not None else np.zeros(len(x),dtype=bool)
            worker=np.where(skip,arm,full);cost=ys[ix,worker]-ys[ix,full]
            records.append(dict(threshold=t,exits=int(skip.sum()),extra_rows=float(cost.mean()),upper=mean_cost_bound(cost)))
        valid=[r for r in records if r['upper']<=1]
        chosen[a]=max(valid,key=lambda r:r['exits'])['threshold'];grid[a]=records
    obj=dict(protocol=digest(PROTO),original=digest(ORIGINAL),past=digest(past),fold=fingerprint(fold.tolist()),models=models,
             strict_cutoff=TAU,tuned_thresholds=chosen,calibration=grid,development=len(dev))
    keep(MODEL,obj);print('five-fold training thresholds',chosen)


def inputs(panel):
    if panel=='primary':
        _,es=roster();p=verified('history')
        with np.load(p) as f:obs={k:f[k] for k in f.files if '/dev-truth/' not in k}
    else:
        es=external();p,obs=external_obs('history')
    return es,p,obs


def lock(panel):
    model=read(MODEL);es,p,observed=inputs(panel);rows=[]
    if panel=='external':assert not (OUT/'long-agent-external-device-reveal-scores.npz').exists() or (OUT/'selective-external-choices.json').exists()
    for e in es:
        x=feature(e,observed);g={a:float(pred(m,x[a])) for a,m in model['models'].items()}
        pick={a:select(v,x['fb']) for a,v in g.items()};used={}
        for a,t in model['tuned_thresholds'].items():
            used[a]=t is not None and abs(g[a])*x['n']>=t
            if not used[a]:pick[a]=pick['context']
        rows.append(dict(id=e['id'],choices=pick,cheap_exit=used,rates=x['rates'],gaps=g))
    locked=read(ORIGINAL if panel=='primary' else EXTERNAL)['arms']['development_median']
    assert [r['choices']['context'] for r in rows]==[r['choices']['context'] for r in locked]
    keep(OUT/f'selective-{panel}-choices.json',dict(fit=digest(MODEL),past=digest(p),rows=rows))
    return rows


def price(panel):
    p=OUT/f'selective-{panel}-choices.json';l=read(p);assert l['fit']==digest(MODEL)
    if panel=='primary':
        truth=verified('reveal')
        with np.load(truth) as f:obs={k:f[k] for k in f.files}
    else:truth,obs=external_obs('reveal')
    cols={a:[] for a in ('geometry','history','history_over_geometry')}
    exits={a:0 for a in ('geometry','history')};changed=exits.copy()
    for r in l['rows']:
        y=[int(np.sum(obs[r['id']+'/'+w]>TAU)) for w in 'AB']
        c=r['choices']
        for a in exits:
            exits[a]+=int(r['cheap_exit'][a]);changed[a]+=int(c[a]!=c['context']);cols[a].append(y[c[a]]-y[c['context']])
        cols['history_over_geometry'].append(y[c['geometry']]-y[c['history']])
    res={k:dict(estimate=paired(v),one_sided_upper=mean_cost_bound(v),wins_above_zero=sum(x>0 for x in v),
                losses_below_zero=sum(x<0 for x in v)) for k,v in cols.items()}
    d=dict(lock=digest(p),targets=digest(truth),requests=len(l['rows']),cheap_exits=exits,changed_from_context=changed,effects=res)
    keep(OUT/f'selective-{panel}-quality.json',d);print(panel,len(l['rows']),exits,changed,{k:v['estimate'] for k,v in res.items()})


def native_input(panel):
    f=PRIVATE/f'selective-{panel}-native-input.txt';es,_,_=inputs(panel);model=read(MODEL);rows=read(OUT/f'selective-{panel}-choices.json')['rows']
    with f.open('w') as out:
        def line(*v):print(*v,file=out)
        line(len(es))
        for a in ('context','geometry','history'):
            m=model['models'][a];t=model['tuned_thresholds'].get(a);line(len(m['coef']),*m['coef'],m['intercept'],1.e100 if t is None else t)
        for e,r in zip(es,rows,strict=True):
            assert e['id']==r['id']
            line(r['id'],e['length'],*r['rates'],*[r['choices'][a] for a in ('context','geometry','history')])
            for w in ('A','A2','B','B2','Z'):
                v=e['views'][w];line(len(v['tokens']),v['start'],*v['tokens'])
    return f


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['fit','lock','report','native']);ap.add_argument('panel',nargs='?',choices=['primary','external']);a=ap.parse_args()
    if a.mode=='fit':fit()
    elif a.mode=='lock':lock(a.panel)
    elif a.mode=='report':price(a.panel)
    else:print(native_input(a.panel))
