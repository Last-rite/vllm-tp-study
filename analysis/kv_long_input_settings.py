"""Characterize disagreement and recoverable costs as context similarity and predicted gaps change."""
import argparse
from collections import defaultdict
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import LOCK as EXT,keep,observations as ext_obs
from analysis.kv_long_agent_policy import SEAL,roster,verified
from analysis.kv_online_context_policy import cos
from analysis.kv_overnight_screen import OUT,fingerprint
from analysis.kv_rag_transfer_eval import fit_model,pred,suffix
from analysis.kv_selective_work import inputs,feature,TAU

PROTO=OUT/'tool-input-settings-protocol.md'
CUT=OUT/'tool-input-settings-calibration.json'


def input_(e):
    v=e['views'];z=v['Z']['tokens'][:v['Z']['start']]
    p=[v[w+'2']['tokens'][:v[w+'2']['start']] for w in 'AB']
    return mean(cos(tuple(z),tuple(t)) for t in p),max(suffix(z,t) for t in p)


def fit():
    dev,_=roster();p=verified('history')
    with np.load(p) as f:obs={k:f[k] for k in f.files}
    xx=np.array([feature(e,obs)['context'] for e in dev]);g=[];sim=[]
    for e in dev:
        y=[float((obs[e['id']+'/dev-truth/'+w][:,0]>TAU).mean()) for w in 'AB']
        g.append(y[0]-y[1]);sim.append(input_(e)[0])
    order=sorted(range(len(dev)),key=lambda i:fingerprint('selective-fivefold-v1',dev[i]['repo']))
    folds=np.empty(len(dev),dtype=int);folds[order]=np.arange(len(dev))%5;hat=np.zeros(len(dev));y=np.array(g)
    for i in range(5):
        test=folds==i;hat[test]=pred(fit_model(xx[~test],y[~test],False),xx[test])
    gaps=np.abs(hat)*[e['length'] for e in dev]
    keep(CUT,dict(protocol=digest(PROTO),development=len(dev),past=digest(p),gap=np.quantile(gaps,[.25,.5,.75]).tolist(),
                  continuity=np.quantile(sim,[.25,.5,.75]).tolist()))


def lock(panel):
    cuts=read(CUT);es,_,_=inputs(panel);p=SEAL if panel=='primary' else EXT
    old=read(p)['arms']['development_median'];rows=[]
    for e,r in zip(es,old,strict=True):
        assert e['id']==r['id'];s,common=input_(e);gap=abs(r['gaps']['context'])
        group=int(np.searchsorted(cuts['gap'],gap,side='left'));ctx=r['choices']['context'];hist=r['choices']['context_history']
        rows.append(dict(id=r['id'],gap_q=group,continuity_q=int(np.searchsorted(cuts['continuity'],s,side='left')),
                 suffix='none' if not common else '1-127' if common<128 else '128+',size='large' if e['length']>=1024 else 'small',
                 gap_rows=gap,prior_prefix_cosine=s,prior_common_suffix=common,choices=[ctx,hist,hist if group==0 else ctx]))
    keep(OUT/f'tool-input-settings-{panel}-lock.json',dict(thresholds=digest(CUT),routers=digest(p),rows=rows))


def report(panel):
    p=OUT/f'tool-input-settings-{panel}-lock.json';d=read(p);es,_,_=inputs(panel)
    if panel=='primary':
        t=verified('reveal')
        with np.load(t) as f:obs={k:f[k] for k in f.files}
    else:t,obs=ext_obs('reveal')
    buckets=defaultdict(list)
    for e,r in zip(es,d['rows'],strict=True):
        assert e['id']==r['id']
        y=[int(np.sum(obs[e['id']+'/'+w]>TAU)) for w in 'AB'];ctx,h,gate=r['choices']
        v=[y[ctx]-y[h],y[ctx]-y[gate],y[ctx]-min(y),ctx!=h, y[ctx],y[h]]
        for k in ('gap_q','continuity_q','suffix','size'):buckets[k+'/'+str(r[k])].append(v)
        buckets['all'].append(v)
    result={}
    for name,v in buckets.items():
        v=np.array(v)
        result[name]=dict(repositories=len(v),history_over_context=paired(v[:,0]),closest_quartile_gate_over_context=paired(v[:,1]),
              oracle_over_context=paired(v[:,2]),workers_changed=int(v[:,3].sum()),wins=int(sum(v[:,0]>0)),losses=int(sum(v[:,0]<0)),
              mean_context_rows=float(v[:,4].mean()),mean_history_rows=float(v[:,5].mean()))
    keep(OUT/f'tool-input-settings-{panel}.json',dict(lock=digest(p),targets=digest(t),groups=result))
    for k,r in result.items():
        if k=='all' or k.startswith('gap_q'):print(k,r['repositories'],r['history_over_context'],r['oracle_over_context']['mean'])


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['fit','lock','report']);a.add_argument('panel',nargs='?',choices=['primary','external']);v=a.parse_args()
    if v.action=='fit':fit()
    elif v.action=='lock':lock(v.panel)
    else:report(v.panel)
