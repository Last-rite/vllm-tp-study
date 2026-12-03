"""Distinguish absolute donor count accuracy, signed decision errors and realized placement regret."""
import argparse
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import keep,observations as ext_obs,LOCK as EXTERNAL
from analysis.kv_long_agent_policy import roster,verified,SEAL
from analysis.kv_online_context_policy import context
from analysis.kv_overnight_screen import OUT,fingerprint
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_rag_transfer_eval import fit_model,pred,select,meta
from analysis.kv_selective_work import TAU,inputs
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'natural-count-calibration-protocol.md';FIT=OUT/'natural-count-fit.json'


def features(e,obs):
    rates=[float(np.mean(obs[e['id']+'/'+w][:,0]>TAU)) for w in 'AB']
    return donor_features(e,rates)


def donor_features(e,rates):
    geo=meta(e);ratio=np.log(ratios(e));v=e['views']
    prefixes={w:tuple(z['tokens'][:z['start']]) for w,z in v.items()};z=v['Z'];out=[]
    for j,w in enumerate('AB'):
        o=v[w];p=v[w+'2'];past=rates[j]
        oc=context(prefixes['Z'],prefixes[w]);pc=context(prefixes['Z'],prefixes[w+'2'])
        a=np.r_[geo[j],ratio[j],oc,pc,np.log1p([e['length'],len(z['tokens']),z['start'],len(o['tokens']),o['start'],len(p['tokens']),p['start']])]
        out.append(dict(metadata=a,history=np.r_[a,past,past*pc[0]],carry=past))
    return out


def fit():
    dev,_=roster();p=verified('history')
    with np.load(p) as f:o={k:f[k] for k in f.files}
    obs=[];ys=[]
    for e in dev:
        obs+=features(e,o)
        ys.extend(np.mean(o[e['id']+'/dev-truth/'+w][:,0]>TAU) for w in 'AB')
    m={a:fit_model([v[a] for v in obs],ys,True) for a in ('metadata','history')}
    keep(FIT,dict(protocol=digest(PROTO),source=digest(p),training=fingerprint([e['repo'] for e in dev]),models=m))


def lock(panel):
    es,p,obs=inputs(panel);m=read(FIT);out=[]
    old=read(SEAL if panel=='primary' else EXTERNAL)['arms']['development_median']
    for e,r in zip(es,old,strict=True):
        assert e['id']==r['id']
        d=features(e,obs);_,fb=signed_input(e)
        rates={a:[float(np.clip(pred(model,v[a]),0,1)) for v in d] for a,model in m['models'].items()}
        rates['carry']=[z['carry'] for z in d]
        hat={k:(v[0]-v[1])*e['length'] for k,v in rates.items()}
        hat['signed_context']=r['gaps']['context'];hat['signed_history']=r['gaps']['context_history']
        out.append(dict(id=e['id'],n=e['length'],fractions=rates,gaps=hat,choices={k:select(v,fb) for k,v in hat.items()}))
    keep(OUT/f'natural-count-{panel}-predictions.json',dict(model=digest(FIT),past=digest(p),rows=out))


def report(panel):
    file=OUT/f'natural-count-{panel}-predictions.json';r=read(file);es,_,_=inputs(panel)
    if panel=='primary':
        t=verified('reveal')
        with np.load(t) as f:y={k:f[k] for k in f.files}
    else:t,y=ext_obs('reveal')
    rows=[]
    for e,p in zip(es,r['rows'],strict=True):
        assert e['id']==p['id']
        target=np.array([np.sum(y[e['id']+'/'+w]>TAU) for w in 'AB']);n=e['length']
        arms={}
        for a,gap in p['gaps'].items():
            observed=target[0]-target[1];w=p['choices'][a]
            m=dict(gap_error=abs(gap-observed),regret=float(target[w]-min(target)),selected=float(target[w]))
            if a in p['fractions']:
                error=n*np.asarray(p['fractions'][a])-target
                m.update(donor_error=float(np.abs(error).mean()),common_error=abs(float(error.mean())))
                assert abs(m['donor_error']-max(m['common_error'],m['gap_error']/2))<1e-8
            arms[a]=m
        rows.append(dict(id=e['id'],n=n,arms=arms))
    groups={}
    for a in rows[0]['arms']:
        group={}
        for metric in rows[0]['arms'][a]:
            v=[r['arms'][a][metric] for r in rows];group[metric]=dict(rows=paired(v),fractions=paired([x/r['n'] for x,r in zip(v,rows,strict=True)]))
        groups[a]=group
    paired_delta={a:{k:paired([r['arms']['metadata'][k]-r['arms'][a][k] for r in rows]) for k in rows[0]['arms'][a] if k in rows[0]['arms']['metadata']}
                  for a in rows[0]['arms']}
    keep(OUT/f'natural-count-{panel}.json',dict(seal=digest(file),target=digest(t),repositories=len(rows),groups=groups,metadata_minus=paired_delta))
    print(panel,{a:{k:round(v['rows']['mean'],2) for k,v in m.items()} for a,m in groups.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','lock','report']);p.add_argument('panel',nargs='?',choices=['primary','external']);a=p.parse_args()
    if a.mode=='fit':fit()
    elif a.mode=='lock':lock(a.panel)
    else:report(a.panel)
