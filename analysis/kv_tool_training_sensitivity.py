"""Vary the training sample while preserving provenance and independent target revelation."""
import argparse
from pathlib import Path
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_long_agent_external import keep,observations as ext_obs,LOCK as EXTERNAL
from analysis.kv_long_agent_policy import roster,verified,SEAL
from analysis.kv_online_context_policy import features
from analysis.kv_overnight_screen import OUT,atomic_json,fingerprint
from analysis.kv_rag_transfer_eval import fit_model,pred
from analysis.kv_selective_work import inputs,TAU
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'tool-training-sensitivity-protocol.md';FIT=OUT/'tool-training-sensitivity-fit.npz';META=OUT/'tool-training-sensitivity-fit.json'


def save(path,arr):
    if path.exists():
        with np.load(path) as old:
            assert set(arr)==set(old.files) and all(np.array_equal(v,old[k]) for k,v in arr.items())
    else:
        with path.open('wb') as f:np.savez_compressed(f,**arr)


def fit():
    dev,_=roster();p=verified('history');n=len(dev)
    with np.load(p) as f:o={k:f[k] for k in f.files}
    g=np.array([float(np.mean(o[e['id']+'/dev-truth/A'][:,0]>TAU))-float(np.mean(o[e['id']+'/dev-truth/B'][:,0]>TAU)) for e in dev])
    feat=[features(e,o,TAU) for e in dev];x=[np.asarray([r[k] for r in feat]) for k in ('context','context_history')]
    rng=np.random.default_rng(946213)
    allsets={'full':[np.arange(n)],'leave_one':[np.delete(np.arange(n),i) for i in range(n)]}
    for size in (16,32,64):allsets[str(size)]=[rng.choice(n,size,replace=False) for _ in range(256)]
    allsets['bootstrap79']=[rng.choice(n,n,replace=True) for _ in range(256)]
    arr={};full=read(SEAL)['models']['development_median']['fit']
    for tag,sets in allsets.items():
        for j,name in enumerate(('context','context_history')):
            mods=[fit_model(x[j][ix],g[ix],False) for ix in sets]
            if tag=='full':assert mods[0]==full[name]
            arr[tag+'/'+name]=np.array([m['coef'] for m in mods]);assert all(m['intercept']==0 for m in mods)
        arr[tag+'/indices']=np.array(sets)
    save(FIT,arr);keep(META,dict(protocol=digest(PROTO),coefficients=digest(FIT),past=digest(p),training=fingerprint([e['repo'] for e in dev])))


def lock(panel):
    es,p,obs=inputs(panel);feat=[features(e,obs,TAU) for e in es];fb=np.array([signed_input(e)[1] for e in es])
    choices={}
    with np.load(FIT) as f:
        for k in f.files:
            tag,name=k.split('/')
            if name=='indices':continue
            x=np.array([r[name] for r in feat])
            v=(x@f[k].T).T * np.array([e['length'] for e in es])[None,:]
            picks=np.where(abs(v)>1e-12,v>0,fb).astype(np.uint8)
            choices[k]=np.packbits(picks,axis=1,bitorder='little')
    old=read(SEAL if panel=='primary' else EXTERNAL)['arms']['development_median']
    for name in ('context','context_history'):
        assert np.array_equal(np.unpackbits(choices['full/'+name][0],bitorder='little',count=len(old)),[r['choices'][name] for r in old])
    path=OUT/f'tool-training-{panel}-choices.npz';save(path,choices)
    keep(OUT/f'tool-training-{panel}-seal.json',dict(fit=digest(FIT),choices=digest(path),history=digest(p),ids=[e['id'] for e in es]))


def report(panel):
    meta=OUT/f'tool-training-{panel}-seal.json';m=read(meta);path=OUT/f'tool-training-{panel}-choices.npz'
    assert digest(path)==m['choices']
    if panel=='primary':
        t=verified('reveal')
        with np.load(t) as f:obs={k:f[k] for k in f.files}
    else:t,obs=ext_obs('reveal')
    n=len(m['ids']);y=np.array([[np.sum(obs[k+'/'+w]>TAU) for w in 'AB'] for k in m['ids']])
    def summary(v):return dict(mean=float(np.mean(v)),median=float(np.median(v)),range=[float(min(v)),float(max(v))],q05_q95=np.quantile(v,[.05,.95]).tolist())
    groups={}
    with np.load(path) as f:
        def choices(tag,a):return np.unpackbits(f[tag+'/'+a],axis=1,bitorder='little',count=n)
        for tag in ('full','leave_one','16','32','64','bootstrap79'):
            costs={};switch={}
            for a in ('context','context_history'):
                w=choices(tag,a);costs[a]=y[np.arange(n),w].mean(axis=1);switch[a]=summary(np.mean(w!=choices('full',a),axis=1))
            gain=costs['context']-costs['context_history']
            groups[tag]=dict(fits=len(gain),history_over=summary(gain),positive_fraction=float(np.mean(gain>0)),
                             mean_rows={a:summary(v) for a,v in costs.items()},choice_change_fraction=switch)
    keep(OUT/f'tool-training-{panel}-results.json',dict(seal=digest(meta),targets=digest(t),test_repositories=n,groups=groups))
    print(panel,[(a,v['history_over']['median'],v['history_over']['q05_q95'],v['positive_fraction']) for a,v in groups.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','lock','report']);p.add_argument('panel',nargs='?',choices=['primary','external']);a=p.parse_args()
    if a.mode=='fit':fit()
    elif a.mode=='lock':lock(a.panel)
    else:report(a.panel)
