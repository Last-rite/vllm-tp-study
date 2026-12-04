"""Fit original matched per-row verifier and L1 controls on RAG-shaped multi-donor histories."""
import argparse
from contextlib import ExitStack
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_overnight_device import prepare_inputs
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows,fingerprint
from analysis.kv_rag_attention_transport import independent,ratios
from analysis.kv_rag_transfer_eval import cases,meta,fit_model,pred,select


def cohorts():
    dev=cases()+independent();raw=PRIVATE/'row-history-surrogate.json.gz';seal=read(OUT/'row-history-cohort.json')
    assert digest(raw)==seal['private'];test=private_rows(raw)
    assert len(test)>=16 and len(dev)==64
    for k in ('id','passage','session_sha256','article_sha256'):assert len({r[k] for r in dev+test})==len(dev)+len(test)
    return dev,test


def prepare(stage):
    dev,test=cohorts();src=dev+test if stage=='history' else test
    keys=('A','B','A2','B2') if stage=='history' else ('A','B','Z')
    prepare_inputs(stage,[dict(id=e['id'],length=e['length'],views={k:e['views'][k] for k in keys}) for e in src],
             'row-history',None if stage=='history' else digest(OUT/'row-history-lock.json'))


def logit_fit(x,y,w):
    sw=w.sum();center=np.average(x,weights=w,axis=0)
    scale=np.sqrt(np.average((x-center)**2,weights=w,axis=0));scale[scale<1e-8]=1
    z=np.column_stack([(x-center)/scale,np.ones(len(x))])
    def obj(c):
        g=z@c
        loss=np.dot(w,np.logaddexp(0.,g)-y*g)+.5*c[:-1]@c[:-1]
        grad=z.T@(w*(expit(g)-y));grad[:-1]+=c[:-1]
        return loss,grad
    result=minimize(obj,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options=dict(ftol=1e-13,gtol=1e-8,maxiter=300))
    assert result.success and abs(sw-round(sw))<1e-7
    coef=result.x[:-1]/scale
    return dict(coef=coef.tolist(),intercept=float(result.x[-1]-center@coef))


def metadata_rows(e,w):
    worker='AB'.index(w);x=np.r_[meta(e)[worker],np.log(ratios(e)[worker])]
    n=e['length'];off=(np.arange(n)+.5)/n
    z=e['views']['Z'];past=e['views'][w+'2'];anchor0=set(past['tokens'][-32:]);anchor1=set(z['tokens'][-32:])
    dis=1-len(anchor0&anchor1)/max(1,len(anchor0|anchor1))
    distance=np.log((len(z['tokens'])-15.5-z['start']-np.arange(n))/1024)
    return np.column_stack([np.tile(x,(n,1)),off,off*distance,off*x[0],off*x[1],np.full(n,dis)])


def row_features(e,w,observed,scales,tau):
    base=metadata_rows(e,w)
    n=e['length'];dis=base[0,-1]
    def augment(raw,column):
        score=raw[:,0];v=np.log1p(raw[:,column]/scales[column-1]);m=np.clip(1-score/tau,-10,10)
        return np.column_stack([base,v,m,v*dis,m*dis])
    perm=np.random.default_rng(int(fingerprint('row-history-shuffle',e['id'],w)[:16],16)).permutation(n)
    return {'row_metadata':base,'mse':augment(observed,1),'l1':augment(observed,2),'shuffled':augment(observed[perm],1)}


def freeze():
    dev,test=cohorts();src=OUT/'row-history-device-history-scores.npz'
    inputs={};arms={};arrays={}
    with ExitStack() as resources:
        def opened(file):
            path=OUT/(file+'.npz');inputs[file]=digest(path)
            return resources.enter_context(np.load(path))
        h=opened('row-history-device-history-scores')
        oldh=[opened(f+'-device-history-scores') for f in ('rag','transport')]
        oldt=[opened(f+'-device-reveal-scores') for f in ('rag','transport')]
        assert set(h.files)=={e['id']+'/'+w for e in dev+test for w in 'AB'}
        hist={k:h[k] for k in h.files};truth={k:x[k] for x in oldt for k in x.files}
        for x in oldh:
            for k in x.files:assert np.array_equal(hist[k][:,0],x[k])
        pos=np.concatenate([hist[e['id']+'/'+w] for e in dev for w in 'AB'])
        scales=[float(np.median(v[v>0])) for v in pos[:,1:].T];assert min(scales)>0
        for name,prev in read(OUT/'rag-fit-lock.json')['arms'].items():
            tau=prev['threshold'];xx={};ys=[];weights=[];gaps=[];xgap=[]
            for e in dev:
                ys_pair=[]
                metadata=np.column_stack([meta(e),np.log(ratios(e))]);xgap.append(metadata[0]-metadata[1])
                for w in 'AB':
                    k=e['id']+'/'+w;flag=(truth[k]>tau).astype(float);ys.append(flag);ys_pair.append(flag.mean())
                    n=e['length'];weights.append(np.full(n,1/n))
                    for m,x in row_features(e,w,hist[k],scales,tau).items():xx.setdefault(m,[]).append(x)
                gaps.append(ys_pair[0]-ys_pair[1])
            y=np.concatenate(ys);wt=np.concatenate(weights)
            fitted={a:logit_fit(np.concatenate(x),y,wt) for a,x in xx.items()}
            stronger=fit_model(np.asarray(xgap),np.asarray(gaps),False);rows=[]
            for e in test:
                meta_pair=np.column_stack([meta(e),np.log(ratios(e))]);ref=int(meta_pair[0,0]<meta_pair[1,0])
                count={a:[] for a in fitted};mean_probs={}
                for w in 'AB':
                    k=e['id']+'/'+w;x=row_features(e,w,hist[k],scales,tau)
                    for a,m in fitted.items():
                        p=expit(pred(m,x[a]));count[a].append(float(p.sum()))
                        mean_probs[w+'/'+a]=p.astype(np.float32)
                gap={a:float(v[0]-v[1]) for a,v in count.items()}
                gap['signed_metadata']=float(pred(stronger,meta_pair[0]-meta_pair[1]))*e['length']
                choice={a:select(g,ref) for a,g in gap.items()}
                assert all(choice[a]==1-select(-g,1-ref) for a,g in gap.items())
                rows.append(dict(id=e['id'],gap=gap,counts=count,choices=choice))
                arrays.update({name+'/'+e['id']+'/'+role:p for role,p in mean_probs.items()})
            arms[name]=dict(threshold=tau,models=fitted,signed_metadata=stronger,rows=rows)
    return dict(protocol=digest(OUT/'row-history-protocol.md'),source_inputs=inputs,cohort=digest(OUT/'row-history-cohort.json'),scales=scales,arms=arms),arrays


def report():
    lock=read(OUT/'row-history-lock.json');result={};source=OUT/'row-history-device-reveal-scores.npz';prob=OUT/'row-history-probabilities.npz'
    assert digest(prob)==lock['probabilities'] and digest(source)==read(OUT/'row-history-device-reveal-accounting.json')['scores_sha256']
    with np.load(source) as target,np.load(prob) as ps:
        for name,method in lock['arms'].items():
            rows=[];stats={};tau=method['threshold']
            for r in method['rows']:
                ys=[target[r['id']+'/'+w]>tau for w in 'AB']
                failed=[int(y.sum()) for y in ys];nll={}
                for arm in r['counts']:
                    val=[]
                    for w,y in zip('AB',ys):
                        p=np.clip(ps[name+'/'+r['id']+'/'+w+'/'+arm].astype(float),1e-12,1-1e-12)
                        val.append(float(-np.mean(np.where(y,np.log(p),np.log1p(-p)))))
                    nll[arm]=mean(val)
                rows.append(dict(r,failed=failed,nll=nll))
            arms=list(rows[0]['choices'])
            for a in arms:
                err=[r['gap'][a]-(r['failed'][0]-r['failed'][1]) for r in rows]
                stat=dict(gap_mae=mean(abs(x) for x in err),gap_rmse=mean(x*x for x in err)**.5,
                   missing_oracle_rows=mean(r['failed'][r['choices'][a]]-min(r['failed']) for r in rows))
                if a!='signed_metadata':
                    stat.update(nll=mean(r['nll'][a] for r in rows),count_mae=mean(abs(c-y) for r in rows for c,y in zip(r['counts'][a],r['failed'])))
                stats[a]=stat
            effects={}
            for base in [a for a in arms if a!='mse']:
                dif=[r['failed'][r['choices'][base]]-r['failed'][r['choices']['mse']] for r in rows]
                effects[base]=dict(saving=paired(dif),switches=sum(r['choices']['mse']!=r['choices'][base] for r in rows),
                                 wins=sum(x>0 for x in dif),losses=sum(x<0 for x in dif))
            gate=all(effects[a]['saving']['family_bootstrap_95'][0]>0 and effects[a]['wins']+effects[a]['losses']>=4 for a in ('row_metadata','signed_metadata')) and effects['l1']['saving']['mean']>=0
            result[name]=dict(families=len(rows),stats=stats,mse_over=effects,passes_gate=gate,rows=rows)
    return dict(lock=digest(OUT/'row-history-lock.json'),reveal=digest(source),arms=result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('history','freeze','reveal','report'));s=parser.parse_args().stage
    if s in ('history','reveal'):prepare(s)
    elif s=='freeze':
        d,arrays=freeze();path=OUT/'row-history-probabilities.npz';np.savez_compressed(path,**arrays)
        d['probabilities']=digest(path);atomic_json(OUT/'row-history-lock.json',d);print(len(arrays),'locked probability vectors')
    else:
        d=report();atomic_json(OUT/'row-history-results.json',d);print({n:a['passes_gate'] for n,a in d['arms'].items()})
