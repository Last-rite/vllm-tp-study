"""Retrospective leave-panel-out comparisons and matched history-channel attribution on 81 articles."""
from contextlib import ExitStack
from statistics import mean

import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_rag_row_history import cohorts,row_features,logit_fit
from analysis.kv_rag_transfer_eval import meta,fit_model,pred,select

ARMS=('row_metadata','mse','l1','shuffled','margin_only','mse_only','l1_only','no_anchor_interactions')


def expand(e,w,hist,scales,tau):
    main=row_features(e,w,hist,scales,tau)
    base=main['row_metadata'];mse=main['mse'][:,-4:];l1=main['l1'][:,-4:]
    def add(*cols):
        return np.column_stack([base,*cols])
    return dict(main,margin_only=add(mse[:,1],mse[:,3]),mse_only=add(mse[:,0],mse[:,2]),
                l1_only=add(l1[:,0],l1[:,2]),no_anchor_interactions=add(mse[:,0],mse[:,1]))


def fold(train,test,hist,truth,tau):
    collection=np.concatenate([hist[r['id']+'/'+w] for r in train for w in 'AB'])
    scales=[float(np.median(v[v>0])) for v in collection[:,1:].T]
    xx={a:[] for a in ARMS};yy=[];ww=[];groups=[];gaptruth=[]
    for e in train:
        per=[]
        for w in 'AB':
            k=e['id']+'/'+w
            features=expand(e,w,hist[k],scales,tau);y=truth[k]>tau
            for arm in ARMS:xx[arm].append(features[arm])
            yy.append(y);ww.append(np.full(len(y),1/len(y)));per.append(float(y.mean()))
        s=np.column_stack([meta(e),np.log(ratios(e))]);groups.append(s[0]-s[1]);gaptruth.append(per[0]-per[1])
    y=np.concatenate(yy);wts=np.concatenate(ww)
    models={a:logit_fit(np.concatenate(xx[a]),y,wts) for a in ARMS}
    signed=fit_model(np.array(groups),np.array(gaptruth),False)
    result=[]
    for e in test:
        k=e['id'];votes={m:[] for m in ARMS};n=e['length']
        prev=[];target=[]
        for w in 'AB':
            ident=k+'/'+w;feat=expand(e,w,hist[ident],scales,tau)
            for a in ARMS:votes[a].append(float(expit(pred(models[a],feat[a])).sum()))
            prev.append(float((hist[ident][:,0]>tau).mean()));target.append(int((truth[ident]>tau).sum()))
        s=np.column_stack([meta(e),np.log(ratios(e))]);fallback=int(s[0,0]<s[1,0])
        gaps={a:u-v for a,(u,v) in votes.items()};gaps['signed_metadata']=float(pred(signed,s[0]-s[1]))*n
        decisions={a:select(d,fallback) for a,d in gaps.items()}
        z=e['views']['Z'];za=set(z['tokens'][-32:]);prior=[set(e['views'][w+'2']['tokens'][-32:]) for w in 'AB']
        distance=len(z['tokens'])-15.5-z['start']-(n+1)/2
        result.append(dict(id=k,choices=decisions,gaps=gaps,failed=target,setting=dict(long=len(z['tokens'])>=4500,
                far=distance>=2048,anchors_overlap=all(bool(za&v) for v in prior),prior_disagreement=abs(prev[0]-prev[1])>=.10)))
    return result


def summary(rows):
    if not rows:return dict(n=0)
    out={}
    for a in (*ARMS,'signed_metadata'):
        g=[r['failed'][r['choices'][a]]-r['failed'][r['choices']['mse']] for r in rows]
        out[a]=dict(savings=paired(g),n_changed=sum(r['choices'][a]!=r['choices']['mse'] for r in rows),
                           wins=sum(v>0 for v in g),losses=sum(v<0 for v in g),
                           leave_one_article_out_min=(sum(g)-max(g))/(len(g)-1) if len(g)>1 else None,
                           oracle_gap=mean(r['failed'][r['choices'][a]]-min(r['failed']) for r in rows))
    return dict(n=len(rows),mse_over=out)


def run():
    dev,third=cohorts();panels=[dev[:32],dev[32:],third];source={};result={}
    with ExitStack() as ctx:
        def arrays(name):
            p=OUT/(name+'.npz');source[name]=digest(p);f=ctx.enter_context(np.load(p));return {k:f[k] for k in f.files}
        hist=arrays('row-history-device-history-scores')
        truth={k:a for s in ('rag','transport','row-history') for k,a in arrays(s+'-device-reveal-scores').items()}
        assert len(hist)==len(truth)==162
        original=read(OUT/'row-history-lock.json')['arms']
        for name,ref in original.items():
            folds={}
            for j,test in enumerate(panels):
                train=[e for i,p in enumerate(panels) if i!=j for e in p]
                rows=fold(train,test,hist,truth,ref['threshold'])
                if j==2:
                    for old,new in zip(ref['rows'],rows):
                        assert old['id']==new['id'] and all(new['choices'][a]==pick for a,pick in old['choices'].items())
                        assert max(abs(v-new['gaps'][a]) for a,v in old['gap'].items())<1.e-3
                folds[str(j+1)]=rows
                print(name,j+1,len(rows),flush=True)
            pooled=sum(folds.values(),[]);settings={}
            for key in pooled[0]['setting']:
                settings[key]={str(b):summary([r for r in pooled if r['setting'][key]==b]) for b in (True,False)}
            result[name]=dict(folds={k:summary(r) for k,r in folds.items()},pooled=summary(pooled),settings=settings,rows=folds)
    return dict(protocol=digest(OUT/'robustness-protocol.md'),inputs=source,arms=result)


if __name__=='__main__':atomic_json(OUT/'robustness-results.json',run())
