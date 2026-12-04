"""Learn a paired placement model from repair consequences, including a protected history override."""
import argparse
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import matching,materialize,observations,keep,COHORT as FIRST
from analysis.kv_long_agent_policy import roster,verified,COHORT as ORIG
from analysis.kv_online_context_policy import features
from analysis.kv_overnight_device import prepare_inputs
from analysis.kv_overnight_screen import OUT,PRIVATE,fingerprint,atomic_json,private_rows
from analysis.kv_rag_transfer_eval import fit_model,pred,select
from analysis.kv_selective_work import TAU
from analysis.kv_wrapped_quality_policy import signed_input

LAYOUT='tool-decision-loss'
PROTO=OUT/'natural-decision-loss-protocol.md';COHORT=OUT/'decision-loss-roster.json'
FIT=OUT/'decision-loss-fit.json';LOCK=OUT/'decision-loss-choices.json';RAW=PRIVATE/'decision-loss-cases.json.gz'
JOINT=OUT/'decision-loss-joint-seal.json'


def cohort():
    ranked,segs,_,_=matching();first=read(FIRST)
    assert first['selected']==ranked[:96]
    chosen=ranked[96:352];assert len(chosen)==256
    previous=read(ORIG)['rows']+first['selected']
    for field in ('repo','unit','id'):
        assert len({r[field] for r in chosen})==256 and not {r[field] for r in chosen}&{r[field] for r in previous}
    full=materialize(chosen,segs);atomic_json(RAW,full)
    keep(COHORT,dict(protocol=digest(PROTO),original=digest(ORIG),first=digest(FIRST),selected=chosen,private=digest(RAW),
                     reserved_unopened=len(ranked)-352))
    print('remaining independent matching',len(ranked)-352,'study',len(full))


def data():
    d=read(COHORT);assert digest(RAW)==d['private'];return private_rows(RAW)


def stage(kind):
    keys=('A','B','A2','B2') if kind=='history' else ('A','B','Z')
    if kind=='reveal':
        assert read(LOCK)['fit']==digest(FIT)
        keep(JOINT,dict(objective=digest(LOCK),close=digest(OUT/'natural-close-confirmation-choices.json')))
    prepare_inputs(kind,[dict(id=e['id'],length=e['length'],views={w:e['views'][w] for w in keys}) for e in data()],LAYOUT,None if kind=='history' else digest(JOINT))


def logistic(x,y):
    scale=np.sqrt(np.mean(x*x,axis=0));active=scale>1e-12
    nonzero=y!=0;u=x[nonzero][:,active]/scale[active];sign=np.sign(y[nonzero])
    weight=abs(y[nonzero]).astype(float);weight/=weight.mean()
    def obj(b):
        t=-sign*(u@b)
        return float(weight@np.logaddexp(0,t)+2*(b@b)),u.T@(-sign*weight*expit(t))+4*b
    res=minimize(obj,np.zeros(u.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-13,'gtol':1e-8})
    assert res.success and np.max(abs(res.jac))<.001
    coef=np.zeros(x.shape[1]);coef[active]=res.x/scale[active]
    return dict(coef=coef.tolist(),intercept=0.)


def train():
    dev,oldtest=roster();es=dev+oldtest;assert len({e['repo'] for e in es})==225
    p=verified('history');q=verified('reveal')
    with np.load(p) as f, np.load(q) as targets:
        h={k:f[k] for k in f.files}
        y=np.array([[int(((h[e['id']+'/dev-truth/'+w][:,0] if i<len(dev) else targets[e['id']+'/'+w])>TAU).sum()) for w in 'AB'] for i,e in enumerate(es)])
    ratios=np.asarray([e['length'] for e in es]);diff=y[:,0]-y[:,1]
    names=('context','context_history');xx=[features(e,h,TAU) for e in es];fb=np.array([signed_input(e)[1] for e in es])
    folds=np.empty(len(es),int);order=sorted(range(len(es)),key=lambda i:fingerprint('decision-loss-train-fold',es[i]['repo']))
    folds[order]=np.arange(len(es))%5;scores=[];models={}
    for k in names:
        x=np.asarray([r[k] for r in xx]);held=np.empty(len(es))
        for j in range(5):
            m=logistic(x[folds!=j],diff[folds!=j]);held[folds==j]=pred(m,x[folds==j])
        scores.append(held)
        models['logit/'+k]=logistic(x,diff)
        models['ridge/'+k]=fit_model(x,diff/ratios,False)
    def price(s):
        a=np.where(abs(s)>1e-12,s>0,fb).astype(int)
        return y[np.arange(len(es)),a]
    grid={};base=price(scores[0]);rng=np.random.default_rng(770541);draw=rng.integers(0,len(es),(10000,len(es)))
    for weight in (0,.125,.25,.5,.75,1):
        s=scores[0]+weight*(scores[1]-scores[0]);saved=base-price(s)
        grid[str(weight)]=dict(mean=float(saved.mean()),low90=float(np.quantile(saved[draw].mean(axis=1),.10)),
                               changed_price=int(np.count_nonzero(saved)))
    eligible=[float(k) for k,v in grid.items() if v['low90']>0]
    best=max(eligible,key=lambda v:(grid[str(int(v) if v.is_integer() else v)]['mean'],-v)) if eligible else 0.
    keep(FIT,dict(protocol=digest(PROTO),past=digest(p),targets=digest(q),training=[e['repo'] for e in es],models=models,folds=folds.tolist(),
                  oof_grid=grid,blend=float(best),confidence_quartiles=np.quantile(abs(scores[0]),[.25,.5,.75]).tolist()))
    print('selected history weight',best,'out-of-fold',grid)


def lock():
    assert LOCK.exists() or not (OUT/(LAYOUT+'-device-reveal-scores.npz')).exists()
    model=read(FIT);p,obs=observations('history',LAYOUT,data,LOCK);rows=[]
    for e in data():
        x=features(e,obs,TAU);fb=signed_input(e)[1];g={}
        for arm,m in model['models'].items():
            kind,k=arm.split('/');g[arm]=float(pred(m,x[k]))*(e['length'] if kind=='ridge' else 1)
        g['blend']=g['logit/context']+model['blend']*(g['logit/context_history']-g['logit/context'])
        rows.append(dict(id=e['id'],choices={key:select(val,fb) for key,val in g.items()},confidence=abs(g['logit/context']),length=e['length']))
    keep(LOCK,dict(fit=digest(FIT),prior=digest(p),cohort=digest(COHORT),rows=rows))


def report():
    m=read(FIT);seal=read(LOCK);p,obs=observations('reveal',LAYOUT,data,JOINT);priced=[]
    for r in seal['rows']:
        y=[int((obs[r['id']+'/'+w]>TAU).sum()) for w in 'AB']
        priced.append(dict(r,true=y,regret={k:y[i]-min(y) for k,i in r['choices'].items()}))
    groups={'full':priced,'large':[e for e in priced if e['length']>=1024],'smaller':[e for e in priced if e['length']<1024]}
    for q in range(4):groups['confidence_q'+str(q+1)]=[e for e in priced if np.searchsorted(m['confidence_quartiles'],e['confidence'],side='right')==q]
    res={}
    for key,rows in groups.items():
        if not rows:continue
        pairs={}
        for a,b in [('logit/context','blend'),('logit/context','logit/context_history'),('ridge/context','ridge/context_history'),('ridge/context','logit/context')]:
            d=np.array([r['regret'][a]-r['regret'][b] for r in rows])
            pairs[b+'_over_'+a]=dict(saved=paired(d.tolist()),changes=sum(r['choices'][a]!=r['choices'][b] for r in rows),wins=int((d>0).sum()),losses=int((d<0).sum()))
        res[key]=dict(n=len(rows),effects=pairs,regret={k:paired([r['regret'][k] for r in rows]) for k in rows[0]['regret']})
    keep(OUT/'decision-loss-results.json',dict(lock=digest(LOCK),targets=digest(p),summary=res,rows=priced))
    print('independent cost-aware routing',res['full'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['cohort','history','train','lock','reveal','report']);act=ap.parse_args().action
    if act in ('history','reveal'):stage(act)
    else:{'cohort':cohort,'train':train,'lock':lock,'report':report}[act]()
