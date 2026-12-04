"""Distinguish row-aligned verifier memory from a per-worker count or a shared token effect."""
import argparse
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_policy import roster,verified
from analysis.kv_long_agent_external import data as external,observations as ext_obs,keep
from analysis.kv_natural_decision_loss import LAYOUT,JOINT,data as third_data
from analysis.kv_online_context_policy import fraction_features
from analysis.kv_overnight_screen import OUT,fingerprint
from analysis.kv_rag_transfer_eval import select
from analysis.kv_selective_work import TAU
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'natural-row-mechanism-protocol.md';FIT=OUT/'natural-row-mechanism-fit.json'
NAMES=('context','aligned','permuted')


def arrays(e,h):
    n=e['length'];q=e['views']['Z'];tokens=np.array(q['tokens'][q['start']:q['start']+n])
    for w in ('A','A2','B','B2'):
        z=e['views'][w];assert np.array_equal(z['tokens'][z['start']:z['start']+n],tokens)
    hist=np.array([h[e['id']+'/'+w][:,0] for w in 'AB'],dtype=float)
    pos=(np.arange(n)+.5)/n
    _,inverse,counts=np.unique(tokens,return_inverse=True,return_counts=True)
    interact=np.column_stack((np.ones(n),2*pos-1,np.log1p(counts[inverse])/5))
    signed=fraction_features(e,(0,0))['context']
    plain=(signed[None,:,None]*interact[:,None,:]).reshape(n,-1)
    fails=(hist>TAU).astype(float);old=fails[0]-fails[1]
    margin=np.tanh(np.log1p(hist/TAU));block=np.arange(n)//32
    local=np.bincount(block,weights=old)/np.bincount(block)
    past=np.column_stack((old,margin[0]-margin[1],local[block]))
    rng=np.random.default_rng(int(fingerprint('natural-align-32',e['id'])[:16],16))
    shuffled=np.concatenate([rng.permutation(np.arange(i,min(i+32,n))) for i in range(0,n,32)])
    def add(z):return np.column_stack((plain,(z[:,:,None]*interact[:,None,:]).reshape(n,-1)))
    assert np.all(shuffled//32==block)
    return dict(context=plain,aligned=add(past),permuted=add(past[shuffled])),fails.astype(int),inverse


def training():
    a,b=roster();hfile=verified('history');tfile=verified('reveal')
    with np.load(hfile) as f,np.load(tfile) as t:
        h={k:f[k] for k in f.files};target={}
        for i,e in enumerate(a+b):
            for w in 'AB':
                k=e['id']+'/'+w;target[k]=(h[e['id']+'/dev-truth/'+w][:,0] if i<len(a) else t[k])
    return a+b,h,target


def fit():
    es,h,targets=training();xx={};xy={}
    for e in es:
        f,_,_=arrays(e,h);y=np.diff(np.array([targets[e['id']+'/B']>TAU,targets[e['id']+'/A']>TAU],dtype=float),axis=0)[0]
        n=e['length']
        for name,x in f.items():
            gram=x.T@x/n;rhs=x.T@y/n;xx[name]=xx.get(name,0)+gram;xy[name]=xy.get(name,0)+rhs
    models={}
    for name,g in xx.items():
        # After RMS standardization the penalty in the original coordinates is 4 * RMS squared.
        v=np.diag(g)/len(es);ok=v>1e-20;coef=np.zeros(len(v))
        coef[ok]=np.linalg.solve(g[np.ix_(ok,ok)]+4*np.diag(v[ok]),xy[name][ok]);models[name]=coef.tolist()
    keep(FIT,dict(protocol=digest(PROTO),training_ids=fingerprint([e['id'] for e in es]),models=models))


def residual(a,b,group):
    _,idx=np.unique(group,return_inverse=True);n=np.bincount(idx);fa=np.bincount(idx,weights=a);fb=np.bincount(idx,weights=b)
    expected=np.dot(fa,fb/n);excess=float(np.dot(a,b)-expected)
    moved=(n>1)[idx].sum()
    return excess,moved


def evaluate(panel):
    m=read(FIT);es=external() if panel=='96' else third_data()
    def obs(which):
        return ext_obs(which) if panel=='96' else ext_obs(which,LAYOUT,third_data,JOINT)
    past,h=obs('history');target,t=obs('reveal');raw=[]
    for e in es:
        x,old,token=arrays(e,h);n=e['length'];idx=np.arange(n);y=np.array([t[e['id']+'/'+w]>TAU for w in 'AB'],dtype=int);gap=y[0]-y[1]
        estimated={}
        for name,mat in x.items():
            g=np.clip(mat@np.array(m['models'][name]),-1,1);choice=select(g.sum(),signed_input(e)[1])
            estimated[name]=dict(row_mse=float(np.mean((g-gap)**2)),gap_mae=float(abs(g.sum()-gap.sum())),regret=int(y.sum(axis=1)[choice]-min(y.sum(axis=1))))
        oldgap=old[0]-old[1];both=(oldgap!=0)&(gap!=0);mechanism={}
        for label,group in [('counts',np.zeros(n,int)),('block32',idx//32),('token',token),('token_quarter',4*token+idx*4//n)]:
            vals=[residual(old[j],y[j],group) for j in range(2)];ex=sum(v[0] for v in vals);mov=sum(v[1] for v in vals)
            mechanism[label]=dict(excess_points=100*ex/(2*n),movable=int(mov),excess=float(ex))
        raw.append(dict(id=e['id'],n=n,co_discordance=int(both.sum()),persistent=int(np.sum(oldgap[both]==gap[both])),
                   current_discordance=int(np.sum(gap!=0)),published_discordance=int(np.sum(oldgap!=0)),old_current=mechanism,methods=estimated))
    summary={}
    for a in NAMES:
        summary[a]={k:paired([r['methods'][a][k] for r in raw]) for k in raw[0]['methods'][a]}
    gains={}
    for a,b in [('context','aligned'),('permuted','aligned')]:
        gains[b+'_over_'+a]={k:paired([r['methods'][a][k]-r['methods'][b][k] for r in raw]) for k in raw[0]['methods'][a]}
    association={}
    for k in raw[0]['old_current']:
        v=[r['old_current'][k] for r in raw];association[k]=dict(repo_mean_excess_percentage_points=paired([a['excess_points'] for a in v]),
          pooled_excess_points_among_movable=100*sum(a['excess'] for a in v)/sum(a['movable'] for a in v),fraction_movable=sum(a['movable'] for a in v)/(2*sum(r['n'] for r in raw)))
    co=sum(r['co_discordance'] for r in raw);persist=sum(r['persistent'] for r in raw)
    keep(OUT/f'natural-row-mechanism-{panel}.json',dict(fit=digest(FIT),past=digest(past),target=digest(target),repos=len(raw),rows=raw,
         method=summary,gains=gains,alignment=association,total_positions=sum(r['n'] for r in raw),both_disagree=co,
         persistent_among_both=persist/co,mean_repository_discordance=paired([r['current_discordance']/r['n'] for r in raw])))
    print(panel,'persistence',persist/co,'value over shuffle',gains['aligned_over_permuted'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','96','256']);a=p.parse_args()
    if a.mode=='fit':fit()
    else:evaluate(a.mode)
