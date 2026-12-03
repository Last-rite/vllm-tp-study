"""Bound the original signed routing score from resident heavy-token summaries."""
import json
from collections import Counter
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_long_agent_external import data as external,observations,keep
from analysis.kv_long_agent_policy import roster,SEAL,verified
from analysis.kv_natural_decision_loss import LAYOUT,JOINT,data as third
from analysis.kv_overnight_screen import OUT
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_online_context_policy import features
from analysis.kv_selective_work import TAU
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'natural-lexical-bounds-protocol.md';KS=(0,2,4,8,16,32,64)
@lru_cache(maxsize=128)
def bags(t):
    n=len(t)
    return [Counter(a) for a in [t,t[-512:],*[t[n*i//4:n*(i+1)//4] for i in range(4)]]]


def bin_bounds(a,b):
    # The integer numerators and norms are exact for all supported 4K contexts.
    aa=sum(v*v for v in a.values());bb=sum(v*v for v in b.values());summed=sum(b.values())
    if not aa or not bb:
        cos=float(aa==bb);return cos,np.full((len(KS),2),cos),np.zeros(len(KS),int)
    norm=np.sqrt(aa*bb);truth=sum(v*b.get(t,0) for t,v in a.items())/norm
    top=sorted(a.items(),key=lambda kv:(-kv[1],kv[0]))
    bounds=[];entries=[]
    for k in KS:
        heavy=top[:k];low=sum(v*b.get(t,0) for t,v in heavy)
        ar=aa-sum(v*v for _,v in heavy);br=bb-sum(b.get(t,0)**2 for t,_ in heavy)
        tailmax=top[k][1] if k<len(top) else 0
        remain=min(np.sqrt(ar*br),tailmax*(summed-sum(b.get(t,0) for t,_ in heavy)))
        bounds.append([low/norm,min(1.,(low+remain)/norm)]);entries.append(len(heavy))
    bounds=np.asarray(bounds)
    assert np.all(bounds[:,0]<=truth+1e-12) and np.all(bounds[:,1]>=truth-1e-12)
    assert np.all(np.diff(bounds[:,0])>=-1e-12) and np.all(np.diff(bounds[:,1])<=1e-12)
    return truth,bounds,np.asarray(entries)


def measure(panel):
    if panel=='146':
        _,es=roster();p=verified('history')
        with np.load(p) as f:h={k:f[k] for k in f.files if '/dev-truth/' not in k}
    elif panel=='96':es=external();p,h=observations('history')
    else:es=third();p,h=observations('history',LAYOUT,third,JOINT)
    fit=read(SEAL)['models']['development_median']['fit'];rows=[]
    for e in es:
        x,fb=signed_input(e);exact_features=features(e,h,TAU)
        rate=[np.mean(h[e['id']+'/'+w][:,0]>TAU) for w in 'AB']
        prefixes={w:tuple(v['tokens'][:v['start']]) for w,v in e['views'].items()}
        z=bags(prefixes['Z']);bounds={};exact={};entry=np.zeros((2,len(KS)),int)
        for j,w in enumerate('AB'):
            for idx,t in enumerate(('','2')):
                a=bags(prefixes[w+t]);result=[bin_bounds(aa,bb) for aa,bb in zip(a,z,strict=True)]
                for i,(actual,b,n) in enumerate(result):exact[j,idx,i]=actual;bounds[j,idx,i]=b;entry[j]+=n
        r={}
        for name in ('context','context_history'):
            m=fit[name];c=m['coef'];v=m['intercept']+np.dot(c[:8],x)
            if name=='context_history':v+=c[14]*(rate[0]-rate[1])
            interval=np.full((len(KS),2),v);full=v;allowance=1e-12
            for j in range(2):
                for k in range(2):
                    for i in range(6):
                        a=c[8+3*k+min(i,2)]*(.25 if i>=2 else 1)
                        if name=='context_history' and k==1 and i==0:a+=c[15]*rate[j]
                        a*=1 if j==0 else -1
                        full+=a*exact[j,k,i];v=bounds[j,k,i]
                        interval+=a*(v if a>=0 else v[:,::-1]);allowance+=1e-12*abs(a)
            truth=float(pred(m,exact_features[name]))
            assert abs(full-truth)<allowance
            # Original signed ranking applies a tie tolerance to a gap in row units.
            lo=(interval[:,0]-allowance)*e['length'];hi=(interval[:,1]+allowance)*e['length']
            assert np.all(lo<=truth*e['length']) and np.all(hi>=truth*e['length'])
            known=(lo>1e-12)|(hi< -1e-12)
            assert all(select(truth*e['length'],fb)==int(v>0) for v,z in zip(lo,known) if z)
            assert np.all(np.diff(known.astype(int))>=0)
            r[name]=dict(certified=known.tolist(),width=(hi-lo).tolist())
        # 32-bit squared norm and 16-bit highest omitted count per bin; packed pairs are 6 bytes.
        rows.append(dict(id=e['id'],methods=r,bytes_per_worker=(6*12+6*entry.mean(axis=0)).tolist()))
    methods={}
    for i,k in enumerate(KS):
        methods[str(k)]=dict(mean_payload_bytes_per_worker=float(np.mean([r['bytes_per_worker'][i] for r in rows])),
          methods={name:dict(certified=sum(r['methods'][name]['certified'][i] for r in rows),fraction=np.mean([r['methods'][name]['certified'][i] for r in rows]),
                       median_gap_interval_rows=float(np.median([r['methods'][name]['width'][i] for r in rows]))) for name in ('context','context_history')})
    keep(OUT/f'natural-lexical-bounds-{panel}.json',dict(protocol=digest(PROTO),routing=digest(SEAL),past=digest(p),repositories=len(es),summary=methods))
    print(panel,methods['8'],methods['32'])


if __name__=='__main__':
    for panel in ('146','96','256'):measure(panel)
