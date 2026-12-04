"""Matched byte-budget lexical sketches versus sketches with a stored verifier count."""
import argparse
from functools import lru_cache
import numpy as np
from tokenizers import Tokenizer
from analysis.kv_cache_residency import digest,read
from analysis.kv_chronological_history import TOKENIZER
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import keep,observations as ext_obs
from analysis.kv_long_agent_policy import roster,verified
from analysis.kv_overnight_screen import OUT,fingerprint
from analysis.kv_rag_transfer_eval import fit_model,pred,select
from analysis.kv_selective_work import inputs,TAU
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'summary-budget-protocol.md'
FIT=OUT/'tool-summary-budget-fit.json'
SEEDS=(318713,552125,899061)
BUDGETS=(32,128,512)
ARMS=('full_budget','equal_sketch','with_history')


def widths(budget,history):
    bits=(budget-2*int(history))*8
    q,r=divmod(bits,12)
    return np.array([q+int(i<r) for i in range(12)]).reshape(2,6)


class Projector:
    def __init__(self,seed):
        size=Tokenizer.from_file(str(TOKENIZER)).get_vocab_size(with_added_tokens=True)
        dim=int(widths(max(BUDGETS),False).max())
        self.signs=np.random.default_rng(seed).integers(0,2,(size,dim),dtype=np.int8)*2-1
    @lru_cache(maxsize=192)
    def signature(self,tokens):
        a=np.asarray(tokens,dtype=np.int32);n=len(a)
        quarters=[self.signs[a[n*i//4:n*(i+1)//4]].sum(axis=0,dtype=np.int32) for i in range(4)]
        full=sum(quarters);tail=self.signs[a[-512:]].sum(axis=0,dtype=np.int32)
        return np.array([full,tail,*quarters])>=0


def all_features(e,obs,projector):
    early={w:tuple(v['tokens'][:v['start']]) for w,v in e['views'].items()};target=projector.signature(early['Z'])
    distances={w:np.cumsum(target!=projector.signature(early[w]),axis=1) for w in ('A','B','A2','B2')}
    def cosine(w,shape):
        dist=distances[w][np.arange(6),shape-1]/shape
        return np.cos(np.pi*dist)
    x,fb=signed_input(e)
    counts=[int(np.sum(obs[e['id']+'/'+w][:,0]>TAU)) for w in 'AB']
    assert max(counts)<65536 and min(counts)>=0
    rate=np.array(counts)/e['length'];out={}
    for b in BUDGETS:
        for arm in ARMS:
            add=arm=='with_history';sizes=widths(b,arm!='full_budget')
            assert sizes.sum()+(16 if add else 0)<=8*b
            sides=[];past=[]
            for w in 'AB':
                aa=cosine(w,sizes[0]);hh=cosine(w+'2',sizes[1]);past.append(hh[0])
                sides.append([aa[0],aa[1],aa[2:].mean(),hh[0],hh[1],hh[2:].mean()])
            q=np.r_[x,np.array(sides[0])-sides[1]]
            if add:q=np.r_[q,rate[0]-rate[1],rate[0]*past[0]-rate[1]*past[1]]
            out[str(b)+'/'+arm]=q
    return out,fb


def fit():
    dev,_=roster();p=verified('history')
    with np.load(p) as f:h={k:f[k] for k in f.files}
    y=[]
    for e in dev:
        rates=[(h[e['id']+'/dev-truth/'+w][:,0]>TAU).mean() for w in 'AB'];y.append(rates[0]-rates[1])
    models={}
    for seed in SEEDS:
        proj=Projector(seed);rows=[all_features(e,h,proj)[0] for e in dev]
        for tag in rows[0]:
            models[str(seed)+'/'+tag]=fit_model([r[tag] for r in rows],y,False)
        proj.signature.cache_clear()
    keep(FIT,dict(protocol=digest(PROTO),training_ids=fingerprint([e['id'] for e in dev]),past=digest(p),threshold=TAU,models=models))


def lock(panel):
    es,p,obs=inputs(panel);model=read(FIT);rows={e['id']:{} for e in es}
    for seed in SEEDS:
        proj=Projector(seed)
        for e in es:
            features,fb=all_features(e,obs,proj)
            for label,x in features.items():
                k=str(seed)+'/'+label;rows[e['id']][k]=select(float(pred(model['models'][k],x)),fb)
        proj.signature.cache_clear()
    keep(OUT/f'tool-summary-budget-{panel}-lock.json',dict(training=digest(FIT),prior=digest(p),rows=rows))


def report(panel):
    path=OUT/f'tool-summary-budget-{panel}-lock.json';lock=read(path);es,_,_=inputs(panel)
    if panel=='primary':
        t=verified('reveal')
        with np.load(t) as f:obs={k:f[k] for k in f.files}
    else:t,obs=ext_obs('reveal')
    rows=[]
    for e in es:
        yy=[int(np.sum(obs[e['id']+'/'+w]>TAU)) for w in 'AB']
        choices=lock['rows'][e['id']]
        rows.append(dict(id=e['id'],costs={a:yy[i] for a,i in choices.items()},choices=choices,oracle=min(yy)))
    stats={}
    for seed in SEEDS:
        for b in BUDGETS:
            key=f'{seed}/{b}/';h=key+'with_history';comp={}
            for a in ('full_budget','equal_sketch'):
                k=key+a;delta=[r['costs'][k]-r['costs'][h] for r in rows]
                comp[a]=dict(history_over=paired(delta),mean_metadata_rows=np.mean([r['costs'][k] for r in rows]),
                       changes=sum(r['choices'][k]!=r['choices'][h] for r in rows),wins=sum(v>0 for v in delta),losses=sum(v<0 for v in delta),
                       oracle_headroom=paired([r['costs'][k]-r['oracle'] for r in rows]))
            stats[key[:-1]]=dict(mean_history_rows=np.mean([r['costs'][h] for r in rows]),comparators=comp)
    keep(OUT/f'tool-summary-budget-{panel}.json',dict(lock=digest(path),current=digest(t),repositories=len(es),results=stats))
    for b in BUDGETS:
        print(panel,b,stats[f'{SEEDS[0]}/{b}']['comparators']['full_budget']['history_over'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','lock','report']);p.add_argument('panel',nargs='?',choices=['primary','external']);a=p.parse_args()
    if a.mode=='fit':fit()
    elif a.mode=='lock':lock(a.panel)
    else:report(a.panel)
