"""Isolate order information lost by every feature of the existing full-context metadata router."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from statistics import mean
import numpy as np
from tokenizers import Tokenizer
from analysis.kv_cache_residency import read,digest
from analysis.kv_chronological_history import TOKENIZER
from analysis.kv_history_report import paired
from analysis.kv_online_context_policy import fraction_features,cos
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint,private_rows
from analysis.kv_rag_transfer_eval import select, suffix
from pathlib import Path

PROTO=OUT/'coarse-order-intervention.md'
COHORT=OUT/'coarse-order-cohort.json'
LOCK=OUT/'coarse-order-choices.json'
RAW=PRIVATE/'coarse-order-inputs.json.gz'
LAYOUT='coarse-order'


def order(tokens,markers,bridge,regime,role):
    out=[]
    for j in range(4):
        q=tokens[512*j:512*j+512];start=8 if j==0 else 0
        bridge_at=2048-bridge
        pos=min(512,max(0,bridge_at-512*j));mark=pos>0 and bridge_at==(j*512+pos)
        end=(pos-8 if mark else pos)
        if pos==0:end=0
        before=(markers[role:]+markers[:role]) if start else []
        v=q[start:end]
        blocks=[v[i:i+32] for i in range(0,len(v)//32*32,32)]
        rest=v[len(blocks)*32:]
        if regime:blocks=blocks[::-1]
        if role>=2 and len(blocks)>=5:
            ix=1 if role in (2,3) else 3
            blocks[ix],blocks[ix+1]=blocks[ix+1],blocks[ix]
        middle=[t for b in blocks for t in b]+rest
        special=(markers[role:]+markers[:role]) if mark else []
        after=q[pos:] if pos<512 else []
        out+=before+middle+special+after
    assert len(out)==2048
    return out


def cohort():
    p=Path('../kv-shape-work/train-v1.1.json');c=read(p)['data'];tok=Tokenizer.from_file(str(TOKENIZER));rows=[];titles=[]
    for article in sorted(c,key=lambda r:fingerprint('coarse-order-articles-v1',r['title'])):
        tokens=[];q=None;start=None
        for para in article['paragraphs']:
            if start is None and len(tokens)>=2112 and para['qas']:
                q=tok.encode(para['qas'][0]['question'],add_special_tokens=False).ids;start=len(tokens)
            tokens+=tok.encode(para['context']+'\n\n',add_special_tokens=False).ids
            if start is not None and len(tokens)-start>=384:break
        if start is None or len(tokens)-start<384 or len(set(tokens[:64]))<8:continue
        article_id=fingerprint('controlled-order',article['title']);markers=list(dict.fromkeys(tokens[:64]))[:8];titles.append(article_id)
        anchor=(tok.encode('Please read the passage and answer the following question using its text. ',add_special_tokens=False).ids*4+q)[-32:]
        focal=tokens[start:start+384];assert len(anchor)==32
        for bridge in (128,512):
            def view(regime,role):
                return dict(tokens=order(tokens[:2048],markers,bridge,regime,role)+focal+anchor,start=2048)
            origins={'A':view(0,0),'B':view(1,1)}
            for previous in (0,1):
                uid=article_id+f'/{bridge}/{previous}'
                views={**origins,'A2':view(previous,2),'B2':view(previous,3)}
                out=[]
                for current in (0,1):
                    z=view(current,4);s={**views,'Z':z}
                    assert len({fingerprint(v['tokens']) for v in s.values()})==5
                    assert len({v['tokens'][0] for v in s.values()})==5
                    e=dict(id=uid+'/'+str(current),length=384,views=s)
                    d=fraction_features(e,[0.,0.]);assert np.max(np.abs(d['context']))<1e-10
                    assert {suffix(z['tokens'][:2048],v['tokens'][:2048]) for v in views.values()}=={min(bridge,512)}
                    for b in range(0,2048,512):
                        target=Counter(z['tokens'][b:b+512]);assert all(Counter(v['tokens'][b:b+512])==target for v in views.values())
                    out.append(z)
                rows.append(dict(id=uid,article=article_id,bridge=bridge,prior=previous,length=384,views=views,targets=out))
        if len(titles)==40:break
    assert len(set(titles))==40 and len(rows)==160
    atomic_json(RAW,rows)
    seal=dict(protocol=digest(PROTO),source=digest(p),tokenizer=digest(TOKENIZER),articles=titles,rows=len(rows),private=digest(RAW))
    atomic_json(COHORT,seal);print('article families',len(titles),'prior designs',len(rows))


def rows():
    c=read(COHORT);assert c['private']==digest(RAW);return private_rows(RAW)


def stage(phase):
    xs=[]
    for r in rows():
        if phase=='history':xs.append(dict(id=r['id'],length=384,views=r['views']))
        else:
            for i,z in enumerate(r['targets']):
                xs.append(dict(id=r['id']+'/'+str(i),length=384,views=dict(A=r['views']['A'],B=r['views']['B'],Z=z)))
    prepare_inputs(phase,xs,LAYOUT,None if phase=='history' else digest(LOCK))


def open_scores(phase):
    prefix=LAYOUT+'-device-'+phase;p=OUT/(prefix+'-scores.npz');rc=read(OUT/(prefix+'-accounting.json'))
    local=stage_dir(phase,LAYOUT)
    assert rc['scores_sha256']==digest(p) and rc['inputs']==digest(local/'checksums')
    payload=private_rows(local/'probe.json.gz')
    if phase=='reveal':assert payload['decision_sha256']==digest(LOCK)
    with np.load(p) as f:obs={k:f[k] for k in f.files}
    assert {r['id']+'/'+w for r in payload['cases'] for w in 'AB'}==set(obs)
    assert all(v.shape==(384,) and np.isfinite(v).all() for v in obs.values())
    return p,obs


@lru_cache(maxsize=512)
def bigrams(t):return tuple(zip(t,t[1:]))


def rankings(v,z):
    a=tuple(v['tokens'][:2048]);b=tuple(z['tokens'][:2048])
    exact=sum(x==y for x,y in zip(a,b,strict=True))/len(a)
    windows=mean(cos(a[i:i+32],b[i:i+32]) for i in range(0,2048,32))
    return exact,windows,cos(bigrams(a),bigrams(b))


def lock():
    p,obs=open_scores('history');cuts=read(OUT/'rag-fit-lock.json')['arms'];choices={n:[] for n in cuts}
    for r in rows():
        for i,z in enumerate(r['targets']):
            metadata=[rankings(r['views'][w],z) for w in 'AB']
            cheap={a:select(metadata[1][j]-metadata[0][j],0) for j,a in enumerate(('position','window32','bigram'))}
            uid=r['id']
            for tag,t in cuts.items():
                counts=[int(np.sum(obs[uid+'/'+w]>t['threshold'])) for w in 'AB']
                decisions=dict(full_context=0,carry=select(counts[0]-counts[1],0),**cheap)
                choices[tag].append(dict(id=uid+'/'+str(i),article=r['article'],bridge=r['bridge'],prior=r['prior'],current=i,
                                        past_counts=counts,cheap_scores=metadata,choices=decisions))
    res=dict(protocol=digest(PROTO),roster=digest(COHORT),history=digest(p),arms=choices)
    if LOCK.exists():assert read(LOCK)==res
    else:atomic_json(LOCK,res)


def report():
    l=read(LOCK);p,obs=open_scores('reveal');cuts=read(OUT/'rag-fit-lock.json')['arms'];groups={};break_even={}
    for t,rr in l['arms'].items():
        tau=cuts[t]['threshold'];by=defaultdict(lambda:defaultdict(list))
        for r in rr:
            counts=[int(np.sum(obs[r['id']+'/'+w]>tau)) for w in 'AB']
            metrics={a:counts[d] for a,d in r['choices'].items()};metrics['oracle']=min(counts)
            metrics['balanced_tie']=(counts[0]+counts[1])/2
            metrics['gap']=abs(counts[0]-counts[1]);metrics['positive']=int(counts[0]<counts[1]);metrics['negative']=int(counts[0]>counts[1])
            regime='stable' if r['current']==r['prior'] else 'switch'
            by[(r['bridge'],regime)][r['article']].append(metrics)
        for (b,n),families in by.items():
            assert len(families)==40 and all(len(z)==2 for z in families.values())
            arms={}
            for a in ('full_context','balanced_tie','carry','position','window32','bigram','oracle'):
                gains=[mean(z[a]-z['carry'] for z in ls) for ls in families.values()]
                regret=[mean(z[a]-z['oracle'] for z in ls) for ls in families.values()]
                arms[a]=dict(history_over=paired(gains),oracle_regret=paired(regret))
            groups[f'{t}/{b}/{n}']=dict(articles=40,targets=80,comparators=arms,
                 mean_actual_gap=mean(z['gap'] for ls in families.values() for z in ls))
        for b in (128,512):
            stable=groups[f'{t}/{b}/stable']['comparators']['full_context']['history_over']['mean']
            switch=groups[f'{t}/{b}/switch']['comparators']['full_context']['history_over']['mean']
            break_even[f'{t}/{b}']=(-switch/(stable-switch)) if stable>0>switch else None
    d=dict(lock=digest(LOCK),scores=digest(p),groups=groups,break_even_stability_against_original=break_even)
    atomic_json(OUT/'coarse-order-results.json',d)
    for name,v in groups.items():
        if name.startswith('development_median'):print(name,{k:r['history_over']['mean'] for k,r in v['comparators'].items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cohort','history','lock','reveal','report']);m=p.parse_args().mode
    if m in ('history','reveal'):stage(m)
    else:{'cohort':cohort,'lock':lock,'report':report}[m]()
