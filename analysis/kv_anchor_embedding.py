"""Screen a dispatch-visible embedding proxy against isolated H100 attention changes."""
from collections import Counter
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.stats import rankdata
from safetensors import safe_open
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_rag_transfer_eval import cases
from analysis.kv_e1_probe import SHARD,SHARD_SHA


def correlation(a,b):
    x=rankdata(a);y=rankdata(b);x-=x.mean();y-=y.mean()
    n=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/n) if n else 0.


def load_embeddings(articles):
    import torch
    tok=set()
    for e in articles:
        for key in ('Z','A2','B2'):
            v=e['views'][key];tok.update(v['tokens'][-32:])
        z=e['views']['Z'];tok.update(z['tokens'][z['start']:z['start']+e['length']])
    path=Path('../kv-e1-inputs')/SHARD;assert digest(path)==SHARD_SHA
    ids=sorted(tok)
    with safe_open(path,framework='pt',device='cpu') as w:
        vectors=w.get_tensor('model.embed_tokens.weight')[torch.tensor(ids)].float().numpy()
    lengths=np.linalg.norm(vectors,axis=1,keepdims=True);assert np.all(lengths>0)
    vectors/=lengths
    return {k:v for k,v in zip(ids,vectors,strict=True)}


def proxies(e,w,vec):
    prior=e['views'][w+'2'];z=e['views']['Z'];n=e['length'];row=z['tokens'][z['start']:z['start']+n]
    assert row==prior['tokens'][prior['start']:prior['start']+n]
    then,now=prior['tokens'][-32:],z['tokens'][-32:];assert len(now)==len(then)==32
    change=np.mean([vec[i] for i in now],axis=0)-np.mean([vec[i] for i in then],axis=0)
    aa,bb=Counter(now),Counter(then);ids=np.arange(n)
    distance=lambda v:len(v['tokens'])-16.5-v['start']-ids
    return dict(embedding=np.stack([vec[i] for i in row])@change,
                lexical=np.array([(aa[t]-bb[t])/32 for t in row]),geometry=np.log(distance(prior)/distance(z)))


def run():
    import torch
    torch.set_num_threads(1);path=OUT/'factor-device-history-scores.npz';assert digest(path)==read(OUT/'factor-device-history-accounting.json')['scores_sha256']
    with np.load(path) as f:
        held={k.split('/')[0] for k in f.files if k.endswith('/A/pp')};articles=[e for e in cases() if e['id'] in held]
        assert len(articles)==len(held)==16;vec=load_embeddings(articles);rows=[]
        for e in articles:
            out={};k=e['id'];flat=Counter()
            for w in 'AB':
                g=proxies(e,w,vec);y=np.log((f[k+'/'+w+'/pt'].astype(float)+1e-12)/(f[k+'/'+w+'/pp'].astype(float)+1e-12))
                out[w]={a:correlation(x,y) for a,x in g.items()};flat.update({a:np.ptp(x)==0 for a,x in g.items()})
            rows.append(dict(id=k,workers=out,constant={k:int(v) for k,v in flat.items()},mean_spearman={s:mean(out[w][s] for w in 'AB') for s in g}))
    summary={a:paired([r['mean_spearman'][a] for r in rows]) for a in g}
    differences={a:paired([r['mean_spearman']['embedding']-r['mean_spearman'][a] for r in rows]) for a in ('lexical','geometry')}
    passes=all(x['family_bootstrap_95'][0]>0 for x in (summary['embedding'],*differences.values()))
    return dict(protocol=digest(OUT/'anchor-embedding-protocol.md'),pinned_shard=SHARD_SHA,hardware_vectors=digest(path),
                families=len(rows),unique_embedded_tokens=len(vec),summary=summary,paired_vs=differences,passes_screen=passes,rows=rows)


if __name__=='__main__':
    d=run();atomic_json(OUT/'anchor-embedding-results.json',d);print(d['summary'],d['paired_vs'],d['passes_screen'])
