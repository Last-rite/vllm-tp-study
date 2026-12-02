"""Freeze causal topic-intervention policies before revealing any current hardware outcomes."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.special import expit

from analysis.kv_cache_residency import digest,read
from analysis.kv_e1_probe import SHARD,SHARD_SHA
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows
from analysis.kv_rag_row_history import row_features
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_topic_inputs import COHORT,ROOT
from analysis.kv_wrapped_quality_policy import signed_input


SEAL=OUT/'topic-choice-lock.json'


def load_tasks(name):
    file=ROOT/(name+'.json.gz');assert digest(file)==read(COHORT)['stages'][name]
    return private_rows(file)


def stage(kind):
    rows=load_tasks(kind)
    for r in rows:assert set(r['views'])==({'A','A2','B','B2'} if kind=='history' else {'A','B','Z'})
    prepare_inputs(kind,rows,'topic',None if kind=='history' else digest(SEAL))


def verified(stage):
    p=OUT/f'topic-device-{stage}-scores.npz';acct=read(OUT/f'topic-device-{stage}-accounting.json')
    root=stage_dir(stage,'topic')
    assert acct['scores_sha256']==digest(p) and acct['inputs']==digest(root/'checksums')
    data=private_rows(root/'probe.json.gz');assert data['cases']==load_tasks(stage)
    if stage=='reveal':assert data['decision_sha256']==digest(SEAL)
    return p,acct['job']


def context_comparators(tasks,source):
    import torch
    torch.set_num_threads(1)
    path=Path('../kv-e1-inputs')/SHARD;assert digest(path)==SHARD_SHA
    assert digest(ROOT/'idf.npy')==source['stages']['idf']
    idf=np.load(ROOT/'idf.npy')
    def early(view):return tuple(view['tokens'][:view['start']])
    terms=sorted({token for e in tasks for v in e['views'].values() for token in early(v)})
    index={v:i for i,v in enumerate(terms)}
    with safe_open(path,framework='pt',device='cpu') as f:
        embeddings=f.get_tensor('model.embed_tokens.weight')[torch.tensor(terms)].float().numpy()
    embeddings/=np.linalg.norm(embeddings,axis=1,keepdims=True)
    @lru_cache(maxsize=None)
    def encode(t):
        counts=Counter(t);ids=np.fromiter(counts,dtype=int)
        w=np.array([counts[i] for i in ids])*idf[ids]
        x=w/np.linalg.norm(w)
        vect=embeddings[[index[i] for i in ids]].T@w.astype(np.float32)
        return dict(zip(ids,x)),vect/np.linalg.norm(vect)
    def similarity(z,v):
        x,a=encode(early(z));y,b=encode(early(v))
        return [float(sum(value*y.get(k,0.) for k,value in x.items())),float(a@b)]
    out={}
    for task in tasks:
        views=task['views'];sims={role:similarity(views['Z'],views[role]) for role in ('A','B','A2','B2')}
        vals={arm:select(sims['B'][j]-sims['A'][j],0) for j,arm in enumerate(('lexical','embedding'))}
        out[task['id']]=dict(cosines=sims,choices=vals,
             consult_carry=bool((sims['A2'][0]+sims['B2'][0])>(sims['A'][0]+sims['B'][0])))
    return out


def lock_choices():
    source=read(COHORT);tasks=load_tasks('tasks');history,job=verified('history')
    trained=read(OUT/'row-history-lock.json');baselines=context_comparators(tasks,source)
    assert all(set(r)=={'id','length','views'} for r in tasks)
    arms={}
    with np.load(history) as f:
        for t,model in trained['arms'].items():
            results=[];tau=model['threshold']
            for r,identity in zip(tasks,source['rows'],strict=True):
                assert r['id']==identity['id']
                # This lookup resolves only the immutable earlier observation. No topic identity enters scoring.
                hist=identity['history'];base=baselines[r['id']]
                x,fallback=signed_input(r);gaps={'signed_metadata':float(pred(model['signed_metadata'],x))*r['length']}
                scores={};counts=[];vectors=[]
                for w in 'AB':
                    prior=f[hist+'/'+w]
                    assert prior.shape==(r['length'],3) and np.isfinite(prior).all()
                    features=row_features(r,w,prior,trained['scales'],tau);vectors.append(features['row_metadata'])
                    counts.append(int((prior[:,0]>tau).sum()))
                    scores[w]={k:float(expit(pred(model['models'][k],features[k])).sum()) for k in ('row_metadata','mse','l1')}
                assert np.array_equal(vectors[0],vectors[1]) and np.all(x==0)
                gaps.update({k:scores['A'][k]-scores['B'][k] for k in scores['A']})
                gaps['carry']=counts[0]-counts[1]
                picks={k:select(v,fallback) for k,v in gaps.items()};picks.update(base['choices'])
                picks['conditional']=picks['carry'] if base['consult_carry'] else picks['lexical']
                results.append(dict(id=r['id'],history=hist,gaps=gaps,choices=picks,cosines=base['cosines'],
                                    consult_carry=base['consult_carry'],previous_failures=counts))
            arms[t]=results
    output=dict(protocol=digest(OUT/'topic-continuity-protocol.md'),cohort=digest(COHORT),fit=digest(OUT/'row-history-lock.json'),
                actual_prior=digest(history),prior_job=job,embeddings=SHARD_SHA,arms=arms)
    if SEAL.exists():assert read(SEAL)==output
    else:atomic_json(SEAL,output)
    print('locked',len(tasks),'requests',len(baselines),'global comparisons',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('history','reveal','lock'));a=p.parse_args()
    lock_choices() if a.action=='lock' else stage(a.action)
