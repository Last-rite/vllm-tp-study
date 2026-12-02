"""Retrospective identification of routed QA from paired physical answers and causal local histories."""
import argparse
from datetime import datetime
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import beta

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, fingerprint
from analysis.kv_rag_row_history import logit_fit, row_features
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_wrapped_quality_policy import data, signed_input
from harness.kv_long_dispatch import prepare_worker,score

ROOT=OUT/'identified-quality'
PRIVATE_INPUT=PRIVATE/'quality-identification.json.gz'
PROTOCOL=OUT/'quality-identification-protocol.md'
ARMS=('mse','l1')
ORDER=('development_median','fixed')


def answers():
    return [r for i in range(2) for r in read(OUT/f'quality-{i}-answers.json')['rows']]


def prepare():
    train,test=data()
    pairs=answers()
    needed={t:[r['id'] for r in pairs if r['arms']['A/'+t]['f1']!=r['arms']['B/'+t]['f1']] for t in ORDER}
    ordered=list(dict.fromkeys(key for t in ORDER for key in needed[t]))
    assert len(ordered)<=2 and set(ordered)<={e['id'] for e in test}
    pool={e['id']:e for e in test}
    tasks=[{k:pool[ident][k] for k in ('id','length','views')} for ident in ordered]
    ROOT.mkdir(parents=True,exist_ok=True)
    atomic_json(PRIVATE_INPUT,tasks)
    locks={};lookups={}
    for name in ('rag','transport'):
        with np.load(OUT/f'{name}-device-reveal-scores.npz') as raw:
            for e in train:
                for w in 'AB':
                    key=e['id']+'/'+w
                    if key in raw:lookups[key]=raw[key]
    inputs=OUT/'row-history-device-history-scores.npz'
    with np.load(inputs) as raw:
        prior={e['id']+'/'+w:raw[e['id']+'/'+w] for e in train for w in 'AB'}
    assert set(prior)==set(lookups) and len(prior)==96
    values=np.concatenate(list(prior.values()))
    scale=[float(np.median(dim[dim>0])) for dim in values[:,1:].T]
    visible=read(OUT/'wrapped-quality-policy-lock.json')
    for t in ORDER:
        tau=visible['arms'][t]['threshold'];xx={a:[] for a in ARMS};yy=[];weights=[]
        for e in train:
            for w in 'AB':
                key=e['id']+'/'+w
                x=row_features(e,w,prior[key],scale,tau)
                for a in ARMS:xx[a].append(x[a])
                yy.append(lookups[key]>tau);weights.append(np.full(e['length'],1/e['length']))
        models={a:logit_fit(np.concatenate(xx[a]),np.concatenate(yy),np.concatenate(weights)) for a in ARMS}
        locks[t]=dict(threshold=tau,models=models,needed=needed[t])
    seal=dict(protocol=digest(PROTOCOL),private_input=digest(PRIVATE_INPUT),prior_training=digest(inputs),
              training_ids=visible['training_article_ids'],training_sources=visible['sources'],
              rows=[dict(id=e['id'],length=e['length'],views={w:fingerprint(v) for w,v in e['views'].items()}) for e in tasks],
              scales=scale,thresholds=locks)
    atomic_json(ROOT/'fit.json',seal)
    return seal


def seal_decisions(e,raw,seal):
    n=e['length'];v=e['views'];result={}
    for name,method in seal['thresholds'].items():
        tau=method['threshold'];opt={}
        for idx,arm in enumerate(ARMS):
            model=method['models'][arm]
            counts=[float(expit(pred(model,row_features(e,w,raw[w],seal['scales'],tau)[arm])).sum()) for w in 'AB']
            gap=counts[0]-counts[1];pick=select(gap,signed_input(e)[1])
            # The compact dispatch function uses the same equation for either drift column.
            transformed=[np.column_stack((raw[w][:,0],raw[w][:,idx+1],raw[w][:,idx+1])) for w in 'AB']
            records=[prepare_worker(v[w],v[w+'2'],arr,seal['scales'][idx],tau) for w,arr in zip('AB',transformed,strict=True)]
            deployed,deployed_gap=score('mse',dict(v['Z'],length=n),records,
                                        dict(row_coef=np.asarray(model['coef']),row_intercept=model['intercept']))
            assert deployed==pick and abs(deployed_gap-gap)<.001,(deployed_gap,gap)
            opt[arm]=dict(worker=pick,gap=gap,sums=counts)
        result[name]=opt
    return result


def measure_histories(deadline,threads):
    # The worker input contains tokens and offsets only. Its targets are past requests on each donor.
    import torch
    from analysis.kv_cpu_question_probe import Chunked, save_arrays
    from analysis.kv_e1_probe import Probe,measure
    seal=read(ROOT/'fit.json')
    assert digest(PRIVATE_INPUT)==seal['private_input']
    with gzip.open(PRIVATE_INPUT,'rt') as f:tasks=json.load(f)
    torch.set_num_threads(threads)
    runner=Chunked(Probe(Path('../kv-e1-inputs')),deadline,chunk=256)
    for case,e in enumerate(tasks):
        n=e['length'];v=e['views'];folder=ROOT/f'case-{case:02d}';folder.mkdir(exist_ok=True)
        assert set(e)=={'id','length','views'} and all(set(x)=={'start','tokens'} for x in v.values())
        assert {w:fingerprint(x) for w,x in v.items()}==seal['rows'][case]['views']
        raw={};hashes={}
        for w in 'AB':
            path=folder/(w+'.npz')
            if not path.exists():
                origin=v[w];cache,reference=runner.prefix(origin,origin['start']+n,n);del cache
                h=v[w+'2'];cache,val=runner.prefix(h,len(h['tokens'])-32,n)
                att,err=runner.anchors(cache,h['start'],n,h['tokens'][-32:],val);assert err==0
                scores=measure(val,reference,att)
                assert scores.shape==(n,3) and np.isfinite(scores).all()
                save_arrays(path,{'scores':scores});del cache,val,att,reference
                print(datetime.now().isoformat(timespec='seconds'),case,w,'wrapped history complete',flush=True)
            with np.load(path) as file:raw[w]=file['scores']
            hashes[w]=digest(path)
        decision=dict(id=e['id'],fit=digest(ROOT/'fit.json'),prior=hashes,arms=seal_decisions(e,raw,seal))
        atomic_json(folder/'decision.json',decision)
        print(datetime.now().isoformat(timespec='seconds'),case,'choice locked',flush=True)


def report(cutoff=None,write=True):
    seal=read(ROOT/'fit.json');choices={}
    for p in sorted(ROOT.glob('case-*/decision.json')):
        if cutoff is not None and p.stat().st_mtime>cutoff:continue
        d=read(p);assert d['fit']==digest(ROOT/'fit.json')
        assert all(digest(p.parent/(w+'.npz'))==d['prior'][w] for w in 'AB')
        choices[d['id']]=d
    all_rows=answers();out={}
    for t in ORDER:
        out[t]={}
        for arm in ARMS:
            endpoints=[];em=[];sequences=[];unknown=[];paired=[]
            for article in all_rows:
                ident=article['id']
                sides=[article['arms'][w+'/'+t] for w in 'AB']
                if ident in choices:sides=[sides[choices[ident]['arms'][t][arm]['worker']]]
                scores=[r['f1'] for r in sides]
                if min(scores)!=max(scores):unknown.append(ident)
                endpoints.append([min(scores),max(scores)])
                paired.append(np.asarray(endpoints[-1])-article['dense']['f1'])
                vals=[r['em'] for r in sides];em.append([min(vals),max(vals)])
                vals=[r['same_tokens'] for r in sides];sequences.append([min(vals),max(vals)])
            p=np.asarray(paired);n=len(p)
            row=dict(families=n,unknown_f1=unknown,choice_independent_f1=n-len(seal['thresholds'][t]['needed']),
                     mean_f1_bounds=np.mean(endpoints,axis=0).tolist(), mean_f1_difference_bounds=p.mean(axis=0).tolist(),
                     exact_match_count_bounds=np.sum(em,axis=0).astype(int).tolist(),
                     dense_sequence_agreement_bounds=np.sum(sequences,axis=0).astype(int).tolist())
            if not unknown:
                delta=p[:,0];assert np.array_equal(delta,p[:,1])
                losses=int((delta<0).sum())
                row.update(loss_count=losses,one_sided_bootstrap_lower=float(np.quantile(
                        np.random.default_rng(43113).choice(delta,(20000,n)).mean(axis=1),.05)),
                        exact_any_loss_probability_upper=1. if losses==n else float(beta.ppf(.95,losses+1,n-losses)))
            out[t][arm]=row
    result=dict(sources=[digest(OUT/f'quality-{i}-answers.json') for i in range(2)],
                fit=digest(ROOT/'fit.json'),decisions={k:v['arms'] for k,v in choices.items()},results=out)
    if write:atomic_json(ROOT/'report.json',result)
    return result


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__);args.add_argument('stage',choices=('prepare','measure','report'))
    args.add_argument('--threads',type=int,default=2);args.add_argument('--deadline',default='2026-12-03T08:00:31+08:00')
    a=args.parse_args()
    if a.stage=='prepare':print('fit ready for',len(prepare()['rows']),'quality-sensitive articles')
    elif a.stage=='report':print(report()['results']['development_median']['mse'])
    else:
        try:measure_histories(datetime.fromisoformat(a.deadline).timestamp(),a.threads)
        except TimeoutError:print('CPU research window ended',flush=True)
