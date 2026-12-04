"""Lock choices on wrapped QA prompts and join them to previously measured H100 answers."""
import argparse
import gzip
import json
from statistics import mean

import numpy as np
from scipy.special import expit
from scipy.stats import beta

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, fingerprint
from analysis.kv_rag_attention_transport import independent, ratios
from analysis.kv_rag_row_history import metadata_rows, logit_fit
from analysis.kv_rag_transfer_eval import cases, fit_model, meta, pred, select


PROTOCOL = OUT/'wrapped-quality-policy-protocol.md'
LOCK = OUT/'wrapped-quality-policy-lock.json'


def data():
    dev=cases()+independent()
    roster=read(OUT/'quality-roster.json')['rows']
    by_id={e['id']:e for e in dev}
    test=[]
    for shard in range(2):
        path=PRIVATE/f'quality-{shard}'/'probe.json.gz'
        with gzip.open(path,'rt') as f:
            payload=json.load(f)
        for measured in payload['families']:
            key=measured['id']
            meta_record=next(r for r in roster if r['id']==key)
            sample=by_id[key]
            # Use only tokens and offsets from the private input. Drop answer annotations.
            views=measured['views']
            assert set(views)==set('ABZ')
            assert all(fingerprint(views[w])==meta_record['role_inputs'][w] for w in 'ABZ')
            a=views['A']
            lead_len=a['start']-sample['views']['A']['start']
            prefix=a['tokens'][:lead_len]
            assert lead_len>0
            for w in 'ABZ':
                old=sample['views'][w]
                assert views[w]['start']==len(prefix)+old['start']
                assert views[w]['tokens'][:len(prefix)+len(old['tokens'])]==prefix+old['tokens']
                if w in 'AB':assert len(views[w]['tokens'])==len(prefix)+len(old['tokens'])
            expanded=views.copy()
            for w in ('A2','B2'):
                old=sample['views'][w]
                expanded[w]=dict(tokens=prefix+old['tokens'],start=len(prefix)+old['start'])
            p=views['Z']['start'];n=sample['length']
            assert all(v['tokens'][v['start']:v['start']+n]==views['Z']['tokens'][p:p+n] for v in expanded.values())
            test.append({**sample,'views':expanded})
    held={e['id'] for e in test}
    train=[e for e in dev if e['id'] not in held]
    assert len(train)==48 and len(test)==len(held)==16
    for field in ('id','article_sha256','session_sha256','passage'):
        assert {e[field] for e in train}.isdisjoint(e[field] for e in test)
    return train,test


def signed_input(e):
    metadata=np.column_stack((meta(e),np.log(ratios(e))))
    return metadata[0]-metadata[1],int(metadata[0,0]<metadata[1,0])


def freeze():
    train,test=data()
    truth={}
    sources={}
    ids={r['id'] for r in train}
    for name in ('rag','transport'):
        path=OUT/(name+'-device-reveal-scores.npz')
        sources[path.name]=digest(path)
        with np.load(path) as arrays:
            for key in arrays.files:
                if key.split('/')[0] in ids:
                    truth[key]=arrays[key]
    assert len(truth)==len(train)*2
    result={}
    thresholds=read(OUT/'rag-fit-lock.json')['arms']
    for name,param in thresholds.items():
        tau=param['threshold']
        features=[];labels=[];weights=[];signed_labels=[]
        for e in train:
            flags=[truth[e['id']+'/'+w]>tau for w in 'AB']
            signed_labels.append(flags[0].mean()-flags[1].mean())
            for w,y in zip('AB',flags,strict=True):
                features.append(metadata_rows(e,w));labels.append(y);weights.append(np.full(len(y),1./len(y)))
        signed=fit_model([signed_input(e)[0] for e in train],signed_labels,False)
        row=logit_fit(np.concatenate(features),np.concatenate(labels),np.concatenate(weights))
        picks=[]
        for e in test:
            x,fallback=signed_input(e)
            gap=float(pred(signed,x))*e['length']
            sums=[float(expit(pred(row,metadata_rows(e,w))).sum()) for w in 'AB']
            gaps=dict(signed_metadata=gap,row_metadata=sums[0]-sums[1])
            picks.append(dict(id=e['id'],wrapped={w:fingerprint(v) for w,v in e['views'].items()},
                              gaps=gaps,choices={a:select(value,fallback) for a,value in gaps.items()}))
        result[name]=dict(threshold=tau,signed_fit=signed,row_fit=row,rows=picks)
    return dict(protocol=digest(PROTOCOL),quality_roster=digest(OUT/'quality-roster.json'),sources=sources,
                training_article_ids=[e['article_sha256'] for e in train],arms=result)


def report():
    lock=read(LOCK)
    assert lock['protocol']==digest(PROTOCOL)
    answers={};sources={}
    for i in range(2):
        f=OUT/f'quality-{i}-answers.json';sources[f.name]=digest(f)
        answers.update({r['id']:r for r in read(f)['rows']})
    out={}
    for threshold,c in lock['arms'].items():
        assert {r['id'] for r in c['rows']}==set(answers)
        out[threshold]={}
        for policy in ('signed_metadata','row_metadata'):
            selected=[]
            for r in c['rows']:
                actual=answers[r['id']]
                worker='AB'[r['choices'][policy]]
                choice=actual['arms'][worker+'/'+threshold]
                selected.append(dict(id=r['id'],worker=worker,sequence_agreement=choice['same_tokens'],
                                     selected_em=choice['em'],selected_f1=choice['f1'],dense_f1=actual['dense']['f1'],
                                     repairs=actual['eligible']-choice['reused']))
            delta=np.array([r['selected_f1']-r['dense_f1'] for r in selected])
            n=len(delta); losses=int(sum(delta<0))
            upper=1. if losses==n else float(beta.ppf(.95,losses+1,n-losses))
            draws=np.random.default_rng(43113).choice(delta,size=(20000,n)).mean(1)
            out[threshold][policy]=dict(families=n,exact_matches=sum(r['selected_em'] for r in selected),
                mean_f1=mean(r['selected_f1'] for r in selected), mean_repairs=mean(r['repairs'] for r in selected),
                sequences_equal=sum(r['sequence_agreement'] for r in selected),mean_f1_difference=float(delta.mean()),
                one_sided_bootstrap_lower=float(np.quantile(draws,.05)),loss_articles=losses,
                exact_loss_probability_upper=upper,conservative_f1_difference_lower=-upper,rows=selected)
    return dict(lock=digest(LOCK),measured_answers=sources,results=out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('freeze','report'))
    if parser.parse_args().phase=='freeze':
        d=freeze();atomic_json(LOCK,d);print('16 held-out policy choices locked per arm and threshold')
    else:
        d=report();atomic_json(OUT/'wrapped-quality-policy-results.json',d)
        for t,policies in d['results'].items():
            for arm,r in policies.items():
                print(t,arm,r['exact_matches'],r['mean_f1_difference'],r['one_sided_bootstrap_lower'],r['mean_repairs'])
