"""Fit the two-span prediction rules, validate them locally and lock real history-based choices."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import digest, read
from analysis.kv_history_report import paired
from analysis.kv_overnight_device import prepare_inputs, stage_dir
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json
from analysis.kv_rag_attention_transport import independent
from analysis.kv_rag_row_history import logit_fit, row_features
from analysis.kv_rag_transfer_eval import cases, fit_model, pred, select
from analysis.kv_wrapped_quality_policy import signed_input


COHORT=OUT/'multi-passage-cohort.json'
FIT=OUT/'multi-passage-fit.json'
CHOICES=OUT/'multi-passage-choice-lock.json'
TRIAL=PRIVATE/'multi-passage'
MODELS=('row_metadata','l1','mse')


def open_inputs():
    cohort=read(COHORT)
    path=TRIAL/'tasks.json.gz'
    assert cohort['private']['tasks']==digest(path)
    with gzip.open(path,'rt') as f:tasks=json.load(f)
    assert [r['id'] for r in tasks]==[r['id'] for r in cohort['rows']]
    return cohort,tasks


def fit():
    cohort,_=open_inputs()
    return fit_cohort(cohort,COHORT)


def fit_cohort(cohort,manifest):
    train=[e for e in cases()+independent() if e['id'] in cohort['train_ids']]
    assert [e['id'] for e in train]==cohort['train_ids']
    test_passages={s['passage'] for r in cohort['rows'] for s in r['spans']}
    test_sessions={r['session'] for r in cohort['rows']}
    assert all(r['passage'] not in test_passages and r['session_sha256'] not in test_sessions for r in train)
    ids=[e['id']+'/'+w for e in train for w in 'AB']
    src=OUT/'row-history-device-history-scores.npz'
    with np.load(src) as data:hist={k:data[k] for k in ids}
    truth={};sources={src.name:digest(src)}
    for stem in ('rag','transport'):
        src=OUT/(stem+'-device-reveal-scores.npz');sources[src.name]=digest(src)
        with np.load(src) as data:truth.update({k:data[k] for k in ids if k in data})
    assert set(truth)==set(hist)
    values=np.concatenate(list(hist.values()));scales=[float(np.median(x[x>0])) for x in values[:,1:].T]
    programs={}
    for t,r in read(OUT/'rag-fit-lock.json')['arms'].items():
        tau=r['threshold'];features={m:[] for m in MODELS};labels=[];weights=[];gaps=[]
        for e in train:
            rates=[]
            for w in 'AB':
                k=e['id']+'/'+w
                row=row_features(e,w,hist[k],scales,tau);y=truth[k]>tau;rates.append(y.mean())
                for m in MODELS:features[m].append(row[m])
                labels.append(y);weights.append(np.full(e['length'],1./e['length']))
            gaps.append(rates[0]-rates[1])
        models={m:logit_fit(np.concatenate(features[m]),np.concatenate(labels),np.concatenate(weights)) for m in MODELS}
        models['signed_metadata']=fit_model([signed_input(e)[0] for e in train],gaps,False)
        programs[t]=dict(models=models,tau=tau)
    return dict(cohort=digest(manifest),train_ids=cohort['train_ids'],sources=sources,scales=scales,operating_points=programs)


def choose(measurements):
    """Each item is one disjoint span's predicted A-minus-B repair gap in rows."""
    if len(measurements)!=2 or len({r['id'] for r in measurements})!=2:
        raise ValueError('expected two different spans')
    longer=sorted(measurements,key=lambda r:(-r['length'],r['id']))[0]
    fallback=int(sum(r['source_suffix_a_minus_b'] for r in measurements)<0)
    gaps={m:sum(r['gap'][m] for r in measurements) for m in ('signed_metadata',*MODELS)}
    choices={m:select(value,fallback) for m,value in gaps.items()}
    for arm in ('signed_metadata','mse'):
        choices['largest_'+arm]=select(longer['gap'][arm],int(longer['source_suffix_a_minus_b']<0))
    return dict(gaps=gaps,choices=choices)


def lock(tasks,arrays,program):
    expected={s['id']+'/'+w for r in tasks for s in r['spans'] for w in 'AB'}
    if set(arrays)!=expected:raise ValueError('incomplete or unexpected history vectors')
    result={}
    for threshold,cfg in program['operating_points'].items():
        models=cfg['models'];rows=[]
        for req in tasks:
            measurements=[]
            for s in req['spans']:
                x,_=signed_input(s);n=s['length']
                gaps={'signed_metadata':float(pred(models['signed_metadata'],x))*n}
                counts={}
                for w in 'AB':
                    raw=arrays[s['id']+'/'+w]
                    if raw.shape!=(n,3) or not np.all(np.isfinite(raw)):raise ValueError('invalid historical scores')
                    z=row_features(s,w,raw,program['scales'],cfg['tau'])
                    counts[w]={m:float(expit(pred(models[m],z[m])).sum()) for m in MODELS}
                gaps.update({m:counts['A'][m]-counts['B'][m] for m in MODELS})
                measurements.append(dict(id=s['id'],length=n,gap=gaps,source_suffix_a_minus_b=float(x[0])))
            decision=choose(measurements)
            assert choose(measurements[::-1])==decision
            rows.append(dict(id=req['id'],spans=measurements,decision=decision))
        result[threshold]=rows
    return result


def verify_metadata(locked):
    reference=read(OUT/'multi-passage-metadata-lock.json')
    assert reference['cohort']==digest(COHORT) and reference['fit']==digest(FIT)
    total=0
    for t,rows in locked.items():
        for a,b in zip(rows,reference['arms'][t]['rows'],strict=True):
            assert a['id']==b['id']
            for name in ('signed_metadata','row_metadata'):
                ref=b['policies'][name];actual=a['decision']
                assert actual['choices'][name]==ref['sum_worker'] and abs(actual['gaps'][name]-ref['sum_gap'])<1e-9
                total+=1
    return total


def smoke():
    cohort,tasks=open_inputs();program=read(FIT)
    assert program['cohort']==digest(COHORT)
    arrays={};rng=np.random.default_rng(302670)
    for r in tasks:
        for s in r['spans']:
            for w in 'AB':
                a=rng.uniform(.01,2.,(s['length'],3))
                a*=np.array([program['operating_points']['development_median']['tau'],*program['scales']])
                arrays[s['id']+'/'+w]=a
    result=lock(tasks,arrays,program);metadata_checks=verify_metadata(result)
    synthetic_current={key:values[:,0].copy() for key,values in arrays.items()}
    checked=evaluate(tasks,result,program,synthetic_current)
    for name,rows in result.items():
        for locked,graded in zip(rows,checked[name]['rows'],strict=True):
            gold=np.add(*graded['per_span'])
            assert gold.tolist()==graded['distinct_row_totals']
            assert all(graded['selected_repairs'][arm]==gold[w] for arm,w in locked['decision']['choices'].items())
    return dict(kind='synthetic-history functional control',fit=digest(FIT),requests=len(tasks),spans=2*len(tasks),
                numeric_vectors=len(arrays),operating_points=list(result),
                aggregate_decisions=sum(len(r['decision']['choices']) for rows in result.values() for r in rows),
                order_invariant_request_threshold_pairs=sum(map(len,result.values())),aligned_metadata_checks=metadata_checks,
                synthetic_outcome_checks=sum(len(r['selected_repairs']) for data in checked.values() for r in data['rows']))


def stage(kind):
    cohort=read(COHORT)
    source=TRIAL/(kind+'.json.gz')
    assert digest(source)==cohort['private'][kind]
    with gzip.open(source,'rt') as f:rows=json.load(f)
    expected_roles={'A','A2','B','B2'} if kind=='history' else {'A','B','Z'}
    assert all(set(r['views'])==expected_roles for r in rows)
    if kind=='reveal':
        sealed=read(CHOICES)
        assert sealed['cohort']==digest(COHORT) and sealed['fit']==digest(FIT)
    prepare_inputs(kind,rows,'multi-passage',None if kind=='history' else digest(CHOICES))
    return len(rows)


def check_receipt(kind,path):
    root=stage_dir(kind,'multi-passage')
    receipt=read(OUT/f'multi-passage-device-{kind}-accounting.json')
    assert receipt['state']=='COMPLETED' and receipt['scores_sha256']==digest(path)
    assert receipt['inputs']==digest(root/'checksums')
    with gzip.open(root/'probe.json.gz','rt') as f:envelope=json.load(f)
    assert envelope['stage']==kind and envelope['layout']=='row-history'
    with gzip.open(TRIAL/(kind+'.json.gz'),'rt') as f:assert json.load(f)==envelope['cases']
    if kind=='reveal':assert envelope['decision_sha256']==digest(CHOICES)
    return receipt['job']


def evaluate(tasks,decisions,program,arrays):
    expected={s['id']+'/'+w for r in tasks for s in r['spans'] for w in 'AB'}
    if set(arrays)!=expected:raise ValueError('incomplete or unexpected current vectors')
    out={}
    for t,model in program['operating_points'].items():
        rows=[]
        for task,locked in zip(tasks,decisions[t],strict=True):
            assert task['id']==locked['id']
            per=[]
            for span in task['spans']:
                flags=[]
                for w in 'AB':
                    a=arrays[span['id']+'/'+w]
                    assert a.shape==(span['length'],) and np.isfinite(a).all()
                    flags.append(int(np.count_nonzero(a>model['tau'])))
                per.append(flags)
            total=np.sum(per,axis=0).tolist()
            costs={a:total[w] for a,w in locked['decision']['choices'].items()}
            rows.append(dict(id=task['id'],per_span=per,distinct_row_totals=total,selected_repairs=costs))
        effects={}
        for comparator in ('signed_metadata','row_metadata','largest_signed_metadata','largest_mse','l1'):
            savings=[r['selected_repairs'][comparator]-r['selected_repairs']['mse'] for r in rows]
            effects[comparator]=dict(paired_rows_saved=paired(savings),wins=sum(x>0 for x in savings),
                                     losses=sum(x<0 for x in savings),ties=savings.count(0))
        out[t]=dict(rows=rows,mse_over=effects)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('fit','smoke','history','reveal','lock','report'))
    args=p.parse_args()
    if args.stage=='fit':
        d=fit();atomic_json(FIT,d);print('trained on',len(d['train_ids']),'articles')
    elif args.stage=='smoke':
        d=smoke();atomic_json(OUT/'multi-passage-functional.json',d);print(d)
    elif args.stage in ('history','reveal'):
        print(stage(args.stage),'span records staged locally')
    elif args.stage=='lock':
        src=OUT/'multi-passage-device-history-scores.npz';job=check_receipt('history',src)
        c,tasks=open_inputs();prog=read(FIT)
        assert prog['cohort']==digest(COHORT)
        with np.load(src) as data:actual=lock(tasks,data,prog)
        verify_metadata(actual)
        entry=dict(cohort=digest(COHORT),fit=digest(FIT),history_sha256=digest(src),history_job=job,arms=actual)
        if CHOICES.exists():assert entry==read(CHOICES)
        else:atomic_json(CHOICES,entry)
    else:
        src=OUT/'multi-passage-device-reveal-scores.npz';job=check_receipt('reveal',src)
        _,tasks=open_inputs();prog=read(FIT);sealed=read(CHOICES)
        assert sealed['cohort']==digest(COHORT) and sealed['fit']==digest(FIT)
        with np.load(src) as data:actual=evaluate(tasks,sealed['arms'],prog,data)
        atomic_json(OUT/'multi-passage-measured.json',dict(choices=digest(CHOICES),current=digest(src),job=job,arms=actual))
