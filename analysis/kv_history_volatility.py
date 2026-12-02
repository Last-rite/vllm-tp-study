"""A prospective closely matched test of reliability across two distinct preceding observations."""
import argparse
from statistics import mean

import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_fresh_policy import calibration,time_choice
from analysis.kv_history_report import paired
from analysis.kv_natural_ambiguity import train_data
from analysis.kv_overnight_device import prepare_inputs
from analysis.kv_overnight_probe import decide
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows,fingerprint
from analysis.kv_rag_transfer_eval import fit_model,pred


def sample():
    p=PRIVATE/'roster-C.json.gz';seal=read(OUT/'memory.json');assert digest(p)==seal['private']
    rows=sorted((r for r in private_rows(p) if r['kind']=='changed_multi'),key=lambda r:fingerprint('history-depth-independent-v1',r['id']))
    assert len(rows)==len({r['repo'] for r in rows})==len({r['unit'] for r in rows})==25
    for r in rows:
        v=r['views']
        assert all(v[w]!=v['Z'] for w in v if w!='Z')
        assert all(v[w+'0']!=v[w+'1'] for w in 'AB')
    return rows[:12],rows[12:]


def prepare(stage):
    dev,test=sample();payload=[]
    if stage=='history':
        for e in dev+test:
            v=e['views']
            for role in ['0','1']+(['dev-truth'] if e in dev else []):
                views={w:v[w] for w in 'AB'}
                views.update({w+'2':v['Z' if role=='dev-truth' else w+role] for w in 'AB'})
                payload.append(dict(id=e['id']+'-'+role,length=e['length']-32,views=views))
        assert len(payload)==62
    else:
        for e in test:payload.append(dict(id=e['id'],length=e['length']-32,views={w:e['views'][w] for w in ('A','B','Z')}))
    prepare_inputs(stage,payload,'volatility',None if stage=='history' else digest(OUT/'volatility-lock.json'))


def similarities(first,second):
    a=first['tokens'][:first['start']][-128:];b=second['tokens'][:second['start']][-128:]
    suffix=0
    for x,y in zip(reversed(a),reversed(b)):
        if x!=y:break
        suffix+=1
    x,y=set(a),set(b)
    return [suffix/128,len(x&y)/max(1,len(x|y))]


def freeze():
    dev,test=sample();train,prior=train_data();tau=prior['tau'];curve,_=calibration()
    path=OUT/'volatility-device-history-scores.npz';assert digest(path)==read(OUT/'volatility-device-history-accounting.json')['scores_sha256']
    train_ids={r['id'] for r in dev};stored={};ys=[]
    with np.load(path) as data:
        expected={e['id']+'-'+k+'/'+w for e in dev+test for k in (['0','1','dev-truth'] if e['id'] in train_ids else ['0','1']) for w in 'AB'}
        assert set(data.files)==expected
        for e in dev+test:
            k=e['id'];v=e['views'];n=e['length']-32
            def failures(role):
                result={}
                for w in 'AB':
                    vec=data[k+'-'+role+'/'+w]
                    assert vec.shape==(n,) and np.isfinite(vec).all()
                    result[w]=int(np.count_nonzero(vec>tau))
                return result
            latest=failures('0');previous=failures('1')
            five={w:v[w] for w in ('A','B','Z')};five.update({w+'2':v[w+'0'] for w in 'AB'})
            locked=decide(dict(e,views=five),latest,train,prior,curve);x={}
            for i,w in enumerate('AB'):
                first=similarities(v['Z'],v[w+'0']);old=similarities(v['Z'],v[w+'1'])
                changing=similarities(v[w+'0'],v[w+'1'])
                rates=np.array([latest[w],previous[w]])/n
                weights=[1+4*a+b for a,b in (first,old)]
                discount=1/(1+abs(rates[0]-rates[1])/.10)
                shape=[locked['forecasts_ms']['metadata'][i],*first,*old,*changing]
                x[w]={'metadata':shape,'latest':shape+[rates[0]],'stable':shape+[rates[0],float(np.average(rates,weights=weights))*discount,discount]}
            xs={a:(np.asarray(x['A'][a])-np.asarray(x['B'][a])).tolist() for a in x['A']}
            stored[k]=dict(id=k,repo=e['repo'],n=n,x=xs,baseline=locked['choices']['metadata'],carry=locked['choices']['carry'],
                           latest=latest,previous=previous)
            if k in train_ids:
                now=failures('dev-truth')
                ys.append(curve[1024-n+now['A']]-curve[1024-n+now['B']])
    models={a:fit_model(np.array([stored[e['id']]['x'][a] for e in dev]),np.array(ys),False) for a in ('metadata','latest','stable')}
    rows=[]
    for e in test:
        row=stored[e['id']];choices={k:row[k] for k in ('baseline','carry')};gaps={}
        for a,m in models.items():
            dx=np.array(row['x'][a]);g=float(pred(m,dx))
            assert abs(g+float(pred(m,-dx)))<1.e-9
            choices[a]=time_choice([g,0],row['baseline'],True,True);gaps[a]=g
        rows.append(dict(row,choices=choices,gaps=gaps))
    return dict(protocol=digest(OUT/'volatility-protocol.md'),memory=digest(OUT/'memory.json'),
        history_input=digest(path),dev=[r['id'] for r in dev],tau=tau,models=models,rows=rows)


def report():
    lock=read(OUT/'volatility-lock.json');curve,_=calibration();rows=[]
    path=OUT/'volatility-device-reveal-scores.npz';assert digest(path)==read(OUT/'volatility-device-reveal-accounting.json')['scores_sha256']
    with np.load(path) as data:
        assert set(data.files)=={r['id']+'/'+w for r in lock['rows'] for w in 'AB'}
        for r in lock['rows']:
            n=r['n'];active=[1024-n+int((data[r['id']+'/'+w]>lock['tau']).sum()) for w in 'AB']
            costs=[curve[k] for k in active];rows.append(dict(r,active=active,costs=costs))
    comparisons={};stats={}
    for a in rows[0]['choices']:
        stats[a]=dict(oracle_headroom_ms=mean(r['costs'][r['choices'][a]]-min(r['costs']) for r in rows))
        if a in rows[0]['gaps']:
            stats[a]['signed_gap_mae_ms']=mean(abs(r['gaps'][a]-(r['costs'][0]-r['costs'][1])) for r in rows)
        diff=[r['costs'][r['choices'][a]]-r['costs'][r['choices']['stable']] for r in rows]
        comparisons[a]=dict(saving=paired(diff),switches=sum(r['choices'][a]!=r['choices']['stable'] for r in rows),
                            wins=sum(d>0 for d in diff),losses=sum(d<0 for d in diff))
    gate=all(comparisons[a]['saving']['family_bootstrap_95'][0]>.036 and comparisons[a]['wins']+comparisons[a]['losses']>=4 for a in ('metadata','latest'))
    return dict(lock=digest(OUT/'volatility-lock.json'),target_scores=digest(path),families=len(rows),passes_gate=gate,stats=stats,stable_over=comparisons,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('history','freeze','reveal','report'));s=p.parse_args().stage
    if s in ('history','reveal'):prepare(s)
    elif s=='freeze':atomic_json(OUT/'volatility-lock.json',freeze())
    else:
        d=report();atomic_json(OUT/'volatility-results.json',d);print(d['stable_over'])
