"""Checkpoint real five-block Qwen verifier measurements on naturally surviving placements."""
import argparse
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from statistics import mean
import time

import numpy as np

from analysis.kv_absolute_rows import active_counts,forecasts
from analysis.kv_cache_residency import digest,read
from analysis.kv_causal_tools import features
from analysis.kv_fresh_policy import calibration,time_choice
from analysis.kv_history_report import paired
from analysis.kv_natural_ambiguity import entries,train_data
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows


def plan_sample(rows):
    # Alternate history strata in the frozen selection order.
    groups=[[r for r in rows if r['prior_count']==n] for n in (2,1)]
    return [g[i] for i in range(max(map(len,groups),default=0)) for g in groups if i<len(g)]


def safe_past(e):
    v=e['views']
    assert all(v[w]!=v['Z'] and v[w+'2']!=v['Z'] for w in 'AB')
    assert len(v['Z']['tokens'])==1024 and v['A']!=v['B']
    return {w:v[w] for w in ('A','B','A2','B2')}


def historical_measure(e,probe):
    from analysis.kv_e1_probe import measure
    past=safe_past(e)
    n=e['length']-32
    values={};rates={}
    @lru_cache(maxsize=4)
    def sig(tokens,start):
        return probe.signature(dict(tokens=tokens,start=start,question=list(range(992,1024))),n)
    for w in 'AB':
        donor=past[w]
        assert len(donor['tokens'])==1024 and donor['start']+n==992
        ref,_=sig(tuple(donor['tokens']),donor['start'])
        values[w]=ref
        prior=past[w+'2']
        if prior is not None:
            assert prior['start']+n==992
            v,att=sig(tuple(prior['tokens']),prior['start'])
            rates[w]=measure(v,ref,att)[:,0]
    return values,rates


def decide(e,fails,train,fit,curve):
    # Prompt is available at dispatch. Only its ordinary tokens/shape enter forecasts.
    z=e['views']['Z']
    obs=[w in fails for w in 'AB']
    n=e['length']-32
    v={k:val if val is not None else e['views'][k[0]] for k,val in e['views'].items()}
    stats=dict(e,views=v)
    rs=list(entries(stats,[fails.get(w,0)/n for w in 'AB']))
    timings={};counts={}
    for arm,centers,resid in forecasts(train,rs):
        rows=[active_counts(r,c,resid) for r,c in zip(rs,centers)]
        timings[arm]=[mean(curve[k] for k in a) for a in rows]
        counts[arm]=[float(a.mean()) for a in rows]
        for j,available in enumerate(obs):
            if not available:
                timings[arm][j]=timings['metadata'][j]
                counts[arm][j]=counts['metadata'][j]
    legacy=int(features(stats)@fit['metadata']>0)
    meta=time_choice(timings['metadata'],legacy,True,True)
    picks={arm:time_choice(x,meta,True,True) for arm,x in timings.items()}
    assert picks['metadata']==meta and len(z['tokens'])==1024
    return dict(id=e['id'],task=e['task'],repo=e['repo'],prior_count=e['prior_count'],eligible=n,
                failed_history=fails,forecasts_ms=timings,forecasts_rows=counts,choices=picks)


def target_measure(e,values,probe,tau):
    from analysis.kv_e1_probe import measure
    n=e['length']-32
    current=e['views']['Z']
    assert current['start']+n==992
    v,att=probe.signature(dict(current,question=list(range(992,1024))),n)
    return [int(np.count_nonzero(measure(v,values[w],att)[:,0]>tau)) for w in 'AB']


def summarize(panel):
    locks=OUT/'scores'/panel
    rows=[]
    for p in sorted(locks.glob('batch-*.result.json')):
        d=read(p); l=locks/p.name.replace('.result.','.lock.')
        assert digest(l)==d['lock']
        q=read(l)
        assert [r['id'] for r in d['rows']]==[r['id'] for r in q['rows']]
        for old,new in zip(q['rows'],d['rows']):
            rows.append(dict(old,**{k:v for k,v in new.items() if k!='id'}))
    assert len(rows)==len({r['task'] for r in rows})==len({r['id'] for r in rows})
    groups={}
    for n in (1,2):
        sub=[r for r in rows if r['prior_count']==n]
        if not sub:continue
        effects={}
        for arm in ('metadata','history','carry'):
            gains=[r['cost'][r['choices']['metadata']]-r['cost'][r['choices'][arm]] for r in sub]
            # Give one vote per repository as a sensitivity for repeated tasks.
            repos=sorted({r['repo'] for r in sub})
            rg=[mean(g for r,g in zip(sub,gains) if r['repo']==repo) for repo in repos]
            decisions=[r for r in sub if r['choices']['metadata']!=r['choices'][arm]]
            effects[arm]=dict(saving=paired(gains),repo_saving=paired(rg),switches=len(decisions),wins=sum(g>0 for g in gains),losses=sum(g<0 for g in gains),
                row_saving=mean(r['active'][r['choices']['metadata']]-r['active'][r['choices'][arm]] for r in sub),
                row_mae=mean(abs(p-t) for r in sub for p,t in zip(r['forecasts_rows'][arm],r['active'])),
                time_gap_mae=mean(abs((r['forecasts_ms'][arm][0]-r['forecasts_ms'][arm][1])-(r['cost'][0]-r['cost'][1])) for r in sub),
                row_gap_sign_correct=sum(np.sign(r['forecasts_rows'][arm][0]-r['forecasts_rows'][arm][1])==np.sign(r['active'][0]-r['active'][1]) for r in sub).item(),
                excess_rows=mean(r['active'][r['choices'][arm]]-min(r['active']) for r in sub))
        groups[str(n)]=dict(tasks=len(sub),repos=len(repos),arms=effects)
    g=groups.get('2')
    gate=bool(g and g['tasks']>=8 and g['arms']['carry']['switches']>=4 and g['arms']['carry']['saving']['family_bootstrap_95'][0]>.036)
    return dict(panel=panel,completed=len(rows),groups=groups,passes_proxy_gate=gate)


def measurement(panelxs,deadline,threads,chunk_size):
    import torch
    from analysis.kv_e1_probe import Probe
    torch.set_num_threads(threads)
    train,fit=train_data();curve,cal=calibration();assert cal['accepted']
    eligible_repos={r['task'].rsplit('-',1)[0] for r in train}
    probe=None
    while time.time()<deadline:
        ready=[]
        for panel in panelxs:
            seal=OUT/f'roster-{panel}.json'
            if not seal.exists():continue
            report=read(seal)
            raw=PRIVATE/f'roster-{panel}.json.gz'
            assert digest(raw)==report['private']
            rows=plan_sample(private_rows(raw))
            assert all(r['repo'] not in eligible_repos for r in rows)
            base=OUT/'scores'/panel
            for i in range(0,len(rows),chunk_size):
                prefix=f'batch-{i//chunk_size:03d}'
                if not (base/(prefix+'.result.json')).exists():
                    ready.append((i,panel,rows[i:i+chunk_size],base,prefix,digest(seal)))
                    break
        if not ready:
            if all((OUT/f'roster-{s}.json').exists() for s in panelxs):break
            time.sleep(12)  # Local producer/consumer wait. No cluster connection or allocation.
            continue
        i,panel,batch,base,prefix,seal_sha=min(ready,key=lambda r:(r[0],r[1]))
        if probe is None:probe=Probe(Path('../kv-e1-inputs'))
        rows=[];sources=[]
        for e in batch:
            if time.time()>=deadline:return
            values,scores=historical_measure(e,probe)
            fails={w:int(np.count_nonzero(s>fit['tau'])) for w,s in scores.items()}
            sources.append(values); rows.append(decide(e,fails,train,fit,curve))
        lock=base/(prefix+'.lock.json')
        payload=dict(roster=seal_sha,method=digest(OUT/'measurement.md'),threshold=fit['tau'],torch=str(torch.__version__),rows=rows)
        if lock.exists():assert read(lock)==payload
        else:atomic_json(lock,payload)
        result=[]
        for e,src in zip(batch,sources):
            if time.time()>=deadline:return
            failed=target_measure(e,src,probe,fit['tau'])
            active=[1024-e['length']+32+f for f in failed]
            result.append(dict(id=e['id'],failed=failed,active=active,cost=[curve[v] for v in active]))
        atomic_json(base/(prefix+'.result.json'),dict(lock=digest(lock),rows=result))
        summary=summarize(panel);atomic_json(OUT/f'proxy-{panel}.json',summary)
        print(datetime.now().isoformat(timespec='seconds'),panel,prefix,'complete',summary['completed'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('measure','report'));p.add_argument('--panels',nargs='+',default=['A','B']);p.add_argument('--deadline',default='2026-12-03T08:00:31+08:00');p.add_argument('--threads',type=int,default=4);p.add_argument('--chunk-size',type=int,default=4)
    a=p.parse_args()
    if a.stage=='measure':measurement(a.panels,datetime.fromisoformat(a.deadline).timestamp(),a.threads,a.chunk_size)
    else:
        for panel in a.panels:print(summarize(panel))
