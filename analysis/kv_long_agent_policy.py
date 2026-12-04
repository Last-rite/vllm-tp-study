"""Select disjoint natural long-tool episodes and lock all policies on development and genuine past feedback."""
import argparse
from collections import defaultdict
from statistics import mean
import numpy as np
from scipy.special import expit
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_screen import PUB,ROOT,PROTO,summary
from analysis.kv_online_context_policy import features
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows,fingerprint
from analysis.kv_rag_row_history import logit_fit,row_features
from analysis.kv_rag_transfer_eval import fit_model,pred,select
from analysis.kv_wrapped_quality_policy import signed_input

COHORT=OUT/'long-agent-cohort.json'
SEAL=OUT/'long-agent-choice-lock.json'
SECONDARY=OUT/'long-agent-analysis.md'


def sample():
    report=summary();assert report['segments']==48 and report['trajectories']==12288
    atomic_json(OUT/'long-agent-screen-results.json',report)
    graph=defaultdict(dict);obs={}
    for e in sorted(report['all_candidates'],key=lambda r:r['id']):
        graph[e['repo']].setdefault(e['unit'],e);obs[e['id']]=e
    matches={}
    def augment(repo,seen):
        for u in sorted(graph[repo],key=lambda u:graph[repo][u]['id']):
            if u in seen:continue
            seen.add(u)
            if u not in matches or augment(matches[u],seen):matches[u]=repo;return True
        return False
    for repo in sorted(graph,key=lambda r:fingerprint('long-agent-match',r)):augment(repo,set())
    ids=[graph[r][u]['id'] for u,r in matches.items()];ids.sort(key=lambda i:fingerprint('long-agent-repo-split-v1',obs[i]['repo']))
    dev_size=max(8,round(.35*len(ids)));develop=set(ids[:dev_size]);passed=len(develop)>=8 and len(ids)-len(develop)>=16
    old={r['task'] for tag in ('A','B') for r in read(OUT/('roster-'+tag+'.json'))['rows']}
    old.update(r['task'] for r in read(OUT/'memory.json')['rows'])
    details=[]
    for p in sorted(PUB.glob('[0-9][0-9]-[0-9][0-9].json')):
        src=ROOT/(p.name+'.gz');assert digest(src)==read(p)['private']
        details.extend(r for r in private_rows(src) if r['id'] in ids)
    details.sort(key=lambda r:ids.index(r['id']));assert [r['id'] for r in details]==ids
    assert len({r['repo'] for r in details})==len({r['unit'] for r in details})==len(ids)
    path=ROOT/'cohort.json.gz';atomic_json(path,details)
    result=dict(protocol=digest(PROTO),allocation=digest(SECONDARY),screen=digest(OUT/'long-agent-screen-results.json'),
                qualified=passed,development=ids[:dev_size],heldout=ids[dev_size:],rows=[obs[i] for i in ids],private=digest(path),
                earlier_short_roster_tasks=sum(r['task'] in old for r in details),
                earlier_short_roster_repos=sum(r['repo'] in {t.rsplit('-',1)[0] for t in old} for r in details))
    atomic_json(COHORT,result);return result


def roster():
    c=read(COHORT);path=ROOT/'cohort.json.gz';assert digest(path)==c['private'] and c['qualified']
    xs=private_rows(path)
    dev=[e for e in xs if e['id'] in c['development']];test=[e for e in xs if e['id'] in c['heldout']]
    assert len(dev)+len(test)==len(xs) and not set(e['repo'] for e in dev)&set(e['repo'] for e in test)
    return dev,test


def tasks(kind):
    dev,test=roster();items=[]
    def add(e,suffix,views):items.append(dict(id=e['id']+suffix,length=e['length'],views=views))
    for e in (dev+test if kind=='history' else test):
        v=e['views']
        if kind=='history':
            add(e,'',{w:v[w] for w in ('A','A2','B','B2')})
            if e in dev:add(e,'/dev-truth',dict(A=v['A'],B=v['B'],A2=v['Z'],B2=v['Z']))
        else:add(e,'',{w:v[w] for w in 'ABZ'})
    return items


def verified(kind):
    folder=stage_dir(kind,'long-agent');path=OUT/f'long-agent-device-{kind}-scores.npz';r=read(OUT/f'long-agent-device-{kind}-accounting.json')
    assert digest(path)==r['scores_sha256'] and digest(folder/'checksums')==r['inputs']
    d=private_rows(folder/'probe.json.gz');assert d['cases']==tasks(kind)
    if kind=='reveal':assert d['decision_sha256']==digest(SEAL)
    return path


def lock():
    dev,test=roster();p=verified('history');models={};chosen={}
    with np.load(p) as f:
        h={k:f[k] for k in f.files}
    allval=np.concatenate([h[e['id']+'/'+w] for e in dev for w in 'AB']);scales=[float(np.median(v[v>0])) for v in allval[:,1:].T]
    for name,op in read(OUT/'rag-fit-lock.json')['arms'].items():
        tau=op['threshold'];ys=[];x0=[];x1=[];x2=[];rx=defaultdict(list);target=[];ws=[]
        for e in dev:
            y=[];uid=e['id']
            for w in 'AB':
                obs=h[uid+'/dev-truth/'+w][:,0]>tau;y.append(float(obs.mean()));target.append(obs)
                v=row_features(e,w,h[uid+'/'+w],scales,tau);ws.append(np.full(e['length'],1/e['length']))
                for k in ('row_metadata','l1','mse'):rx[k].append(v[k])
            ys.append(y[0]-y[1]);d=features(e,h,tau);x0.append(signed_input(e)[0]);x1.append(d['context']);x2.append(d['context_history'])
        fit={k:fit_model(x,ys,False) for k,x in [('signed_metadata',x0),('context',x1),('context_history',x2)]}
        fit.update({k:logit_fit(np.concatenate(v),np.concatenate(target),np.concatenate(ws)) for k,v in rx.items()})
        picks=[]
        for e in test:
            uid=e['id'];x,fb=signed_input(e);d=features(e,h,tau)
            gaps={'signed_metadata':float(pred(fit['signed_metadata'],x))*e['length'],'carry':d['carry']*e['length']}
            for k in ('context','context_history'):gaps[k]=float(pred(fit[k],d[k]))*e['length']
            for w in 'AB':
                v=row_features(e,w,h[uid+'/'+w],scales,tau)
                for k in rx:gaps[k]=gaps.get(k,0)+(1 if w=='A' else -1)*float(expit(pred(fit[k],v[k])).sum())
            choices={k:select(v,fb) for k,v in gaps.items()};choices['suffix']=fb
            picks.append(dict(id=uid,choices=choices,gaps=gaps))
        models[name]=dict(fit=fit,tau=tau);chosen[name]=picks
    obj=dict(cohort=digest(COHORT),analysis=digest(SECONDARY),history=digest(p),scales=scales,models=models,arms=chosen)
    if SEAL.exists():assert read(SEAL)==obj
    else:atomic_json(SEAL,obj)


def report():
    seal=read(SEAL);p=verified('reveal');dev,test=roster()
    assert seal['history']==digest(verified('history')) and seal['cohort']==digest(COHORT)
    output={}
    with np.load(p) as src:
        for t,records in seal['arms'].items():
            tau=seal['models'][t]['tau'];rows=[]
            for r,e in zip(records,test,strict=True):
                assert r['id']==e['id'];uid=r['id'];v=[src[uid+'/'+w] for w in 'AB']
                assert all(x.shape==(e['length'],) and np.isfinite(x).all() for x in v)
                y=[int(np.count_nonzero(x>tau)) for x in v]
                rows.append(dict(id=uid,repo=e['repo'],eligible=e['length'],prompt=len(e['views']['Z']['tokens']),failed=y,
                                 costs={a:y[w] for a,w in r['choices'].items()},choices=r['choices']))
            groups={}
            for name,sub in [('full',rows),('large',[r for r in rows if r['eligible']>=1024]),('smaller',[r for r in rows if r['eligible']<1024])]:
                if not sub:continue
                stats={}
                for a in rows[0]['costs']:
                    gains=[r['costs'][a]-r['costs']['context_history'] for r in sub]
                    stats[a]=dict(history_over=paired(gains),oracle_headroom=paired([r['costs'][a]-min(r['failed']) for r in sub]),
                                  switches=sum(r['choices'][a]!=r['choices']['context_history'] for r in sub),wins=sum(v>0 for v in gains),losses=sum(v<0 for v in gains))
                groups[name]=dict(articles=len(sub),comparators=stats)
            output[t]=dict(rows=rows,groups=groups)
    c=output['development_median']['groups']['full']['comparators']['context']
    return dict(lock=digest(SEAL),targets=digest(p),arms=output,
                physical_timing_eligible=c['history_over']['mean']>=4 and c['history_over']['family_bootstrap_95'][0]>0 and c['wins']+c['losses']>=8)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['cohort','history','lock','reveal','report']);mode=ap.parse_args().mode
    if mode=='cohort':
        d=sample();print(len(d['development']),len(d['heldout']),d['qualified'])
    elif mode=='lock':lock()
    elif mode=='report':
        d=report();atomic_json(OUT/'long-agent-results.json',d);print(d['arms']['development_median']['groups']['full']['comparators']['context'])
    else:prepare_inputs(mode,tasks(mode),'long-agent',digest(SEAL) if mode=='reveal' else None)
