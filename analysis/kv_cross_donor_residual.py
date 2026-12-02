"""Use a known donor's exact fraction to condition the unseen donor's cost distribution."""
import argparse
from math import ceil,sqrt
from statistics import mean

import numpy as np

from analysis.kv_absolute_rows import active_counts,forecasts
from analysis.kv_cache_residency import OUT, FINAL, WORK, digest,read
from analysis.kv_causal_tools import read_gzip
from analysis.kv_fresh_policy import calibration,time_choice
from analysis.kv_fresh_results import contrast
from analysis.kv_nano5_history_gate import ridge
from analysis.kv_natural_ambiguity import entries,save_check,train_data
from analysis.kv_replication_series import matches


def neighbors(pairs,known):
    partners=[]
    for a,b in pairs:
        da,db=abs(a-known),abs(b-known)
        partners.append((min(da,db),b if da<db else a if db<da else (a+b)/2))
    cutoff=sorted(d for d,_ in partners)[ceil(sqrt(len(pairs)))-1]
    return np.asarray([v for d,v in partners if d<=cutoff])


def freeze():
    train,_=train_data()
    lock=read(FINAL/'lock.json')
    es=read_gzip(WORK/'episodes.json.gz')
    assert digest(WORK/'episodes.json.gz')==read(FINAL/'cohort.json')['episodes']
    repos={r['repo'] for r in lock['rows']}
    assert not {e['task'] for e in train}&{e['task'] for e in es}
    train=[r for r in train if r['task'].rsplit('-',1)[0] not in repos]
    pairs=list(zip(train[::2],train[1::2],strict=True))
    assert all(a['task']==b['task'] and a['w']=='A' and b['w']=='B' for a,b in pairs)
    x=np.asarray([np.subtract(a['feats'][:6],b['feats'][:6]) for a,b in pairs])
    y=np.asarray([a['eligible']*(a['y']-b['y']) for a,b in pairs])
    coef=ridge(x,y,np.ones(len(x)))
    test=[r for e in es for r in entries(e,[0.,0.])]
    arm,centers,offsets=next(forecasts(train,test)); assert arm=='metadata'
    resid=offsets.reshape(-1,2)
    curve,cal=calibration()
    assert cal['accepted']
    data=[]
    for i,(e,r) in enumerate(zip(es,lock['rows'],strict=True)):
        assert e['task']==r['task'] and matches(e)==r['matches']
        rs=test[2*i:2*i+2]; cc=centers[2*i:2*i+2]; obs=r['matches']
        legacy=int(np.subtract(rs[0]['feats'][:6],rs[1]['feats'][:6])@coef>0)
        def dist(side,noise):
            counts=active_counts(rs[side],cc[side],noise)
            return float(np.mean(counts)),mean(curve[v] for v in counts)
        base=[dist(j,offsets) for j in range(2)]
        fallback=time_choice([v[1] for v in base],legacy,True,True)
        for j in range(2):
            if obs[j]:
                v=1024-r['eligible']+r['failed'][j]
                base[j]=(v,curve[v])
        cond=base.copy()
        if sum(obs)==1:
            j=obs.index(True)
            error=r['failed'][j]/r['eligible']-cc[j]
            cond[1-j]=dist(1-j,neighbors(resid,error))
        arms={'independent':base,'conditional':cond}
        res=dict(task=r['task'],matches=obs,predictions=arms,choices={k:time_choice([v[1] for v in vv],fallback,True,True) for k,vv in arms.items()})
        data.append(res)
    return dict(protocol=digest(OUT/'replication-protocol.md'),source_lock=digest(FINAL/'lock.json'),train_tasks=len(pairs),training_repositories=len({a['task'].rsplit('-',1)[0] for a,_ in pairs}),rows=data)


def evaluate():
    seal=read(OUT/'conditional-lock.json'); measured=read(FINAL/'summary.json')['rows']
    out=[]
    for row,actual in zip(seal['rows'],measured,strict=True):
        assert row['task']==actual['task']
        item=dict(task=row['task'],choices=row['choices'],ms=actual['ms'],matches=row['matches'])
        if sum(row['matches'])==1:
            k=row['matches'].index(False); known=1-k
            assert all(v[known][0]==actual['active'][known] for v in row['predictions'].values())
            item['errors']={key:(abs(v[k][0]-actual['active'][k]),abs((v[0][1]-v[1][1])-(actual['ms'][0]-actual['ms'][1]))) for key,v in row['predictions'].items()}
        out.append(item)
    one=[r for r in out if sum(r['matches'])==1]
    return dict(lock=digest(OUT/'conditional-lock.json'),outcomes=digest(FINAL/'summary.json'),one_match=len(one),
                errors={k:dict(unknown_count_mae=mean(r['errors'][k][0] for r in one),gap_ms_mae=mean(r['errors'][k][1] for r in one)) for k in ('independent','conditional')},
                one_match_service=contrast(one,'independent','conditional'),all_service=contrast(out,'independent','conditional'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('freeze','report'));stage=p.parse_args().stage
    result=freeze() if stage=='freeze' else evaluate()
    save_check(OUT/('conditional-lock.json' if stage=='freeze' else 'conditional-results.json'),result)
    print(result.get('errors',result.get('train_tasks')))
