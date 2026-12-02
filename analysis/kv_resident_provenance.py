"""Require both immutable origins and both retained verification identities before inheriting a timing."""
from array import array
from hashlib import sha256
import gzip,json
from analysis.kv_cache_residency import FINAL,WORK,digest,load_swe,read,replay
from analysis.kv_overnight_screen import OUT,atomic_json


def run():
    streams,_=load_swe()
    with gzip.open(WORK/'episodes.json.gz','rt') as f:
        es={e['task']:e for e in json.load(f)}
    timings={r['task']:r for r in read(FINAL/'summary.json')['rows']}
    records=[]
    def observe(e,origins,distinct,histories,dense,local):
        if not e.target:return
        a=es[e.task]
        source={w:sha256(array('I',v['tokens']).tobytes()).digest() for w,v in a['views'].items()}
        assert e.prompt==source['Z'] and e.size==a['length'] and all(v['start']==1024-e.size for v in a['views'].values())
        origin=len({r[0] for r in origins if r}&{source['A'],source['B']})==2
        prior=False
        if origin:
            target={'A':source['A2'],'B':source['B2']}
            prior=all(r[1]==target['A' if r[0]==source['A'] else 'B'] for r in origins)
        item=dict(task=e.task,origins=origin,histories=prior,near_full_dense=dense,near_full_selective=local,
                  exact_history_available=histories,join=bool(origin and prior and histories and not (dense or local)))
        if item['join']:
            t=timings[e.task];m=t['ms'];c=t['choices']
            item.update(ms_by_archived_donor=m,saving_ms=m[c['repeat_recent']]-m[c['exact']],changed=c['repeat_recent']!=c['exact'])
        records.append(item)
    replay(streams,16384,8,'round_robin',observe=observe)
    assert len(records)==24
    return dict(protocol=digest(OUT/'provenance-protocol.md'),timings=digest(FINAL/'summary.json'),
                targets=len(records),both_origins=sum(r['origins'] for r in records),both_primed=sum(r['histories'] for r in records),
                strict_join=sum(r['join'] for r in records),rows=records)


if __name__=='__main__':
    result=run();atomic_json(OUT/'full-provenance.json',result);print(result['both_primed'],result['strict_join'])
