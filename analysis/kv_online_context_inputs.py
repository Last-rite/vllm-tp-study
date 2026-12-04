"""Recover exact online origins and render new support passages using the shared cohort builder."""
from analysis.kv_cache_residency import read,digest
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_joint_opportunity import weights
from analysis.kv_multi_online import Audit
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_resident_changes import SOURCE,request,read_records
from analysis.kv_multiple_cohort import materialize,source_ids_of_old_inputs

COHORT=OUT/'online-context-cohort.json'
TRIAL=PRIVATE/'online-context'
PROTO=OUT/'online-context-protocol.md'


def recover(roster,lengths):
    targets={r['ordinal']:r for r in roster}
    traces=read_records(SOURCE);old=read(OUT/'multi-passage-cohort.json')['rows']
    staged={r['ordinal']:r for r in old}
    sessions={r['session'] for r in old}
    for name in ('rag-transfer','transport','row-history','capacity-transfer'):
        sessions.update(r['session_sha256'] for r in read(OUT/(name+'-cohort.json'))['rows'])
    ts=[int(r['timestamp']) for r in traces];work=weights(traces,lengths)['clipped_length'];span=ts[-1]-ts[0]
    mini={};extended={};found={};sources={}
    class Capture(Audit):
        def dispatch(self,req,ordinal):
            act=super().dispatch(req,ordinal)
            if ordinal in targets:
                target=targets[ordinal]
                assert self.current_tie and self.coverage[0]==self.coverage[1] and fingerprint(req.session)==target['session']
                pairs={}
                for k in target['focal']:
                    ids,visible,bounded=self.captured[k];assert visible and bounded
                    roles=dict(zip(('A','A2','B','B2','Z'),(*ids,req.full.prompt),strict=True))
                    pairs[k]={w:v.hex() for w,v in roles.items()}
                    for v in roles.values():sources[v.hex()]=extended[v]
                found[ordinal]=pairs
            return act
    audit=Capture(65536,'remaining','clipped_length',25,100*sum(work),50*span,catalog=mini,staged=staged,old_sessions=sessions)
    for i,raw in enumerate(traces):
        req=request(raw,lengths);offsets={k:a for k,(a,_,_) in req.passages.items()}
        mini[req.full.prompt]=(req.full.length,offsets)
        extended[req.full.prompt]=([k for group in raw['hash_ids'].values() for k in group if lengths[k]>0],offsets)
        audit.arrive(req,i,ts[i]-ts[0],work[i])
    ref=next(r for r in read(OUT/'multi-passage-online-results.json')['conditions'] if r['budget']==65536 and r['queue']=='remaining' and r['load_percent']==25)
    assert audit.report(span,len(traces),None)==ref and set(found)==set(targets)
    return found,sources


def run():
    src=OUT/'online-roster-results.json'
    c=next(c for c in read(src)['conditions'] if c['load']==25)
    roster=c['scopes']['all']['roster'];assert len(roster)==23
    lengths=source_lengths(read(OUT/'rag-residency.json'))
    raw,sources=recover(roster,lengths)
    old=read(OUT/'multi-passage-cohort.json')['rows']
    forbidden={s['article_sha256'] for r in old for s in r['spans']}
    forbidden.update(read(OUT/'topic-continuity-cohort.json')['study_titles'])
    previous={r['id'] for r in old}
    result=materialize(roster,lengths,raw,sources,extra_forbidden=forbidden,root=TRIAL,
                       namespace='online-two-span-v1',protocol=PROTO,source=src)
    assert not previous & {r['id'] for r in result['rows']}
    seen={r['passage'] for mode in ('rag-transfer','transport','row-history','capacity-transfer')
          for r in read(OUT/(mode+'-cohort.json'))['rows']}
    selected={s['passage'] for r in result['rows'] for s in r['spans']}
    result.update(known_trace_passages=len(seen&selected),fresh_trace_passages=len(selected-seen),event_sha256=c['event_sha256'],scope='25% modeled offered load; remaining-work queue; equal raw coverage',
                  old_multi_sessions=sum(r['session'] in {x['session'] for x in old} for r in result['rows']))
    return result


if __name__=='__main__':
    d=run();atomic_json(COHORT,d);print('retained',d['retained'],'of',d['initially_selected'],'train',len(d['train_ids']),flush=True)
