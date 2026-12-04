"""Stream natural requests through two owned cache histories and price only the current committed route."""
import argparse
from collections import Counter
from functools import lru_cache
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import BLOCK,Event,Origins,PrefixCache,digest,preferred,read
from analysis.kv_long_agent_policy import SEAL as MODEL,COHORT as TRAIN
from analysis.kv_natural_tool_stream_inputs import SEAL,ROOT
from analysis.kv_natural_tool_stream_device import STAGE
from analysis.kv_online_context_policy import fraction_features
from analysis.kv_overnight_screen import OUT,atomic_json,fingerprint,private_rows
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_wrapped_quality_policy import signed_input


class Router:
    """No target measurements or mask table are accessible to this decision object."""
    def __init__(self,arm,guard,fit,excluded,budget=65536,cutoff=None):
        self.arm=arm;self.guard=guard;self.fit=fit;self.excluded=excluded
        self.cutoff=cutoff
        self.exact=[PrefixCache(budget) for w in range(2)]
        self.local=[PrefixCache(budget//2) for w in range(2)]
        self.origins=[Origins(budget//2) for w in range(2)]
        self.published=[{},{}];self.step=0;self.count=Counter();self.trace=[];self.worker=[];self.cover=[];self.source=[]
        self.signal=[];self.proofs=[]

    def choose(self,e,get_views):
        i=self.step
        local=[s.match(e) for s in self.local];ordinary=[s.match(e) for s in self.exact]
        old=[s.cache.get(e.span) for s in self.origins]
        default=preferred([(p,int(r is not None)) for p,r in zip(local,old)],i%2)
        w=default;de=preferred(ordinary,i%2);n=e.size-32;start=e.length-e.size
        ready=(e.span is not None and all(old) and len({old[0][0],old[1][0],e.prompt})==3 and
               max(local+ordinary)*BLOCK<=start and all(o[1] is not None and o[1]!=e.prompt for o in old))
        self.count['raw_ready']+=int(bool(ready))
        if ready and e.length>=2048 and e.task.rsplit('-',1)[0] not in self.excluded and BLOCK*abs(local[0]-local[1])<=self.guard:
            receipts=[self.published[j].get(e.span) for j in range(2)]
            for rec,o in zip(receipts,old,strict=True):
                assert rec[0]==o[0] and rec[1]==o[1] and rec[2]<i
            if all(rec[3]==n for rec in receipts):
                self.count['guarded']+=1
                if self.arm!='affinity':
                    ids=[old[0][0],old[0][1],old[1][0],old[1][1],e.prompt]
                    views=dict(zip(('A','A2','B','B2','Z'),map(get_views,ids),strict=True))
                    item=dict(length=n,views=views)
                    rates=[rec[4]/n for rec in receipts] if self.arm in {'history','gated'} else [0.,0.]
                    ctx=fraction_features(item,rates);x,fb=signed_input(item)
                    use_history=self.arm=='history'
                    if self.arm=='gated':
                        plain=n*float(pred(self.fit['context'],ctx['context']))-(local[0]-local[1])*BLOCK
                        use_history=abs(plain)<=self.cutoff
                    key='context_history' if use_history else 'context'
                    gap=n*float(pred(self.fit[key],ctx[key]))-(local[0]-local[1])*BLOCK
                    w=select(gap,fb)
                    self.proofs.append([i,w,*[rec[2] for rec in receipts]])
                    self.signal.append([i,default,w,e.span,ids[0],ids[2],e.prompt])
        pref=local[w]*BLOCK
        hit=local[w]>0 and local[w]==e.usable
        observed=old[w] is not None and not hit
        eligible=(max(0,e.size-32-max(0,pref-start)) if observed else 0)
        return i,w,de,pref,old[w][0] if observed else None,eligible,hit

    def complete(self,e,decision,accepted):
        i,w,de,pref,origin,accessible,hit=decision;assert i==self.step
        assert 0<=accepted<=accessible
        if origin is not None:
            self.origins[w].verify(e)
            # A partial observation can be used for accounting. Only a complete observed span may drive a later choice.
            self.published[w][e.span]=(origin,e.prompt,i,accessible,accessible-accepted)
        else:
            self.local[w].dense_completion(e)
            self.origins[w].admit(e)
        self.exact[de].dense_completion(e);self.step+=1
        self.worker.append(w);self.cover.append([pref,pref+accessible,pref+accepted]);self.source.append(origin)
        self.count['arrivals']+=1;self.count['partial_verifications']+=int(accessible>0);self.count['exact_hits']+=int(hit)
        self.count['published_complete']+=int(origin is not None and accessible==e.size-32)


def replay(tag,packet,scorebank,segs,width,guard,models,training):
    inputs={k:v for k,v in packet['views'].items()}
    indices={u:{h:i for i,h in enumerate(ids)} for u,ids in packet['units'].items()}
    def get(h):return inputs[h]
    @lru_cache(maxsize=512)
    def values(u,source,target,n):
        if source==target:return np.ones(n,dtype=np.uint8)
        idx=indices[u]
        return np.unpackbits(scorebank[tag+'/'+u][idx[target],idx[source]],bitorder='little',count=n)
    order=packet['orders'][str(width)]
    arms={k:Router(k,guard,models,training) for k in ('affinity','context','history')}
    for j in order:
        event=segs[j]
        for arm in arms.values():
            choice=arm.choose(event,get)
            _,worker,_,_,origin,accessible,hit=choice
            actual=0
            if accessible:
                assert origin is not None and not hit
                n=event.size-32
                actual=int(values(event.span,origin,event.prompt,n)[n-accessible:].sum())
            arm.complete(event,choice,actual)
    ref=read(OUT/('natural-tool-segment-'+tag+'.json'))['counts'][str(width)]
    assert arms['affinity'].count['raw_ready']==ref.get('dual_changed',0)
    summary={}
    for a,arm in arms.items():
        summary[a]=dict(counters=dict(arm.count),work=np.sum(arm.cover,axis=0).tolist(),route_sha=fingerprint(arm.worker),
                     verified_generation_proofs=len(arm.proofs),past_receipt_proof=fingerprint(arm.proofs),source_sha=fingerprint(arm.source))
    h=arms['history'];paired={}
    for a in ['context','affinity']:
        other=arms[a];diff=np.array(h.worker)!=other.worker;ix=np.flatnonzero(diff);dd=np.asarray(h.cover)-other.cover
        history={e[0]:e for e in h.signal};base={e[0]:e for e in other.signal};both=[k for k in history.keys()&base.keys() if history[k][3:]==base[k][3:]]
        paired[a]=dict(changed_worker=int(diff.sum()),first_changed=int(ix[0]) if ix.size else None,changed_origin=sum(x!=y for x,y in zip(h.source,other.source)),
                      changes_to_accepted_coverage=int(np.count_nonzero(dd[:,2])),prefix_delta=int(dd[:,0].sum()),raw_delta=int(dd[:,1].sum()),
                      accepted_delta=int(dd[:,2].sum()),accepted_delta_per_arrival=float(dd[:,2].mean()),shared_opportunities=len(both),
                      changes_at_shared_opportunity=sum(history[k][2]!=base[k][2] for k in both))
    return dict(arms=summary,history_minus=paired)


def run():
    spec=read(SEAL);co=read(TRAIN);tr=set(co['development']);repos={r['repo'] for r in co['rows'] if r['id'] in tr}
    assert len(repos)==79
    chk=read(OUT/'natural-path-mask-concordance.json');raw=OUT/(STAGE+'-scores.npz');assert chk['source']==digest(raw) and not chk['errors']
    m=read(MODEL)['models']['development_median'];result={}
    with np.load(raw) as masks:
        for name in spec['segments']:
            p=ROOT/(name+'.json.gz');assert digest(p)==read(OUT/('natural-tool-segment-'+name+'.json'))['private']
            d=private_rows(p);events=[Event(r[0],'background',r[1],tuple(r[2]),r[3],r[4],r[5],False) for r in d['records']]
            maskset={name+'/'+u:masks[name+'/'+u] for u in d['units']}
            for width in (1,8,32):
                for guard in (0,128):
                    result[name+f'/{width}/{guard}']=replay(name,d,maskset,events,width,guard,m['fit'],repos)
    groups={}
    for width in (1,8,32):
        for guard in (0,128):
            es=[result[k+f'/{width}/{guard}'] for k in spec['segments']];n=sum(e['arms']['history']['counters']['arrivals'] for e in es)
            effect=sum(e['history_minus']['context']['accepted_delta'] for e in es)
            groups[f'{width}/{guard}']=dict(arrivals=n,history_minus_context_accepted=effect,per_arrival=effect/n,
                     per_segment=[e['history_minus']['context']['accepted_delta_per_arrival'] for e in es],
                     changed_workers=sum(e['history_minus']['context']['changed_worker'] for e in es),
                     context_guarded=sum(e['arms']['context']['counters'].get('guarded',0) for e in es),
                     history_guarded=sum(e['arms']['history']['counters'].get('guarded',0) for e in es))
    out=dict(protocol=digest(OUT/'natural-tool-path-protocol.md'),cohort=digest(SEAL),labels=digest(raw),fit=digest(MODEL),individual=result,groups=groups)
    atomic_json(OUT/'natural-tool-causal-paths.json',out);print('natural tool chronological paths',groups)


if __name__=='__main__':run()
