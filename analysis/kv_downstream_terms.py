"""Cancel identical row contributions on two fully verified policy paths before hardware sampling."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from analysis.kv_cache_residency import digest,read,BLOCK
from analysis.kv_joint_opportunity import weights
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_onpolicy import Flow,past_facts,training,key,TAU
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint,private_rows
from analysis.kv_rag_resident_changes import SOURCE,read_records,request
from analysis.kv_trace_census import renderer

PROTO=OUT/'downstream-service-protocol.md'
ROOT=PRIVATE/'downstream-rows'
POP=OUT/'downstream-row-population.json'


class Meter(Flow):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.multiplicity={};self.pairs={};self.exact=0
    def dispatch(self,r,i):
        action=super().dispatch(r,i);dw,w,hit,observed=action;prefix=self.prefix_blocks[w]*BLOCK;count=prefix
        if observed and not hit:
            ranges=[]
            for k,rec in observed.items():
                pos,n,current=r.passages[k];start=max(0,prefix-pos);end=min(n,r.full.length-32-pos)
                if end<=start:continue
                ranges.append((pos+start,pos+end));count+=end-start
                if rec[0]==current:
                    self.exact+=end-start;continue
                src=rec[3].hex();target=r.full.prompt.hex();uid=key(k,src,target)
                v=self.multiplicity.setdefault(uid,np.zeros(n,dtype=np.int32));v[start:end]+=1
                self.pairs.setdefault(uid,[k,src,target,n])
            ranges.sort();assert all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:]))
        assert self.work[-1][1]==count
        return action


def make(trajectory_only=False):
    frozen=read(OUT/'on-policy-final-paths.json');locked=frozen['arms']['25'];assert all(r['verified_arrivals']==34987 for r in locked.values())
    facts,_=past_facts();raw=read_records(SOURCE);lengths=source_lengths(read(OUT/'rag-residency.json'));ww=weights(raw,lengths)['clipped_length']
    ts=[int(r['timestamp']) for r in raw];span=ts[-1]-ts[0];lookup={};hx={};events=[]
    for rec in raw:
        r=request(rec,lengths);events.append(r);v=(r.full.length,[k for ks in rec['hash_ids'].values() for k in ks if lengths[k]>0],{k:a for k,(a,n,z) in r.passages.items()})
        lookup[r.full.prompt]=v;hx[r.full.prompt.hex()]=v
    title,comp,full=renderer(hx,lengths);model=training();ids={id(r):i for i,r in enumerate(events)};states=[]
    for arm in ('context','history'):
        simulator=Flow if trajectory_only else Meter
        states.append(simulator(65536,'remaining','clipped_length',25,100*sum(ww),50*span,lookup=lookup,arm=arm,facts=facts,views=(title,comp,full,hx),model=model,ordinal_of=ids))
    for i,r in enumerate(events):
        for s in states:s.arrive(r,i,ts[i]-ts[0],ww[i])
    for s in states:
        res=s.result(span,len(raw));assert res['event_sha256']==locked[s.arm]['path'] and fingerprint(s.route)==locked[s.arm]['routes'] and not s.missing
    ctx,hist=states
    if trajectory_only:
        baseline=read(OUT/'on-policy-results.json')['groups']['25']
        work=np.array(hist.work)-np.array(ctx.work)
        changed=np.array(ctx.route)!=hist.route
        sources=np.array(hist.path_evidence)!=ctx.path_evidence
        assert int(changed.sum())==baseline['different_worker'] and int(sources.sum())==baseline['different_cache_sources']
        assert (-work.sum(axis=0)).tolist()==baseline['context_minus_history_coverage']
        assert int(np.flatnonzero(changed)[0])==baseline['first_different']
        assert np.count_nonzero(work[:,1])==baseline['different_reusable_coverage']
        blocks=[]
        for i in range(0,len(raw),128):
            ex=min(i+128,len(raw))
            blocks.append(dict(start=i,end_exclusive=ex,route_changes=int(changed[i:ex].sum()),source_changes=int(sources[i:ex].sum()),
                exact_prefix_delta=int(work[i:ex,0].sum()),raw_candidate_delta=int(work[i:ex,1].sum()),
                changed_coverage=int(np.count_nonzero(work[i:ex,1]))))
        return dict(paths=digest(OUT/'on-policy-final-paths.json'),first_ordinal=baseline['first_different'],arrivals=len(raw),blocks=blocks)
    delta=np.sum(hist.work,axis=0)-np.sum(ctx.work,axis=0);ordinary=int(delta[0]);exact=hist.exact-ctx.exact;weights_={};pairs={}
    ids=set(ctx.multiplicity)|set(hist.multiplicity)
    for uid in sorted(ids):
        v=hist.multiplicity.get(uid,0)-ctx.multiplicity.get(uid,0)
        if not np.any(v):continue
        s=hist.pairs.get(uid) or ctx.pairs[uid];weights_[uid]=v
        pairs[uid]=dict(component=s[0],origin=s[1],target=s[2],n=s[3],origin_size=hx[s[1]][0],target_size=hx[s[2]][0],
                        start_origin=hx[s[1]][2][s[0]],start_target=hx[s[2]][2][s[0]],positive=int(v.clip(0).sum()),negative=int((-v).clip(0).sum()))
    raw_total=ordinary+exact+sum(v['positive']-v['negative'] for v in pairs.values());assert raw_total==int(delta[1])==-36193
    ROOT.mkdir(exist_ok=True);wt=ROOT/'signed.npz';np.savez_compressed(wt,**weights_)
    lookup_path=ROOT/'parts.json.gz';needed={h for r in pairs.values() for h in (r['origin'],r['target'])}
    atomic_json(lookup_path,{h:hx[h][1] for h in sorted(needed)})
    return dict(protocol=digest(PROTO),paths=digest(OUT/'on-policy-final-paths.json'),arrivals=len(raw),exact_prefix_delta=ordinary,
                exact_passage_delta=exact,all_pass_delta=raw_total,raw_unique_pairs=len(ids),net_pairs=len(weights_),pairs=pairs,
                private_weights=digest(wt),private_components=digest(lookup_path))


if __name__=='__main__':
    d=make();atomic_json(POP,d);print('raw/net pairs',d['raw_unique_pairs'],d['net_pairs'],'ordinary',d['exact_prefix_delta'],'causal exact',d['exact_passage_delta'])
