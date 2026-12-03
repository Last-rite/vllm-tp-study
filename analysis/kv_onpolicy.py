"""Reconstruct causal policy-specific queue and cache paths, requesting only genuinely completed missing verifications."""
import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
from collections import Counter
import numpy as np
from analysis.kv_cache_residency import read,digest,BLOCK
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_joint_opportunity import weights
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint,private_rows
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_online_context_policy import features,fraction_features
from analysis.kv_trace_census import Census,COHORT,renderer
from analysis.kv_trace_census_policy import FIT as CENSUS_FIT
from analysis.kv_rag_attention_transport import independent
from analysis.kv_rag_transfer_eval import cases,pred,fit_model,select
from analysis.kv_rag_resident_changes import SOURCE,request,read_records
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'on-policy-protocol.md'
ROOT=PRIVATE/'on-policy'
TAU=read(OUT/'rag-fit-lock.json')['arms']['development_median']['threshold']


def key(k,origin,old):return fingerprint('on-policy-prior-v1',k,origin,old)


def training():
    old=cases()+independent();out={};truth={}
    for name in ('rag','transport'):
        with np.load(OUT/(name+'-device-reveal-scores.npz')) as f:
            for n in f.files:truth[n]=float(np.mean(f[n]>TAU))
    with np.load(OUT/'row-history-device-history-scores.npz') as h:
        for e in old:
            d=features(e,h,TAU);uid=e['id'];out[uid]=(d['context'],d['context_history'],truth[uid+'/A']-truth[uid+'/B'])
    @lru_cache(maxsize=None)
    def group(ids):
        y=[out[k][2] for k in ids]
        return [fit_model([out[k][col] for k in ids],y,False) for col in (0,1)]
    def model(k,sid,title):
        ids=tuple(e['id'] for e in old if e['passage']!=k and e['session_sha256']!=sid and e['article_sha256']!=title)
        assert len(ids)>=48
        return group(ids)
    return model


def past_facts():
    c=read(COHORT);p=OUT/'census-device-history-scores.npz';proof=read(OUT/'census-device-history-accounting.json')
    assert digest(p)==proof['scores_sha256'];observed={};files={p.name:digest(p)}
    def register(k,count):
        assert observed.setdefault(k,int(count))==count
    with np.load(p) as f:
        for g in c['groups'].values():
            for r in g['rows']:
                for w in 'AB':
                    k=key(r['component'],r['sources'][w],r['sources'][w+'2']);register(k,np.count_nonzero(f[r['uid']+'/'+w][:,0]>TAU))
    for rc in sorted(OUT.glob('path-*-device-history-accounting.json')):
        name=rc.name.removesuffix('-device-history-accounting.json');stage=name+'-device-history'
        counts=OUT/(stage+'-scores.npz');receipt=read(rc);manifest=OUT/(name+'-needs.json')
        assert digest(counts)==receipt['scores_sha256'] and receipt['inputs']==digest(OUT/(stage+'-inputs.sha256'))
        bundle=private_rows(stage_dir('history',name)/'probe.json.gz');roster=read(manifest)
        assert [r['id'] for r in bundle['cases']]==[r['id'] for r in roster['rows']]
        files[counts.name]=digest(counts)
        with np.load(counts) as f:
            assert set(f.files)=={r['id']+'/A' for r in roster['rows']}
            for r in roster['rows']:register(r['id'],np.count_nonzero(f[r['id']+'/A']>TAU))
    # This independent study uses the identical source rendering and physically measured *past* pairs.
    other=OUT/'asym-device-history-accounting.json'
    if other.exists():
        c=read(OUT/'asymmetric-cache-cohort.json');scores=OUT/'asym-device-history-scores.npz'
        assert digest(scores)==read(other)['scores_sha256']
        from analysis.kv_asym_policy import pair
        with np.load(scores) as f:
            for g in c['groups'].values():
                for sample in g['samples'].values():
                    for e in sample['rows']:
                        for slot in e['slots']:
                            if slot['prior'] is None:continue
                            o=c['views'][slot['origin']];q=c['views'][slot['prior']]
                            vals=f[pair(slot['origin'],slot['prior'])+'/A']
                            assert o['k']==q['k']==slot['k'] and vals.shape==(slot['n'],)
                            register(key(slot['k'],o['h'],q['h']),np.count_nonzero(vals>TAU))
        files[scores.name]=digest(scores)
    return observed,files


class Flow(Census):
    def __init__(self,*args,arm,facts,views,model,ordinal_of,certify=False,**kwargs):
        super().__init__(*args,**kwargs);self.arm=arm;self.facts=facts;self.views=views;self.model=model;self.ordinal_of=ordinal_of;self.certify=certify
        self.missing={};self.events_used=[];self.proof_count=0;self.rows=[];self.route=[];self.work=[];self.path_evidence=[]
    def complete(self,r,action):
        self.completed_ordinal=self.ordinal_of[id(r)]
        super().complete(r,action)
    def publish_observation(self,worker,component,generation,observation):
        super().publish_observation(worker,component,generation,observation)
        if len(generation)==4:generation.append(None)
        generation[4]=(self.completed_ordinal,worker,component,generation[3],observation[0])
    def dispatch(self,r,i):
        dw,w,hit,observed=super().dispatch(r,i)
        d=self.examples[-1] if self.examples and self.examples[-1]['ordinal']==i else None
        if d and self.arm!='reference':
            k=d['component'];s=d['sources'];n=d['length'];title,component,full,lookup=self.views
            uid=fingerprint('census-view-v1',k,s)
            v={role:dict(tokens=full(h),start=lookup[h][2][k]) for role,h in s.items()}
            assert all(view['tokens'][view['start']:view['start']+n]==component(k) for view in v.values())
            e=dict(id=uid,length=n,views=v);frac=[];unknown=[];proofs=[];unknown_workers=[]
            for worker,role in enumerate('AB'):
                rec=self.origins[worker][k];op,actual_worker,actual_k,source,old=rec[4]
                assert op<i and (actual_worker,actual_k)==(worker,k) and source.hex()==s[role] and old.hex()==s[role+'2'] and old!=r.full.prompt
                proofs.append(op)
                identifier=key(k,s[role],s[role+'2'])
                if self.arm=='history' and identifier not in self.facts:
                    unknown.append(identifier);unknown_workers.append(worker);self.missing[identifier]=dict(id=identifier,component=k,origin=s[role],prior=s[role+'2'])
                frac.append(self.facts.get(identifier,0)/n if self.arm=='history' else 0.)
            self.proof_count+=2
            m=self.model(k,d['session'],title(k));input_=fraction_features(e,frac);_,fallback=signed_input(e)
            use_history=self.arm=='history' and not unknown;which='context_history' if use_history else 'context'
            w=select(float(pred(m[int(use_history)],input_[which])),fallback)
            corner_gaps=[]
            certified=False
            if self.certify and unknown:
                for endpoints in product((0.,1.),repeat=len(unknown_workers)):
                    values=frac.copy()
                    for j,vv in zip(unknown_workers,endpoints):values[j]=vv
                    z=fraction_features(e,values)['context_history']
                    corner_gaps.append(float(pred(m[1],z)))
                admissible={select(value,fallback) for value in corner_gaps}
                if len(admissible)==1:
                    w=admissible.pop();certified=True
            hit=self.prefix_blocks[w]>0 and self.prefix_blocks[w]==r.full.usable
            observed={c:self.origins[w][c] for c in r.passages if c in self.origins[w]}
            self.rows.append(dict(ordinal=i,uid=uid,session=d['session'],component=k,worker=w,reference_worker=d['ref'],sources=s,
                                  prior_ordinals=proofs,missing=unknown,n=n,**(dict(certified=certified,corner_gaps=corner_gaps) if self.certify else {})))
        pref=self.prefix_blocks[w]*BLOCK;pieces=[]
        if observed and not hit:
            for k in observed:
                pos,n,_=r.passages[k];start=max(pref,pos);end=min(pos+n,r.full.length-32)
                if end>start:pieces.append((start,end))
        pieces.sort();end=pref;covered=pref
        for start,stop in pieces:
            covered+=max(0,stop-max(end,start));end=max(end,stop)
        assert 0<=covered<=r.full.length
        self.route.append(w);self.work.append((pref,covered,int(hit)))
        self.path_evidence.append(fingerprint('sources',[(k,g[3].hex(),g[1][0].hex() if g[1] else None) for k,g in sorted(observed.items())]))
        return dw,w,hit,observed


def simulate(panel,index,certify=False):
    facts,receipts=past_facts();records=read_records(SOURCE);lengths=source_lengths(read(OUT/'rag-residency.json'))
    weights_=weights(records,lengths)['clipped_length'];ts=[int(r['timestamp']) for r in records];span=ts[-1]-ts[0]
    events=[];lookup={};hexed={}
    for raw in records:
        r=request(raw,lengths);events.append(r);parts=[k for group in raw['hash_ids'].values() for k in group if lengths[k]>0]
        v=(r.full.length,parts,{k:a for k,(a,n,c) in r.passages.items()});lookup[r.full.prompt]=v;hexed[r.full.prompt.hex()]=v
    title,component,full=renderer(hexed,lengths);model=training();ids={id(r):i for i,r in enumerate(events)};out={};missing={}
    refs=read(COHORT)['groups'];source=read(OUT/'trace-census-lock.json')['arms']
    for p in ((70,95) if panel=='main' else (25,)):
        rates={};names=('reference','context','history')
        states=[Flow(65536,'remaining','clipped_length',p,100*sum(weights_),2*p*span,lookup=lookup,arm=name,facts=facts,views=(title,component,full,hexed),model=model,ordinal_of=ids,certify=certify) for name in names]
        for i,r in enumerate(events):
            for state in states:state.arrive(r,i,ts[i]-ts[0],weights_[i])
        for s in states:
            result=s.result(span,len(events));missing.update(s.missing)
            if s.arm=='reference':assert result['event_sha256']==refs[str(p)]['path'] and len(s.examples)==refs[str(p)]['n']
            rates[s.arm]=dict(path=result['event_sha256'],routes=fingerprint(s.route),eligible=len(s.examples),rows=s.rows,work=np.sum(s.work,axis=0).tolist(),
                              missing=len(s.missing),prior_proofs=s.proof_count,completed=sum(s.released),stale_generations=s.count['stale_completion'])
        ctx,hist=states[1:];dif=np.flatnonzero(np.array(ctx.route)!=hist.route)
        out[str(p)]=dict(arms=rates,rank_disagreements=len(dif),first_rank_divergence=int(dif[0]) if len(dif) else None,
            future_source_disagreements=sum(a!=b for a,b in zip(ctx.path_evidence,hist.path_evidence)),
            context_vs_history_work=(np.sum(ctx.work,axis=0)-np.sum(hist.work,axis=0)).tolist(),
            differing_requests_with_raw_coverage_change=sum(a[1]!=b[1] for a,b in zip(ctx.work,hist.work)))
    code=digest(Path(__file__));tag=f'path-{panel}{index}'
    result=dict(protocol=digest(PROTO),program=code,fact_sources=receipts,rates=out,missing=len(missing),closed=not missing)
    if certify:
        result['exact_policy_until']={k:min((r['ordinal'] for r in v['arms']['history']['rows'] if r['missing'] and not r['certified']),default=34987) for k,v in out.items()}
        result['decision_certificates']={k:sum(r['certified'] for r in v['arms']['history']['rows']) for k,v in out.items()}
        atomic_json(OUT/(tag+'-identified.json'),result);print('identified',result['exact_policy_until'],result['decision_certificates']);return
    if missing:
        rows=sorted(missing.values(),key=lambda r:r['id']);already=sum(len(read(f)['rows']) for f in OUT.glob('path-*-needs.json') if f.name!=tag+'-needs.json')
        rc=list(OUT.glob('path-*-device-history-accounting.json'))
        if len(rc)>=3 or already+len(rows)>800 or index>3:
            result['capped_missing']=rows
            result['history_batch_capacity_reached']=True
            atomic_json(OUT/(tag+'-replay.json'),result)
            print(panel,index,'history cap reached; missing',len(rows),'verified prefix',
                  {k:min((d['ordinal'] for d in x['arms']['history']['rows'] if d['missing']),default=34987) for k,x in out.items()})
            return
        cases_=[]
        for r in rows:
            k=r['component'];n=lengths[k];v={}
            for role,h in (('A',r['origin']),('B',r['origin']),('A2',r['prior'])):
                v[role]=dict(tokens=full(h),start=hexed[h][2][k])
            v['B2']=None;cases_.append(dict(id=r['id'],length=n,views=v))
        atomic_json(OUT/(tag+'-needs.json'),dict(protocol=digest(PROTO),rows=rows,previous=receipts))
        prepare_inputs('history',cases_,tag)
    atomic_json(OUT/(tag+'-replay.json'),result)
    print(panel,index,'missing',len(missing),[(k,v['rank_disagreements'],v['first_rank_divergence']) for k,v in out.items()],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('panel',choices=('main','light'));ap.add_argument('round',type=int,choices=range(1,5));ap.add_argument('--certify',action='store_true');a=ap.parse_args()
    simulate(a.panel,a.round,a.certify)
