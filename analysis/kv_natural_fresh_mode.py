"""Follow a fixed cache path, measure only prior verification, and seal prospective mode choices."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile

import numpy as np
from analysis.kv_cache_residency import BLOCK,Event,digest,read
from analysis.kv_long_agent_external import keep,matching
from analysis.kv_long_agent_policy import COHORT as ORIGINAL_POLICY
from analysis.kv_long_agent_replication import PUB as SCREEN
from analysis.kv_natural_anchor_service import ROOT as TIMED
from analysis.kv_natural_count_calibration import FIT,features
from analysis.kv_natural_executor_calibration import SEAL as FIRST
from analysis.kv_natural_high_reuse import SEAL as HIGH
from analysis.kv_natural_output_quality import collect,submit
from analysis.kv_natural_path_oracle import CacheState
from analysis.kv_natural_tool_stream_inputs import ROOT as STREAM,parse
from analysis.kv_overnight_screen import DIRS,OUT,PRIVATE,atomic_json,fingerprint,private_rows
from analysis.kv_rag_transfer_eval import pred
from analysis.kv_selective_work import TAU

STAGE='natural-fresh-mode'
PROTO=OUT/(STAGE+'-protocol.md')
PAST=STAGE+'-history'
TARGET=STAGE+'-target'
DESIGN=OUT/(PAST+'-design.json')
LOCK=OUT/(STAGE+'-decisions.json')
TEST=OUT/(TARGET+'-design.json')


def sel():
    base=set()
    for d in ['natural-tool-path-design.json','natural-persistence-design.json']:
        base.update(read(OUT/d)['segments'])
        base.update(x['segment'] for x in read(OUT/d)['audited'])
    return [min((p.stem for p in SCREEN.glob(f'{s:02}-*.json') if p.stem not in base),
                key=lambda t:fingerprint('mode-transfer-unseen-segments-v1',t)) for s in range(12)]


def scan(arg):
    tag,banned,unitban=arg
    path=Path('..')/DIRS[int(tag[:2])]/('shard'+str(int(tag[:2]))+'.parquet')
    summary=parse(int(tag[:2]),int(tag[3:]),path)
    packet=private_rows(STREAM/(tag+'.json.gz'))
    st=CacheState();out=[];counts=defaultdict(int)
    for i,j in enumerate(packet['orders']['8']):
        x=packet['records'][j]
        e=Event(x[0],'background',x[1],tuple(x[2]),x[3],x[4],x[5],False)
        w,_,pre,orig=st.options(e,i,0,set())
        o=orig[w]
        n=e.size-32
        repo=e.task.rsplit('-',1)[0]
        if (e.span and e.length>=2048 and max(pre)==0 and sum(v is not None for v in orig)==1 and o and
            o[1] and len({o[0],o[1],e.prompt})==3 and st.seen[w].get(e.span)==n):
            counts['single']+=1
            if repo in banned or e.span in unitban:counts['excluded_source']+=1
            elif n/e.length < .2:counts['fraction_impossible']+=1
            else:
                assert all(v in packet['views'] for v in [o[0],o[1],e.prompt])
                h=fingerprint(tag,e.span,o[0],o[1]);k=fingerprint(h,e.prompt)
                out.append(dict(id=k,prior=h,tag=tag,ordinal=i,unit=e.span,repo=repo,origin=o[0],last=o[1],
                                target=e.prompt,N=e.length,length=n))
        # The affiliation path and history validity depend on structural state, never the return value.
        st.transition(e,w,pre[w],o,lambda *unused:0)
    return tag,dict(segment_sha=summary['private'],arrivals=summary['arrivals'],counts=dict(counts),rows=out)


def prepare_history():
    original=read(ORIGINAL_POLICY)['rows']
    matched=matching()[0]
    banned=original+matched+read(FIRST)['rows']+read(HIGH)['rows']
    tags=sel()
    with ProcessPoolExecutor(max_workers=3) as pool:
        segments=dict(pool.map(scan,[(t,{r['repo'] for r in banned},{r['unit'] for r in banned}) for t in tags]))
    src=OUT/(STAGE+'-population.json')
    keep(src,dict(protocol=digest(PROTO),segments=segments,n_banned_repos=len({r['repo'] for r in banned})))
    hist={r['prior']:r for s in segments.values() for r in s['rows']}
    keys=sorted(hist,key=lambda k:fingerprint('fresh-mode-prior-cap-v1',k))[:180]
    kept=[{k:v for k,v in hist[h].items() if k in ('tag','length','origin','last','unit','prior')} for h in keys]
    keep(DESIGN,dict(population=digest(src),protocol=digest(PROTO),rows=kept,eligible_prior_pairs=len(hist)))
    save_packet(PAST,DESIGN,kept,True)
    print('new geometry',sum(s['arrivals'] for s in segments.values()),'eligible occurrences',sum(len(s['rows']) for s in segments.values()),'history pairs',len(kept),'out of',len(hist),flush=True)


def save_packet(stage,seal,rows,past,*,stream=STREAM,publication=OUT):
    if not rows:return
    root=PRIVATE/stage;root.mkdir(exist_ok=True)
    inputs={}
    for t in sorted({r['tag'] for r in rows}):
        v=private_rows(stream/(t+'.json.gz'))['views']
        for r in rows:
            if r['tag']!=t:continue
            key=r['prior'] if past else r['id']
            inputs[key]=dict(id=key,length=r['length'],origin=v[r['origin']],target=v[r['last' if past else 'target']])
    ordered=[inputs[r['prior' if past else 'id']] for r in rows]
    atomic_json(root/'probe.json.gz',dict(design=digest(seal),cases=ordered,tau=TAU))
    files=['kv_packed_prefill.py','kv_executor.py']
    if past:
        files+=['kv_long_context_labels.py','kv_prior_fraction.py']
    else:
        files+=['kv_sdpa_upper.py','kv_anchor_service.py','kv_anchor_attention.py']
    for n in files:
        p=TIMED/n if (TIMED/n).exists() else Path('harness')/n
        copyfile(p,root/n)
    sh=(TIMED/'submit.sbatch').read_text().replace('kv_anchor_service.py','kv_prior_fraction.py' if past else 'kv_anchor_service.py')
    (root/'submit.sbatch').write_text(sh)
    lines=[f'{digest(root/n)}  {n}' for n in ['probe.json.gz','submit.sbatch',*files]]
    lines.extend(l for l in (TIMED/'checksums').read_text().splitlines() if '  model/' in l)
    (root/'checksums').write_text('\n'.join(lines)+'\n')
    copyfile(root/'checksums',publication/(stage+'-inputs.sha256'))


def trial_paths(stage):
    past=stage+'-history'
    target=stage+'-target'
    return (OUT/(stage+'-protocol.md'),past,target,OUT/(past+'-design.json'),
            OUT/(stage+'-decisions.json'),OUT/(target+'-design.json'))


def decisions(stage=STAGE):
    proto,past,target,design,lock,test=trial_paths(stage)
    population=read(OUT/(stage+'-population.json'))
    chosen=read(design)['rows']
    history={}
    if chosen:
        raw=read(OUT/(past+'-raw.json'))
        assert raw['design']==digest(design)
        for e,r in zip(chosen,raw['rows'],strict=True):
            assert e['prior']==r['id'] and e['length']==r['n'] and 0<=r['failed']<=r['n']
            history[r['id']]=r
    # Use the same predictor transform as the one-resident queue experiments.
    from analysis.kv_online_context_policy import context
    from analysis.kv_rag_transfer_eval import meta
    from analysis.kv_rag_attention_transport import ratios
    fitted=read(FIT)['models'];arms=('metadata','history','carry');recorded={}
    for tag,s in population['segments'].items():
        es=[r for r in s['rows'] if r['prior'] in history]
        if not es:continue
        views=private_rows(STREAM/(tag+'.json.gz'))['views']
        for r in es:
            k=r['id']
            if k in recorded:
                recorded[k]['ordinals'].append(r['ordinal']);continue
            o,h,z=[views[r[a]] for a in ['origin','last','target']]
            e=dict(length=r['length'],views=dict(A=o,B=o,A2=h,B2=h,Z=z))
            def prefix(v):return tuple(v['tokens'][:v['start']])
            oc=context(prefix(z),prefix(o));pc=context(prefix(z),prefix(h))
            n=r['length'];frac=history[r['prior']]['failed']/n
            x=np.r_[meta(e)[0],np.log(ratios(e)[0]),oc,pc,np.log1p([n,len(z['tokens']),z['start'],len(o['tokens']),o['start'],len(h['tokens']),h['start']])]
            estimates={a:n/r['N']*(1-float(np.clip(pred(fitted[a],v),0,1))) for a,v in [('metadata',x),('history',np.r_[x,frac,frac*pc[0]])]}
            estimates['carry']=(1-frac)*n/r['N']
            recorded[k]=dict(r,ordinals=[r['ordinal']],predicted=estimates,choices={a:int(estimates[a]>=.20) for a in arms})
    groups={'primary':[],'secondary':[]}
    for k,r in recorded.items():
        a=r['choices']
        if a['metadata']!=a['history']:groups['primary'].append(k)
        elif any(a.values()):groups['secondary'].append(k)
    sel={g:sorted(ks,key=lambda k:fingerprint('prospective-mode-hardware',k))[:8 if g=='primary' else 4] for g,ks in groups.items()}
    covered=sum(len(r['ordinals']) for r in recorded.values())
    keep(lock,dict(protocol=digest(proto),past=digest(design),model=digest(FIT),
         history_measurement=digest(OUT/(past+'-raw.json')) if chosen else None,
         conditional_inclusions={g:len(sel[g])/len(ks) if ks else 1 for g,ks in groups.items()},
         original=sum(s['arrivals'] for s in population['segments'].values()),covered=covered,
         rows=list(recorded.values()),groups=groups,selected=sel))
    rows=[dict(recorded[k],panel=g) for g,ks in sel.items() for k in ks]
    keep(test,dict(protocol=digest(proto),decision=digest(lock),rows=rows))
    save_packet(target,test,rows,False)
    print('eligible tested appearances',covered,'eligible unique targets',len(recorded),'alerting cases',{k:len(v) for k,v in groups.items()},'selected',len(rows),flush=True)


def price(stage_name=STAGE):
    _,past,target,design,lock,test=trial_paths(stage_name)
    l=read(lock);sel=read(test)['rows'];stage=read(design)
    tested={};population=read(OUT/(stage_name+'-population.json'))
    if sel:
        raw=read(OUT/(target+'-raw.json'))
        assert raw['design']==digest(test)
        for s,r in zip(sel,raw['rows'],strict=True):
            assert r['N']==s['N'] and r['n']==s['length'] and r['id']==s['id']
            assert all(len(v)==8 and min(v)>0 for v in r['timing'].values())
            med={k:float(np.median(v)) for k,v in r['timing'].items()}
            deltas=[a-b for a,b in zip(r['timing']['dense'],r['timing']['anchor'],strict=True)]
            tested[s['id']]=dict(medians=med,anchor_saved_ms=med['dense']-med['anchor'],panel=s['panel'],
                accepted_upper=r['n']-r['failed']['upper'],accepted_anchor=r['n']-r['failed']['anchor'],
                mask_revisions=r['flip'],quality=r['quality'],paired_repeat_range_ms=[min(deltas),max(deltas)],
                eager_hash=r['hash']['upper'],anchor_hash=r['hash']['anchor'],repo=s['repo'],N=r['N'])
    p1=len(stage['rows'])/stage['eligible_prior_pairs'] if stage['eligible_prior_pairs'] else 1
    by_prior={r['prior']:r.get('inclusion',p1) for r in stage['rows']}
    summaries={}
    for a in ['metadata','history','carry']:
        total=0;exposures=0;weighted_total=0
        for s in sel:
            n=len(s['ordinals'])*s['choices'][a]
            gain=tested[s['id']]['anchor_saved_ms'];p2=l['conditional_inclusions'][s['panel']]
            total+=gain*n/p2;exposures+=n/p2;weighted_total+=gain*n/(p2*by_prior[s['prior']])
        summaries[a]=dict(covered_estimated_saving_ms_over_dense=total,estimated_saving_ms_per_original_arrival=weighted_total/l['original'],
                          covered_estimated_reuse_actions=exposures)
    dif=summaries['history']['estimated_saving_ms_per_original_arrival']-summaries['metadata']['estimated_saving_ms_per_original_arrival']
    result=dict(decisions=digest(lock),receipt=digest(OUT/(target+'-raw.json')) if sel else None,
                past_inclusion=p1,original=l['original'],covered=l['covered'],population_eligible=sum(len(s['rows']) for s in population['segments'].values()),
                per_case=tested,arms=summaries,ms_saved_history_over_metadata_per_original_arrival=dif)
    if 'strata' in stage:
        result['prior_sampling_strata']=stage['strata']
    keep(OUT/(stage_name+'-results.json'),result)
    print('mode results',l['original'],l['covered'],len(tested),summaries,dif,flush=True)


def acquire(which):
    past=which=='history'
    stage=PAST if past else TARGET
    seal=DESIGN if past else TEST
    if read(seal)['rows']:
        submit(PRIVATE/stage,stage,4 if past else 5)
    else:print('no observations require hardware')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','prior','get-prior','decisions','target','get-target','price'])
    m=p.parse_args().mode
    {'prepare':prepare_history,'prior':lambda:acquire('history'),'target':lambda:acquire('target'),'decisions':decisions,'price':price,
     'get-prior':lambda:collect(PRIVATE/PAST,PAST,DESIGN,'prior.json'),'get-target':lambda:collect(PRIVATE/TARGET,TARGET,TEST,'anchor.json')}[m]()
