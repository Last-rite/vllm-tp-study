"""Freeze and evaluate observable decisions to invoke a faster receiver or choose fresh."""
import argparse
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_anchor_service import ROOT as SOURCE,STAGE as EXP
from analysis.kv_natural_executor_calibration import SEAL as ORIGINAL,STREAM
from analysis.kv_natural_high_forecast import LOCK as PREDICTIONS
from analysis.kv_natural_high_reuse import SEAL as HIGH
from analysis.kv_natural_output_quality import submit,collect
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows,fingerprint
from analysis.kv_selective_work import TAU

STAGE='natural-mode-policy'
ROOT=PRIVATE/STAGE
PROTO=OUT/(STAGE+'-protocol.md')
LOCK=OUT/(STAGE+'-decisions.json')
SEAL=OUT/(STAGE+'-design.json')
ARMS=('metadata','history','carry')


def lock():
    origin=read(ORIGINAL)['rows']+read(HIGH)['rows']
    banned={r['repo'] for r in origin}
    units={r['unit'] for r in origin}
    d=read(PREDICTIONS)
    raw_occ={}
    for tag in {r['tag'] for r in d['rows'] if r['panel']=='independent'}:
        src=read(PRIVATE/f'one-resident-service-{tag}.json')
        for e in src['rows']:
            raw_occ[fingerprint(tag,e['origin'],e['target'],e['unit'])]=dict(e,tag=tag)
    cases=defaultdict(list)
    excluded=0
    for r in d['rows']:
        if r['panel']!='independent':continue
        x=raw_occ[r['id']]
        if x['repo'] in banned or x['unit'] in units:
            excluded+=1
            continue
        cases[r['id']].append({a:int(r[a]>=.2) for a in ARMS})
    groups={'primary':[],'secondary':[]}
    for k,views in cases.items():
        if any(v['metadata']!=v['history'] for v in views):groups['primary'].append(k)
        elif any(any(v.values()) for v in views):groups['secondary'].append(k)
    picks={}
    for name,limit in [('primary',8),('secondary',4)]:
        picks[name]=sorted(groups[name],key=lambda k:fingerprint('natural-mode-20-v1',k))[:limit]
    relevant={k:dict(raw_occ[k],actions=cases[k]) for ks in groups.values() for k in ks}
    observed_tags=sorted({r['tag'] for r in d['rows'] if r['panel']=='independent'})
    arrivals=sum(read(OUT/'one-resident-dispatch'/f'{t}-8-70-50-6241.json')['N'] for t in observed_tags)
    keep(LOCK,dict(predictions=digest(PREDICTIONS),protocol=digest(PROTO),denominator=arrivals,
         excluded=excluded,remaining=sum(map(len,cases.values())),eligible_cases=len(cases),
         complete_groups=groups,selected=picks,rows=relevant))
    print(arrivals,excluded,len(cases),{k:len(v) for k,v in groups.items()}, {k:len(v) for k,v in picks.items()})


def prepare():
    plan=read(LOCK)
    kinds={k:tag for tag,ks in plan['selected'].items() for k in ks}
    if not kinds:
        print('All relevant choices agree on dense')
        return
    from analysis.kv_natural_high_reuse import STAGE as POP
    pop={r['id']:r for r in read(OUT/(POP+'-population.json'))['rows']}
    rows=[dict(pop[k],panel=v) for k,v in kinds.items()]
    keep(SEAL,dict(protocol=digest(PROTO),decisions=digest(LOCK),rows=rows))
    priv={}
    for tag in sorted({r['tag'] for r in rows}):
        views=private_rows(STREAM/(tag+'.json.gz'))['views']
        for r in rows:
            if r['tag']==tag:priv[r['id']]=dict(id=r['id'],length=r['length'],origin=views[r['origin']],target=views[r['target']])
    ROOT.mkdir(exist_ok=True)
    atomic_json(ROOT/'probe.json.gz',dict(design=digest(SEAL),tau=TAU,cases=[priv[r['id']] for r in rows]))
    sums=[]
    for line in (SOURCE/'checksums').read_text().splitlines():
        _,n=line.split('  ',1)
        if n.startswith('model/'):sums.append(line);continue
        if n!='probe.json.gz':copyfile(SOURCE/n,ROOT/n)
        sums.append(f'{digest(ROOT/n)}  {n}')
    (ROOT/'checksums').write_text('\n'.join(sums)+'\n')
    copyfile(ROOT/'checksums',OUT/(STAGE+'-inputs.sha256'))


def submit_if_qualified():
    gates=read(OUT/(EXP+'-results.json'))['groups']
    passed=(sum(v['wins'] for v in gates.values())>0 and sum(v['fresh_agrees'] for v in gates.values())==8
            and sum(v['agrees_dense'] for v in gates.values())>=7)
    if passed and SEAL.exists():submit(ROOT,STAGE,5)
    else:print('No hardware acquisition required',passed,SEAL.exists())


def report():
    plan=read(LOCK)
    priced={}
    if SEAL.exists():
        raw=read(OUT/(STAGE+'-raw.json'));assert raw['design']==digest(SEAL)
        for r,e in zip(raw['rows'],read(SEAL)['rows'],strict=True):
            assert r['id']==e['id'] and r['hash']['upper']==e['failed_sha']
            assert all(len(v)==8 for v in r['timing'].values())
            ts={a:float(np.median(v)) for a,v in r['timing'].items()}
            priced[r['id']]=dict(medians=ts,flip=r['flip'],quality=r['quality'],saving=ts['dense']-ts['anchor'])
    summaries={}
    for group,ids in plan['complete_groups'].items():
        selected=plan['selected'][group]
        arms={}
        for a in ARMS:
            values=[sum(o[a] for o in plan['rows'][k]['actions'])*priced[k]['saving'] for k in selected]
            arms[a]=sum(values)*len(ids)/len(selected) if selected else 0.
        summaries[group]=dict(unique=len(ids),timed=len(selected),estimated_saving_ms_vs_always_dense=arms)
    total={a:sum(v['estimated_saving_ms_vs_always_dense'][a] for v in summaries.values()) for a in ARMS}
    gain=total['history']-total['metadata']
    result=dict(plan=digest(LOCK),strata=summaries,per_case=priced,waived_observed_arrivals=plan['excluded'],
        measured_all_relevant=all(v['timed']==v['unique'] for v in summaries.values()),
        ms_saved_history_over_metadata=gain,ms_saved_history_over_metadata_per_original_arrival=gain/plan['denominator'])
    keep(OUT/(STAGE+'-results.json'),result);print(summaries,gain)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['lock','prepare','submit','collect','report'])
    mode=p.parse_args().mode
    {'lock':lock,'prepare':prepare,'submit':submit_if_qualified,
     'collect':lambda:collect(ROOT,STAGE,SEAL,'anchor.json'),'report':report}[mode]()
