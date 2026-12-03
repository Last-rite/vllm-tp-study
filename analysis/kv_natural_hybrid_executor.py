"""Prepare and verify the held-constant upper-block attention backend comparison."""
import argparse
from pathlib import Path
from shutil import copyfile
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_executor_calibration import ROOT as PREV,SEAL as ORIGINAL
from analysis.kv_natural_output_quality import submit,collect
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint,private_rows

STAGE='natural-hybrid-executor';ROOT=PRIVATE/STAGE;SEAL=OUT/(STAGE+'-design.json');PROTO=OUT/(STAGE+'-protocol.md')


def prepare():
    orig=read(ORIGINAL);cases=sorted(orig['rows'],key=lambda r:fingerprint('hybrid-upper-executor-v1',r['id']))[:8]
    keep(SEAL,dict(original=digest(ORIGINAL),protocol=digest(PROTO),rows=cases))
    old=private_rows(PREV/'probe.json.gz');assert old['design']==digest(ORIGINAL)
    es={e['id']:e for e in old['cases']};ROOT.mkdir(exist_ok=True)
    atomic_json(ROOT/'probe.json.gz',dict(design=digest(SEAL),tau=old['tau'],cases=[es[r['id']] for r in cases]))
    src={'kv_natural_hybrid_executor.py':Path('harness/kv_natural_hybrid_executor.py'),'kv_sdpa_upper.py':Path('harness/kv_sdpa_upper.py'),
       'kv_packed_prefill.py':PREV/'kv_packed_prefill.py','kv_executor.py':PREV/'kv_executor.py'}
    for n,p in src.items():copyfile(p,ROOT/n)
    sh=(PREV/'submit.sbatch').read_text().replace('kv_natural_executor_calibration.py','kv_natural_hybrid_executor.py').replace('kv-dense-reuse','kv-hybrid')
    (ROOT/'submit.sbatch').write_text(sh)
    sums=[f'{digest(ROOT/n)}  {n}' for n in ['probe.json.gz',*src,'submit.sbatch']]
    sums.extend(l for l in (PREV/'checksums').read_text().splitlines() if '  model/' in l)
    (ROOT/'checksums').write_text('\n'.join(sums)+'\n');copyfile(ROOT/'checksums',OUT/(STAGE+'-inputs.sha256'))


def report(stage=STAGE,seal=SEAL):
    raw=OUT/(stage+'-raw.json');r=read(raw);s=read(seal);assert r['design']==digest(seal)
    rows=[]
    for x,e in zip(r['rows'],s['rows'],strict=True):
        assert x['id']==e['id'] and all(v==e['failed_sha'] for v in x['flags'].values()) and len(x['flags'])==2
        assert all(len(t)==10 for t in x['samples'].values())
        rows.append(dict(id=e['id'],N=e['N'],n=e['length'],accepted=e['accepted'],
              median_ms={a:np.median(ts,axis=0).tolist() for a,ts in x['samples'].items()},quality={a:x[a] for a in ['selective','fresh','vs_dense']}))
    pairs={}
    for a,b in [('dense_sdpa','eager_selective'),('eager_selective','sdpa_selective'),('dense_sdpa','sdpa_selective'),('dense_sdpa','sdpa_maximum'),('dense_sdpa','sdpa_fresh')]:
        diff=[v['median_ms'][a][0]-v['median_ms'][b][0] for v in rows]
        pairs[b+'_over_'+a]=dict(ms=paired(diff),wins=sum(x>0 for x in diff),percent=paired([100*v/rs['median_ms'][a][0] for v,rs in zip(diff,rows)]))
    val=dict(design=digest(seal),raw=digest(raw),rows=rows,means_ms={a:np.mean([x['median_ms'][a][0] for x in rows]) for a in r['arms']},paired=pairs,
             top1_agreement={a:sum(x['quality'][a]['same_top'] for x in rows) for a in ('selective','fresh','vs_dense')},
             mean_kl={a:np.mean([x['quality'][a]['kl'] for x in rows]) for a in ('selective','fresh','vs_dense')},mask_flags=sum(r['n'] for r in rows)*2)
    keep(OUT/(stage+'-results.json'),val);print(val['means_ms'],val['top1_agreement'],val['paired']['sdpa_selective_over_dense_sdpa'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit','collect','report']);a=p.parse_args().action
    {'prepare':prepare,'submit':lambda:submit(ROOT,STAGE,6),'collect':lambda:collect(ROOT,STAGE,SEAL,'hybrid.json'),'report':report}[a]()
