"""Collect actual single-resident scenarios and price dense and selective execution symmetrically."""
import argparse,concurrent.futures
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_tool_stream_inputs import ROOT as STREAM,SEAL as INITIAL
from analysis.kv_natural_tool_stream_device import STAGE as OLD_DEVICE
from analysis.kv_natural_persistence_confirmation import DESIGN as INDEPENDENT,STAGE as NEW_DEVICE
from analysis.kv_one_resident_dispatch import run as sample
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint,private_rows
from analysis.kv_selective_work import TAU
from analysis.kv_natural_output_quality import submit as send,collect as fetch

STAGE='natural-executor-calibration';ROOT=PRIVATE/STAGE;SEAL=OUT/(STAGE+'-design.json');PROTO=OUT/(STAGE+'-protocol.md')


def prepare():
    tags=read(INITIAL)['segments']+read(INDEPENDENT)['segments']
    def get_examples(tag):sample(tag,tag in read(INDEPENDENT)['segments'],capture=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(get_examples,tags))
    ordered=sorted(tags,key=lambda t:fingerprint('one-resident-benchmark-wave',t));rosters={};used=set();tools=set();chosen=[]
    for t in ordered:
        es=read(PRIVATE/f'one-resident-service-{t}.json')['rows']
        uniq={fingerprint(t,r['origin'],r['target'],r['unit']):r for r in es}
        rosters[t]=sorted(((k,v) for k,v in uniq.items()),key=lambda kv:fingerprint('one-resident-benchmark-candidate',kv[0]))
    # Give each source segment one slot before offering a second, with alternating preferred size.
    for wave in range(2):
        for i,t in enumerate(ordered):
            if len(chosen)>=16:break
            available=[(k,v) for k,v in rosters[t] if v['repo'] not in used and v['unit'] not in tools]
            if not available:continue
            prior=[x for x in chosen if x['tag']==t]
            large=(prior[0]['length']<1024) if prior else bool(i%2)
            k,v=next(((k,v) for k,v in available if (v['length']>=1024)==large),available[0])
            used.add(v['repo']);tools.add(v['unit']);chosen.append(dict(id=k,tag=t,**v))
    assert len(chosen)>=8 and len(used)==len(chosen)
    priv=[];public=[]
    for r in chosen:
        t=r['tag'];p=private_rows(STREAM/(t+'.json.gz'));z=p['views'][r['target']];o=p['views'][r['origin']];u=r['unit'];ids=p['units'][u]
        dev=NEW_DEVICE if t in read(INDEPENDENT)['segments'] else OLD_DEVICE
        with np.load(OUT/(dev+'-scores.npz')) as f:accept=np.unpackbits(f[t+'/'+u][ids.index(r['target']),ids.index(r['origin'])],bitorder='little',count=r['length'])
        flags=np.packbits(1-accept,bitorder='little').tobytes()
        public.append(dict(r,N=len(z['tokens']),accepted=int(accept.sum()),failed_sha=sha256(flags).hexdigest()))
        priv.append(dict(id=r['id'],length=r['length'],target=z,origin=o))
    keep(SEAL,dict(protocol=digest(PROTO),rows=public,candidates={k:len(v) for k,v in rosters.items()},paths={t:read(PRIVATE/f'one-resident-service-{t}.json')['path'] for t in ordered}))
    ROOT.mkdir(exist_ok=True);atomic_json(ROOT/'probe.json.gz',dict(design=digest(SEAL),cases=priv,tau=TAU))
    src={'kv_natural_executor_calibration.py':Path('harness/kv_natural_executor_calibration.py'),'kv_packed_prefill.py':Path('harness/kv_packed_prefill.py'),
         'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py')}
    for name,s in src.items():copyfile(s,ROOT/name)
    sh=Path('scripts/nano5/path_census.sbatch').read_text().replace('kv_path_census.py','kv_natural_executor_calibration.py').replace('kv-path-census','kv-dense-reuse')
    (ROOT/'submit.sbatch').write_text(sh)
    names=['probe.json.gz',*src,'submit.sbatch'];spec=[f'{digest(ROOT/n)}  {n}' for n in names]
    spec.extend(l for l in (OUT.parent/'paired_executor/test-articles/run-513062/input-sha256').read_text().splitlines() if l.endswith(('  model/config.json','  model/model-00001-of-00005.safetensors')))
    (ROOT/'checksums').write_text('\n'.join(spec)+'\n');copyfile(ROOT/'checksums',OUT/(STAGE+'-inputs.sha256'))
    print('single-resident sample',len(chosen),[(r['tag'],r['N'],r['accepted']) for r in public])


def report():
    raw=OUT/(STAGE+'-raw.json');d=read(raw);design=read(SEAL);assert d['design']==digest(SEAL)
    rows=[];arms=d['arms']
    for r,t in zip(d['rows'],design['rows'],strict=True):
        assert r['id']==t['id'] and r['N']==t['N'] and r['n']==t['length']
        for a,v in r['flags'].items():assert v['failed']==r['n']-t['accepted'] and v['flags']==t['failed_sha']
        assert all(len(s)==10 for s in r['samples'].values())
        stats={a:np.median(s,axis=0).tolist() for a,s in r['samples'].items()}
        rows.append(dict(id=r['id'],tag=t['tag'],N=r['N'],n=r['n'],accepted=t['accepted'],median_ms=stats))
    groups={}
    for key,rs in [('all',rows),('small',[r for r in rows if r['n']<1024]),('large',[r for r in rows if r['n']>=1024])]:
        if not rs:continue
        gains={}
        for a in ('dense_eager','dense_sdpa','packed_aligned'):
            for b in ('packed_aligned','packed_shifted','packed_max_reuse'):
                delta=[r['median_ms'][a][0]-r['median_ms'][b][0] for r in rs]
                gains[b+'_over_'+a]=dict(ms=paired(delta),positive=sum(v>0 for v in delta),ratio=paired([100*v/r['median_ms'][a][0] for r,v in zip(rs,delta)]))
        groups[key]=dict(inputs=len(rs),mean_wall_ms={a:float(np.mean([r['median_ms'][a][0] for r in rs])) for a in arms},gains=gains)
    keep(OUT/(STAGE+'-results.json'),dict(raw=digest(raw),roster=digest(SEAL),rows=rows,summary=groups,
         dense_backends_top1_matches=sum(r['eager_sdpa_first_equal'] for r in d['rows']),actual_mask_flags_checked=2*sum(r['n'] for r in rows)))
    print('component dense/reuse',groups['all']['mean_wall_ms'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit','collect','report']);a=p.parse_args()
    {'prepare':prepare,'submit':lambda:send(ROOT,STAGE,9),'collect':lambda:fetch(ROOT,STAGE,SEAL,'timings.json'),'report':report}[a.action]()
