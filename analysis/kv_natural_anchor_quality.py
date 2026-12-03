"""Check the fast receiver's row decisions, teacher-forced distributions and generated continuations."""
import argparse
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_long_agent_external import keep,observations
from analysis.kv_natural_anchor_service import ROOT as TIMING
from analysis.kv_natural_decision_loss import LAYOUT,data,JOINT
from analysis.kv_natural_output_quality import ROOT as ORIGINAL,SEAL as PREV,submit,collect
from analysis.kv_overnight_screen import OUT,PRIVATE,private_rows,atomic_json
from analysis.kv_selective_work import TAU

STAGE='natural-anchor-quality';ROOT=PRIVATE/STAGE;SEAL=OUT/(STAGE+'-design.json');PROTO=OUT/(STAGE+'-protocol.md')


def prepare():
    first=read(PREV);rows=first['rows']
    keep(SEAL,dict(protocol=digest(PROTO),original=digest(PREV),rows=rows,strata=first['strata']))
    d=private_rows(ORIGINAL/'probe.json.gz');assert d['design']==digest(PREV)
    ROOT.mkdir(exist_ok=True);d['design']=digest(SEAL);atomic_json(ROOT/'probe.json.gz',d)
    names=['kv_anchor_quality.py','kv_anchor_attention.py','kv_natural_output_quality.py','kv_long_service.py','kv_packed_prefill.py','kv_executor.py']
    for k in names:
        p=ORIGINAL/k if (ORIGINAL/k).exists() else TIMING/k if (TIMING/k).exists() else Path('harness')/k
        copyfile(p,ROOT/k)
    sh=(ORIGINAL/'submit.sbatch').read_text().replace('kv_natural_output_quality.py','kv_anchor_quality.py')
    (ROOT/'submit.sbatch').write_text(sh)
    lines=[f'{digest(ROOT/k)}  {k}' for k in ['probe.json.gz','submit.sbatch',*names]]
    lines+= [l for l in (ORIGINAL/'checksums').read_text().splitlines() if '  model/' in l]
    (ROOT/'checksums').write_text('\n'.join(lines)+'\n');copyfile(ROOT/'checksums',OUT/(STAGE+'-inputs.sha256'))


def report():
    source=OUT/(STAGE+'-raw.json')
    raw=read(source);s=read(SEAL);assert raw['design']==digest(SEAL)
    _,obs=observations('reveal',LAYOUT,data,JOINT)
    parts=defaultdict(lambda:defaultdict(list));total=flips=0;controls=[]
    for r,case in zip(raw['rows'],s['rows'],strict=True):
        k=r['id'];assert k==case['id']
        for w in 'AB':
            v=r['arms'][w];history=obs[k+'/'+w]>TAU
            mask=np.unpackbits(np.frombuffer(bytes.fromhex(v['flags_hex']),dtype=np.uint8),bitorder='little',count=v['n'])
            assert len(history)==v['n'] and mask.sum()==v['failed']
            flips+=int((mask!=history).sum());total+=len(mask)
        if case['control']:controls.append(r['arms']['fresh'])
        for a in ('base','close_history','close_order'):
            v=r['arms']['AB'[case['choice'][a]]]
            parts[a][case['group']].append([v['equal_argmax']/8,v['extra_nll'],v['sum_kl']/8,float(v['greedy_equal']),
                                             v['common_prefix'],v['common_prefix']/r['dense_greedy_length']])
    keys=['top1','extra_nll_nats','kl_nats','identical_greedy','common_tokens','common_fraction']
    weights={g:v['eligible']/sum(x['eligible'] for x in s['strata'].values()) for g,v in s['strata'].items()}
    rng=np.random.default_rng(318511);ix={g:rng.integers(0,v['sample'],(10000,v['sample'])) for g,v in s['strata'].items()}
    stats={}
    for a,gs in parts.items():
        vv={g:np.asarray(xs) for g,xs in gs.items()};m=sum(weights[g]*v.mean(axis=0) for g,v in vv.items())
        b=sum(weights[g]*v[ix[g]].mean(axis=1) for g,v in vv.items())
        stats[a]=dict(metrics={k:dict(mean=float(m[i]),interval95=np.quantile(b[:,i],[.025,.975]).tolist()) for i,k in enumerate(keys)},
                      equal_count=int(sum(v[:,3].sum() for v in vv.values())))
    keep(OUT/(STAGE+'-results.json'),dict(raw=digest(source),design=digest(SEAL),mask_flags=total,flips=flips,arms=stats,controls=controls))
    print(total,flips,stats['close_history'],[x['greedy_equal'] for x in controls],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','submit','collect','report'])
    {'prepare':prepare,'submit':lambda:submit(ROOT,STAGE,6),'collect':lambda:collect(ROOT,STAGE,SEAL,'quality.json'),'report':report}[p.parse_args().mode]()
