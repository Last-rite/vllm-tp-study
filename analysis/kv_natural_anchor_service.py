"""Check the anchor-only receiver on CPU and measure it on two frozen H100 strata."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_high_reuse import ROOT as HIGH, SEAL as HIGH_DESIGN
from analysis.kv_natural_hybrid_executor import ROOT as ORIGINAL, SEAL as ORIGINAL_DESIGN
from analysis.kv_natural_output_quality import collect, submit
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, fingerprint, private_rows

STAGE = 'natural-anchor-service'
ROOT = PRIVATE / STAGE
SEAL = OUT / (STAGE + '-design.json')
PROTO = OUT / (STAGE + '-protocol.md')


def prepare():
    panels = [('ordinary',original,ORIGINAL) for original in sorted(read(ORIGINAL_DESIGN)['rows'],
             key=lambda r: fingerprint('anchor-cost-panel',r['id']))[:4]]
    panels.extend(('high',r,HIGH) for r in read(HIGH_DESIGN)['rows'][:4])
    assert len({r['repo'] for _,r,_ in panels}) == 8
    rows = [dict(r, panel=group) for group,r,_ in panels]
    keep(SEAL, dict(protocol=digest(PROTO), original=digest(ORIGINAL_DESIGN), high=digest(HIGH_DESIGN), rows=rows))
    packets = {folder:private_rows(folder/'probe.json.gz') for _,_,folder in panels}
    cases = [next(e for e in packets[folder]['cases'] if e['id']==r['id']) for _,r,folder in panels]
    assert packets[HIGH]['tau'] == packets[ORIGINAL]['tau']
    ROOT.mkdir(exist_ok=True)
    atomic_json(ROOT/'probe.json.gz', dict(design=digest(SEAL),cases=cases,tau=packets[HIGH]['tau']))
    sources = {n:ORIGINAL/n for n in ('kv_packed_prefill.py','kv_executor.py','kv_sdpa_upper.py')}
    for n in ('kv_anchor_service.py','kv_anchor_attention.py'):
        sources[n] = Path('harness')/n
    for n,p in sources.items():
        copyfile(p, ROOT/n)
    sh=(ORIGINAL/'submit.sbatch').read_text().replace('kv_natural_hybrid_executor.py','kv_anchor_service.py')
    (ROOT/'submit.sbatch').write_text(sh)
    lines = [f'{digest(ROOT/n)}  {n}' for n in ('probe.json.gz',*sources,'submit.sbatch')]
    lines.extend(l for l in (ORIGINAL/'checksums').read_text().splitlines() if '  model/' in l)
    (ROOT/'checksums').write_text('\n'.join(lines)+'\n')
    copyfile(ROOT/'checksums', OUT/(STAGE+'-inputs.sha256'))


def smoke():
    sys.path[:0] = [str(Path('harness').resolve()), str((ORIGINAL).resolve())]
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import kv_executor as ref
    from kv_packed_prefill import FIRST_UPPER, packed_prefill, prepare_reference
    from kv_anchor_attention import anchor_attention
    from kv_sdpa_upper import sdpa_upper
    torch.manual_seed(637412)
    torch.set_num_threads(1)
    prepare_reference()
    cfg=Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=8,
                    head_dim=16,num_attention_heads=4,num_key_value_heads=2)
    cfg._attn_implementation='eager'
    model=Qwen3ForCausalLM(cfg).eval()
    ids=(torch.randint(1,128,(68,))).tolist()
    match=[8,9,15,27,28,30,32]
    case=dict(tokens=ids, matched=match, anchors=list(range(36,68)))
    src=ids.copy()
    src[:8]=[3]*8
    helper=ref.Reference(model,FIRST_UPPER)
    donor=helper.donor_kv(dict(matched=match,donors={'D':dict(tokens=src,map={p:p for p in match})}),'D')
    rows=[]
    for forced in (None,list(range(68)),[j for j in range(68) if j not in match[::2]]):
        outputs=[]
        for using in (sdpa_upper,anchor_attention):
            with using(model):
                v,c,p,_,g=packed_prefill(model,case,donor,.0001,forced=forced)
            assert c.get_seq_length()==len(ids) and model.config._attn_implementation=='eager'
            outputs.append((v,p,g))
        (v,p,g),(tv,tp,tg)=outputs
        assert torch.equal(p,tp) and torch.allclose(v,tv,atol=2e-5,rtol=0)
        if g is not None:assert torch.allclose(g,tg,atol=1e-7,rtol=0)
        rows.append(dict(forced=forced is not None,active=len(p),logit_error=float((v-tv).abs().max()),
                         verifier_score_error=float((g-tg).abs().max()) if g is not None else None))
    keep(OUT/(STAGE+'-smoke.json'),dict(rows=rows,seed=637412,device='CPU FP32',torch=str(torch.__version__)))
    print(rows)


def report():
    raw=OUT/(STAGE+'-raw.json')
    d=read(raw)
    assert d['design']==digest(SEAL)
    rows=[]
    for r,e in zip(d['rows'],read(SEAL)['rows'],strict=True):
        assert r['id']==e['id'] and r['n']==e['length'] and r['N']==e['N']
        assert r['hash']['upper']==e['failed_sha'] and r['failed']['upper']==e['length']-e['accepted']
        assert all(len(ts)==8 for ts in r['timing'].values())
        rows.append(dict(id=r['id'],panel=e['panel'],N=r['N'],n=r['n'],accepted=e['accepted'],
                         medians={k:float(np.median(ts)) for k,ts in r['timing'].items()},
                         **{k:r[k] for k in ('flip','quality','failed','max_score_drift','mean_score_drift')}))
    groups={}
    for panel in ('ordinary','high'):
        rr=[r for r in rows if r['panel']==panel]
        diff=[r['medians']['dense']-r['medians']['anchor'] for r in rr]
        groups[panel]=dict(wins=sum(x>0 for x in diff),savings_ms=paired(diff),cases=len(rr),
            means_ms={arm:float(np.mean([r['medians'][arm] for r in rr])) for arm in rr[0]['medians']},
            flips=sum(r['flip'] for r in rr),flags=sum(r['n'] for r in rr),
            agrees_dense=sum(r['quality']['anchor']['same_top'] for r in rr),fresh_agrees=sum(r['quality']['anchor_fresh']['same_top'] for r in rr))
    keep(OUT/(STAGE+'-results.json'),dict(raw=digest(raw),design=digest(SEAL),groups=groups,rows=rows));print(groups)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','smoke','submit','collect','report'])
    mode=p.parse_args().mode
    {'prepare': prepare, 'smoke': smoke, 'submit':lambda:submit(ROOT,STAGE,5),
     'collect':lambda:collect(ROOT,STAGE,SEAL,'anchor.json'), 'report':report}[mode]()
