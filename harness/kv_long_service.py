"""Time the actual selective prefill on locked long prompts with matched same-donor controls."""
import gzip
import json
import os
from pathlib import Path
import time

import torch

import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference


def case_and_cache(model,reference,e):
    z=e['views']['Z'];n=len(z['tokens']);matched=list(range(z['start'],z['start']+e['length']))
    case=dict(tokens=z['tokens'],anchors=list(range(n-32,n)),matched=matched,donors={})
    for w in 'AB':
        v=e['views'][w];start=v['start']
        assert v['tokens'][start:start+e['length']]==z['tokens'][z['start']:z['start']+e['length']]
        case['donors'][w]=dict(tokens=v['tokens'],map={k:start+i for i,k in enumerate(matched)})
    return case,{w:reference.donor_kv(case,w) for w in 'AB'}


def dump(data):
    dest=Path('service.json');tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(dest)


@torch.inference_mode()
def main():
    assert os.environ['SLURM_JOB_ID'] and 'H100' in torch.cuda.get_device_name()
    assert not Path('service.json').exists()
    prepare_reference();model,_=ref.load_hf('model','cuda','bfloat16');reference=ref.Reference(model,FIRST_UPPER)
    assert model.config.num_hidden_layers==36
    with gzip.open('probe.json.gz','rt') as fh:payload=json.load(fh)
    tau=payload['threshold'];result=dict(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),rows=[])
    start_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
    start_event.record();end_event.record();torch.cuda.synchronize()
    for e in payload['families']:
        start=time.monotonic();case,donors=case_and_cache(model,reference,e)
        r=dict(id=e['id'],n=len(case['tokens']),control={},flags={},samples=[])
        if e['fresh_control']:
            d,c,_=ref.prefill(model,case['tokens']);del c
            lg,c,kept,_,_=packed_prefill(model,case,donors['A'],tau,forced=range(r['n']))
            r['control']=dict(same_first=int(lg.argmax())==int(d.argmax()),max_abs=float((lg-d).abs().max()),all_rows=len(kept)==r['n'])
            del c,d,lg
            if not (r['control']['same_first'] and r['control']['all_rows']):
                result['failed_control']=r;dump(result);raise ValueError('all-fresh control')
        for w in 'AB':
            out=packed_prefill(model,case,donors[w],tau);mask=out[-1]>tau
            expected=torch.tensor(e['failed'][w],device=mask.device)
            r['flags'][w]=dict(failed=int(mask.sum()),disagree=int((mask!=expected).sum()),active=len(out[2]))
            del out
            if r['flags'][w]['disagree']:
                result['failed_control']=r;dump(result);raise ValueError('archived H100 mask mismatch')
        torch.cuda.synchronize()
        for triplet in e['order']:
            measured=[]
            for w in triplet:
                torch.cuda.synchronize()
                t0=time.perf_counter_ns();start_event.record()
                out=packed_prefill(model,case,donors[w],tau)
                end_event.record();torch.cuda.synchronize()
                wall=(time.perf_counter_ns()-t0)*1e-6;cuda=start_event.elapsed_time(end_event)
                measured.append(dict(worker=w,wall_ms=wall,cuda_ms=cuda))
                del out
            r['samples'].append(measured)
        r['case_seconds_including_setup']=time.monotonic()-start
        result['rows'].append(r);result['peak_gib']=torch.cuda.max_memory_allocated()/2**30;dump(result)
        print('family',len(result['rows']),r['id'][:10],r['n'],round(r['case_seconds_including_setup'],2),flush=True)
        del donors,case


if __name__=='__main__':main()
