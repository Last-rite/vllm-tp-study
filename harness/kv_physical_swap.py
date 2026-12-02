"""Cross the same two logical donors between two independent, full, physical H100 replicas."""
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import time
import torch
import torch.multiprocessing

import kv_executor as ref
from kv_long_service import case_and_cache
from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference


def write(rank,data):
    path=Path(f'device-{rank}.json');tmp=path.with_suffix('.part');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(path)


@torch.inference_mode()
def worker(rank,barrier):
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    prop=torch.cuda.get_device_properties(rank);assert 'H100' in prop.name
    prepare_reference();model,_=ref.load_hf('model','cuda','bfloat16')
    assert model.device.index==rank and model.config.num_hidden_layers==36
    refmodel=ref.Reference(model,FIRST_UPPER)
    with gzip.open('probe.json.gz','rt') as f:payload=json.load(f)
    tau=payload['threshold']
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    start.record();end.record();torch.cuda.synchronize()
    result=dict(rank=rank,device=prop.name,uuid=str(prop.uuid),job=os.environ['SLURM_JOB_ID'],rows=[])
    assert not Path(f'device-{rank}.json').exists()
    for e in payload['families']:
        begin=time.monotonic();c,donors=case_and_cache(model,refmodel,e)
        r=dict(id=e['id'],n=len(c['tokens']),flags={},control={},samples=[],same_device_controls=[])
        if e['fresh_control']:
            d,cache,_=ref.prefill(model,c['tokens']);del cache
            lg,cache,kept,_,_=packed_prefill(model,c,donors['A'],tau,forced=range(r['n']))
            r['control']=dict(same_first=int(lg.argmax())==int(d.argmax()),max_abs=float((d-lg).abs().max()),all_rows=len(kept)==r['n'])
            del d,lg,cache
            if not (r['control']['same_first'] and r['control']['all_rows']):
                result['failed_control']=r;write(rank,result);raise ValueError('fresh control')
        for w in 'AB':
            out=packed_prefill(model,c,donors[w],tau)
            mask=out[-1]>tau
            r['flags'][w]=dict(failed=int(mask.sum()),disagree=int((mask!=torch.tensor(e['failed'][w],device=mask.device)).sum()),active=len(out[2]))
            del out
            if r['flags'][w]['disagree']:
                result['failed_control']=r;write(rank,result);raise ValueError('mask disagreement')
        def timed(w):
            torch.cuda.synchronize()
            barrier.wait(timeout=90)
            t0=time.perf_counter_ns();start.record()
            out=packed_prefill(model,c,donors[w],tau)
            end.record();torch.cuda.synchronize();wall=(time.perf_counter_ns()-t0)*1e-6
            event=start.elapsed_time(end)
            del out
            return dict(worker=w,wall_ms=wall,cuda_ms=event)
        first='A' if e['order'][0]=='ABA' else 'B'
        common=[first,{'A':'B','B':'A'}[first]]
        r['same_device_controls'].append(timed(common[0]))
        for group in e['order']:
            seq=group.translate(str.maketrans('AB','BA')) if rank else group
            r['samples'].append([timed(w) for w in seq])
        r['same_device_controls'].append(timed(common[1]))
        r['case_seconds_including_setup']=time.monotonic()-begin
        result['rows'].append(r);result['peak_gib']=torch.cuda.max_memory_allocated()/2**30;write(rank,result)
        print('rank',rank,'family',len(result['rows']),'tokens',r['n'],'seconds',round(r['case_seconds_including_setup'],1),flush=True)
        del c,donors


if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count()==2
    barrier=multiprocessing.get_context('spawn').Barrier(2)
    torch.multiprocessing.spawn(worker,args=(barrier,),nprocs=2,join=True)
