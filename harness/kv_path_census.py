"""One five-layer H100 forward per unique source and target in a fixed routing-path sample."""
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
import torch
from kv_long_context_labels import load_model
import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER


def forward(model,tokens,attention):
    n=len(tokens)
    x=torch.as_tensor(tokens,dtype=torch.long,device='cuda')[None,:]
    cache=None
    ref.H.capture_layer=None
    if n>6144:
        for i in range(0,n-32,512):
            z=model(input_ids=x[:,i:min(n-32,i+512)],past_key_values=cache,use_cache=True)
            cache=z.past_key_values
            del z
        start=n-32
    else:start=0
    if attention:
        ref.H.anchors=list(range(n-start-32,n-start))
        ref.H.capture_layer=FIRST_UPPER-1
    out=model(input_ids=x[:,start:],past_key_values=cache,use_cache=True)
    values=out.past_key_values.layers[FIRST_UPPER-1].values[0]
    assert values.shape[1]==n and values.dtype==torch.bfloat16
    weights=None
    if attention:
        cap=ref.H.captured
        weights=cap['att']
        assert weights.shape[1]==n
        ref.H.captured={}
    ref.H.capture_layer=None
    return values,weights


@torch.inference_mode()
def run():
    assert 'H100' in torch.cuda.get_device_name() and os.environ['SLURM_JOB_ID']
    from transformers import __version__
    assert torch.__version__=='2.13.0+cu129' and __version__=='5.19.0'
    clock=time.monotonic()
    with gzip.open('population.json.gz','rt') as f:spec=json.load(f)
    assert len(spec['selection_sha256'])==64
    tokens={int(k):np.array(v,dtype=np.int32) for k,v in spec['tokens'].items()}
    def render(h):return np.concatenate([tokens[k] for k in spec['parts'][h]])
    model=load_model();by_target=defaultdict(list);needed=defaultdict(dict);cache={};counts=0
    for e in spec['pairs']:
        o,t,c,n,so,st=e[1:]
        by_target[t].append(e)
        p=needed[o].setdefault(c,(so,n));assert p==(so,n)
    tau=spec['tau'];targets=spec['targets']
    assert set(targets)==set(by_target) and len(targets)==len(by_target)
    arrays={};blocks=[];completed=[];source_forwards=0;source_token_count=0;target_token_count=0
    def capture(h,v):
        for c,(s,n) in needed[h].items():
            # clone even for a contiguous slice to release the underlying full-prompt allocation
            cache[h,c]=v[:,s:s+n].clone(memory_format=torch.contiguous_format)
    def checkpoint():
        if arrays:
            file=f'masks-{len(blocks):03}.npz';tmp=Path(file+'.part')
            with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
            tmp.replace(file);blocks.append(file);arrays.clear()
        report=dict(job=os.environ['SLURM_JOB_ID'],device=torch.cuda.get_device_name(),selection_sha256=spec['selection_sha256'],
               completed=completed,target_count=len(targets),pairs=counts,source_forwards=source_forwards,
               source_tokens=source_token_count,target_tokens=target_token_count,blocks=blocks,
               elapsed_seconds=time.monotonic()-clock,peak_cuda_bytes=torch.cuda.max_memory_allocated())
        tmp=Path('metrics.json.part');tmp.write_text(json.dumps(report));tmp.replace('metrics.json')
    for i,h in enumerate(targets):
        if time.monotonic()-clock>=spec['soft_limit']:break
        for _,o,_,c,n,so,st in by_target[h]:
            if (o,c) in cache:continue
            toks=render(o);sv,_=forward(model,toks,False);capture(o,sv)
            source_forwards+=1;source_token_count+=len(toks);del sv
        toks=render(h);value,att=forward(model,toks,True);target_token_count+=len(toks)
        if h in needed and not any((h,c) in cache for c in needed[h]):
            capture(h,value)
        heads=att.shape[0];kv=value.shape[0]
        grouped=att.reshape(kv,heads//kv,-1).sum(1)
        for uid,o,_,c,n,so,st in by_target[h]:
            z=value[:,st:st+n].float()
            v=(grouped[:,st:st+n]*(z-cache[o,c].float()).abs().sum(-1)).sum(0)/heads
            assert v.shape==(n,) and torch.isfinite(v).all()
            arrays[uid]=np.packbits((v<=tau).cpu().numpy(),bitorder='little')
            counts+=1
        del value,att,grouped
        completed.append(h)
        if len(completed)%256==0:checkpoint()
    checkpoint()
    print('targets',len(completed),'of',len(targets),'pairs',counts,'seconds',round(time.monotonic()-clock,2),flush=True)


if __name__=='__main__':run()
