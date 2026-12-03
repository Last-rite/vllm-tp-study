"""Trace the changed route and a same-worker ordinary control."""
import gzip
import json
import os
from pathlib import Path
import torch
from kv_executor import load_hf,rerotate
from kv_cumulative_prefix import donor_state, fork_cache, forward
from kv_packed_prefill import FIRST_UPPER,packed_prefill
from kv_full_prefix_precision import packed_attention


@torch.inference_mode()
def main():
    case_id=Path("case-id").read_text().strip()
    with gzip.open("inputs.json.gz","rt") as f:
        packet=json.load(f)
    e=next(x for x in packet["cases"] if x["id"]==case_id)
    model,_=load_hf("model","cuda","bfloat16")
    w=e["rank"]
    n=e["length"]
    cuts=e["prefixes"]
    ids=e["tokens"]
    assert cuts[w]<cuts[1-w]
    prefixes=[forward(model,ids[:p])[1] for p in cuts]
    kv,probe=donor_state(model,e["origin"],n)
    case=dict(tokens=ids,matched=list(range(e["start"],e["start"]+n)),anchors=list(range(len(ids)-32,len(ids))))
    def call(arm):
        if arm!="joint_verify":
            worker=w if arm=="donor_ordinary" else 1-w
            lg,cache=forward(model,ids[cuts[worker]:],prefixes[worker])
            return cache.get_seq_length(),None
        with torch.cuda.nvtx.range("stage/realign"):
            shift=torch.full((n,),e["start"]-e["origin"]["start"],device=model.device,dtype=torch.long)
            adjusted={i:(rerotate(model,k,shift),v) for i,(k,v) in kv.items()}
        with torch.cuda.nvtx.range("stage/verify_pack_forward"),packed_attention(model):
            _,cache,fresh,_,_=packed_prefill(model,case,(adjusted,probe),packet["tau"],prefix_cache=fork_cache(prefixes[w]))
        return cache.get_seq_length(),len(fresh)
    arms=["router_ordinary","donor_ordinary","joint_verify"]
    for a in arms:
        call(a)
    handles=[]
    for i,layer in enumerate(model.model.layers):
        def begin(mod,args,name=f"layer/{i}"):
            torch.cuda.nvtx.range_push(name)
        def end(mod,args,output):
            torch.cuda.nvtx.range_pop()
        handles.extend([layer.register_forward_pre_hook(begin),layer.register_forward_hook(end)])
    torch.cuda.synchronize()
    kept={}
    try:
        torch.cuda.profiler.start()
        try:
            for j in (0,1):
                for arm in arms[::1 if j==0 else -1]:
                    with torch.cuda.nvtx.range(f"arm/{arm}/{j}"):
                        length,rows=call(arm)
                        torch.cuda.synchronize()
                    assert length==len(ids)
                    if rows is not None:
                        kept[str(j)]=rows
        finally:
            torch.cuda.profiler.stop()
    finally:
        for h in handles:
            h.remove()
    Path("profile.json").write_text(json.dumps(dict(job=os.environ["SLURM_JOB_ID"],issue=case_id,
        design=packet["design"],first_upper=FIRST_UPPER,upper_rows=kept,prefixes=cuts,donor=w,tokens=len(ids))))

if __name__=="__main__":
    main()
