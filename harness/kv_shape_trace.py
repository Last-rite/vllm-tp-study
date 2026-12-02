"""Controlled uninstrumented and Nsight passes on two nested calibration masks."""
import argparse
import gzip
import json
import os
from pathlib import Path
import random

import torch

import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER, prepare_reference
from kv_paired_run import fullcase, save, service


@torch.inference_mode()
def run(mode):
    assert os.environ["SLURM_JOB_ID"] and "H100" in torch.cuda.get_device_name()
    with gzip.open("cases.json.gz","rt") as f:
        case=fullcase(json.load(f)[0])
    assert case["split"]=="development" and case["worker"]=="A" and len(case["tokens"])==1024
    prepare_reference()
    model,_=ref.load_hf(str(Path("model").resolve()),"cuda","bfloat16")
    donor=ref.Reference(model,FIRST_UPPER).donor_kv(case,"A")
    matched=case["matched"].copy()
    random.Random(1203).shuffle(matched)
    fixed=case["mandatory"]+case["unmatched"]
    masks={k:sorted(fixed+matched[:k-len(fixed)]) for k in (831,832)}
    assert set(masks[831]) < set(masks[832]) and len(set(masks[831]))==831 and len(set(masks[832]))==832
    for k in (831,832,832,831):
        service(model,case,donor,0.,masks[k])
    handles=[]
    tracing=mode=="trace"
    if tracing:
        for layer in model.model.layers[FIRST_UPPER:]:
            for name,mod in layer.named_modules():
                if isinstance(mod,torch.nn.Linear):
                    label="linear/"+name.rsplit(".",1)[-1]
                    def begin(m,a,s=label):
                        torch.cuda.nvtx.range_push(s)
                    handles.append(mod.register_forward_pre_hook(begin))
                    def end(m,a,out):
                        torch.cuda.nvtx.range_pop()
                    handles.append(mod.register_forward_hook(end))
        torch.cuda.profiler.start()
    samples=[]
    try:
        for rep in range(4 if tracing else 8):
            for k in ((831,832) if rep%2==0 else (832,831)):
                if tracing:
                    torch.cuda.nvtx.range_push(f"shape/{k}/{rep}")
                try:
                    ms=service(model,case,donor,0.,masks[k])
                finally:
                    if tracing:
                        torch.cuda.nvtx.range_pop()
                samples.append(dict(rep=rep,active=k,ms=ms))
    finally:
        if tracing:
            torch.cuda.profiler.stop()
        for handle in handles:
            handle.remove()
    save(Path(mode+".json"),dict(job=os.environ["SLURM_JOB_ID"],gpu=torch.cuda.get_device_name(),
                                 task=case["request"],torch=str(torch.__version__),samples=samples))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("ordinary","trace"))
    run(p.parse_args().mode)
