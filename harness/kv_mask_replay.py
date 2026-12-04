"""Compare normal verification and a per-generation historical bitmap on the same H100."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import transformers

import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER, packed_prefill, prepare_reference
from kv_paired_run import fullcase, greedy, save
from kv_replay_key import key, lookup


@torch.inference_mode()
def main():
    assert os.environ["SLURM_JOB_ID"] and "H100" in torch.cuda.get_device_name()
    prepare_reference()
    model,tok=ref.load_hf(str(Path("model").resolve()),"cuda","bfloat16")
    model.eval()
    reference=ref.Reference(model,FIRST_UPPER)
    eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    with gzip.open("cases.json.gz","rt") as f:
        payload=json.load(f)
    tau=payload["tau"]
    identities=sorted(line for line in Path("checksums").read_text().splitlines()
                      if line.split()[-1].startswith("model/") or line.split()[-1] in ("kv_executor.py","kv_packed_prefill.py"))
    config=hashlib.sha256(("\n".join(identities)+f"/{torch.__version__}/{transformers.__version__}/bf16/eager/{FIRST_UPPER}").encode()).hexdigest()
    out=dict(job=os.environ["SLURM_JOB_ID"],gpu=torch.cuda.get_device_name(),configuration=config,rows=[])
    for record in payload["records"]:
        w=record["worker"]
        case=fullcase(record["case"])
        past=fullcase(record["past"])
        mask=bytes.fromhex(record["hex"])
        # Publish the observation under the key built from the past request, before inspecting the target.
        index={key(past,w,tau,config):mask}
        chosen=lookup(index,case,w,tau,config)
        assert chosen is not None and len(mask)==math.ceil(len(case["matched"])/8)
        altered=dict(case,tokens=case["tokens"].copy())
        altered["tokens"][0]^=1
        generation=dict(case,donors={w:dict(case["donors"][w],generation="different-generation")})
        moved=dict(case,donors={w:dict(case["donors"][w],map={p:v+1 for p,v in case["donors"][w]["map"].items()})})
        assert all(lookup(index,c,w,t,config) is None for c,t in ((altered,tau),(generation,tau),(moved,tau),(case,tau+1)))
        donor=reference.donor_kv(case,w)
        def execute(replay):
            forced=lookup(index,case,w,tau,config) if replay else None
            return packed_prefill(model,case,donor,tau,forced)
        a,b=execute(False),execute(True)
        assert torch.equal(a[0],b[0]) and torch.equal(a[2],b[2]) and a[2].tolist()==chosen
        for j in range(model.config.num_hidden_layers):
            ka,va=(a[1].layers[j].keys,a[1].layers[j].values)
            kb,vb=(b[1].layers[j].keys,b[1].layers[j].values)
            assert torch.equal(ka,kb) and torch.equal(va,vb)
        assert greedy(model,a[0],a[1],eos,32)==greedy(model,b[0],b[1],eos,32)
        del a,b
        def timed(replay):
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            output=execute(replay)
            torch.cuda.synchronize()
            ms=(time.perf_counter_ns()-start)*1.e-6
            del output
            return ms
        for arm in (False,True,True,False):
            timed(arm)
        samples=[]
        for rep in range(8):
            for pair in (("NR","NN") if rep%2==0 else ("NN","NR")):
                for slot in ((0,1) if rep%2==0 else (1,0)):
                    samples.append(dict(rep=rep,pair=pair,slot=slot,ms=timed(pair=="NR" and slot==1)))
        out["rows"].append(dict(task=case["request"],worker=w,active=len(chosen),eligible=len(case["matched"]),
                                bytes=len(mask),layers=model.config.num_hidden_layers,checks_passed=True,samples=samples))
        save(Path("mask-results.json"),out)
        print("passed",case["request"],flush=True)
        del donor
    out["complete"]=True
    save(Path("mask-results.json"),out)


if __name__=="__main__":
    main()
