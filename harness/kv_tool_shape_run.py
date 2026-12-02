"""Measure the causal effect of adding one packed query row on two fixed SWE prompts."""
import gzip
import itertools
import json
import os
from pathlib import Path
import random
import time

import torch

import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER, packed_prefill, prepare_reference
from kv_paired_run import fullcase, save

COUNTS = tuple(range(829,836))
ANOMALY = "hgrecco__pint-pandas-204"


@torch.inference_mode()
def main():
    assert os.environ["SLURM_JOB_ID"] and "H100" in torch.cuda.get_device_name()
    with gzip.open("cases.json.gz","rt") as f:
        cases = [fullcase(c) for c in json.load(f)["cases"]]
    selected = [next(c for c in cases if c["request"]==ANOMALY),
                next(c for c in cases if c["request"]!=ANOMALY and len(c["mandatory"])+len(c["unmatched"])<=min(COUNTS)
                     and len(c["tokens"])>=max(COUNTS))]
    prepare_reference()
    model, _ = ref.load_hf(str(Path("model").resolve()),"cuda","bfloat16")
    full = ref.Reference(model,FIRST_UPPER)
    out = dict(job=os.environ["SLURM_JOB_ID"],gpu=torch.cuda.get_device_name(),cases=[])
    events = {k:torch.cuda.Event(enable_timing=True) for k in ("start","probe","selected","end")}
    for case in selected:
        donors = {w:full.donor_kv(case,w) for w in "AB"}
        required = case["mandatory"] + case["unmatched"]
        masks = {}
        for layout in ("prefix","permuted"):
            order = list(case["matched"])
            if layout == "permuted":
                random.Random(9131).shuffle(order)
            for k in COUNTS:
                mask = sorted(required+order[:k-len(required)])
                assert len(set(mask)) == k and set(required).issubset(mask)
                masks[layout,k] = mask

        def measure(w,layout,k):
            torch.cuda.synchronize()
            then = time.perf_counter_ns()
            output = packed_prefill(model,case,donors[w],0.,forced=masks[layout,k],events=events)
            torch.cuda.synchronize()
            wall = (time.perf_counter_ns()-then)*1.e-6
            assert output[2].tolist() == masks[layout,k]
            return dict(worker=w,layout=layout,k=k,wall_ms=wall,upper_ms=events["selected"].elapsed_time(events["end"]))

        configs = list(itertools.product("AB", ("prefix","permuted"), COUNTS))
        for config in configs:
            measure(*config)
        samples = []
        for rep in range(8):
            order = configs.copy()
            random.Random(417+rep//2).shuffle(order)
            if rep%2:
                order.reverse()
            for config in order:
                samples.append(dict(rep=rep,**measure(*config)))
        out["cases"].append(dict(request=case["request"],samples=samples))
        save(Path("shape.json"),out)
        print("completed",case["request"],len(samples),flush=True)


if __name__ == "__main__":
    main()
