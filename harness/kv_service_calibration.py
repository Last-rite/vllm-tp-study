"""Measure forced-mask timing curves on disjoint SWE development and validation tasks."""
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
def main():
    assert os.environ["SLURM_JOB_ID"] and "H100" in torch.cuda.get_device_name()
    with gzip.open("cases.json.gz","rt") as stream:
        cases = json.load(stream)
    prepare_reference()
    model,_ = ref.load_hf(str(Path("model").resolve()),"cuda","bfloat16")
    reference = ref.Reference(model,FIRST_UPPER)
    output = dict(job=os.environ["SLURM_JOB_ID"],gpu=torch.cuda.get_device_name(),groups=[])
    for row in cases:
        case = fullcase(row)
        n = len(case["tokens"])
        w = case["worker"]
        donor = reference.donor_kv(case,w)
        matched = case["matched"].copy()
        random.Random(1203+int(w=="B")).shuffle(matched)
        keep = case["mandatory"] + case["unmatched"]
        counts = row.get("grid", [n-gap+off for gap in (192,128,64) for off in range(-2,3)])
        masks = {k:sorted(keep+matched[:k-len(keep)]) for k in counts}
        assert all(len(set(mask))==k for k,mask in masks.items())
        for k in counts:
            service(model,case,donor,0.,masks[k])
        samples = []
        for rep in range(row.get("repetitions",6)):
            order = counts.copy()
            random.Random(8649+n+rep//2).shuffle(order)
            if rep%2:
                order.reverse()
            for k in order:
                samples.append((rep,k,service(model,case,donor,0.,masks[k])))
        output["groups"].append(dict(split=case["split"],n=n,task=case["request"],worker=w,samples=samples))
        save(Path("samples.json"),output)
        print("measured",case["split"],n,len(samples),flush=True)


if __name__=="__main__":
    main()
