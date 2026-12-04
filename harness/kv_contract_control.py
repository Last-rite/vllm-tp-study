"""Retest an observed forced-fresh discrepancy at both sealed prefix splits."""

import gzip
import json
import os
from pathlib import Path
import torch
from kv_executor import load_hf
from kv_scale_receiver import cached_prefix, save, math_decode
from kv_cumulative_prefix import forward
from kv_full_prefix_precision import unpacked_rows, cache_comparison


@torch.inference_mode()
def run():
    assert torch.cuda.device_count() == 1
    model, _ = load_hf("model", "cuda", "bfloat16")
    with gzip.open("packet.json.gz", "rt") as f:
        packet = json.load(f)
    rows = []
    for t in packet["tasks"]:
        v = packet["views"][str(t["i"])]
        ids = v["tokens"]
        splits = []
        for rep in range(2):
            for p in t["pre"]:
                prefix = cached_prefix(model, ids, p)
                stock, sc = forward(model, ids[p:], prefix)
                fresh, fc = unpacked_rows(
                    model, ids, list(range(v["start"], v["start"] + t["n"])), prefix
                )
                cache = {k: max(x) for k, x in cache_comparison(sc, fc, p).items()}
                expected, teacher = math_decode(model, stock, sc, None)
                actual, _ = math_decode(model, fresh, fc, teacher)
                splits.append(
                    dict(
                        prefix=p,
                        repeat=rep,
                        cache=cache,
                        logit_max=[
                            float((a - b).abs().max())
                            for a, b in zip(expected, actual, strict=True)
                        ],
                        greedy_equal=[
                            int(a.argmax()) == int(b.argmax())
                            for a, b in zip(expected, actual, strict=True)
                        ],
                    )
                )
        rows.append(dict(i=t["i"], n=t["n"], splits=splits))
    save(
        Path("result.json"),
        dict(
            cards=[
                dict(
                    rank=0,
                    uuid=str(torch.cuda.get_device_properties(0).uuid),
                    device=torch.cuda.get_device_name(),
                    job=os.environ["SLURM_JOB_ID"],
                    mode="control",
                    seal=packet["seal"],
                    rows=rows,
                )
            ]
        ),
    )


if __name__ == "__main__":
    run()
