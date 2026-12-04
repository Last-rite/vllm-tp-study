"""Collect the missing historical values on the original reference stack."""
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch

from kv_chronological_pilot import SHARD, scores
from kv_chronological_reference import ReferenceProbe


def run():
    assert os.getenv("SLURM_JOB_ID") and "H100" in torch.cuda.get_device_name()
    out = Path("scores.npz")
    assert not out.exists()
    with gzip.open("history.json.gz", "rt") as stream:
        config = json.load(stream)
    model = ReferenceProbe(SHARD, "cuda")
    values = {}
    for e in config["inputs"]:
        assert set(e["views"]) == {"A", "B", "A2", "B2"}
        for w in ("A", "B"):
            donor, _ = model.signature(e["views"][w], e["length"])
            prime = model.signature(e["views"][w + "2"], e["length"])
            key = e["key"] + "-" + w
            values[key + "-weighted"] = scores(prime, donor)
            values[key + "-raw"] = (prime[0] - donor).abs().mean(-1).mean(0).cpu().numpy()
    np.savez_compressed(out, **values)
    print(f"Collected {len(values)//2} historical pairs on {torch.cuda.get_device_name()}", flush=True)


if __name__ == "__main__":
    run()
