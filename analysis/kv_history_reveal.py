"""Probe the six actual target prompts per article after checking the frozen decisions."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from analysis.kv_e1_probe import Probe, measure
from analysis.kv_history_sweep import digest, jsonlines


def reveal(assets, fresh, raw, out):
    seal=json.loads((out/"seal.json").read_text())
    for key,path in (("episodes",fresh),("predictions",out/"predictions.jsonl"),("fits",out/"fits.json")):
        if seal[key]!=digest(path):
            raise ValueError("changed "+key)
    torch.set_num_threads(4)
    probe=Probe(assets)
    for ep in jsonlines(fresh):
        final=raw/f'{ep["request"]}.targets.npz'
        if final.exists():
            with np.load(final) as f:
                if str(f["seal"])!=digest(out/"seal.json"):
                    raise ValueError("resume requires matching seal")
            continue
        with np.load(raw/f'{ep["request"]}.prepare.npz') as f:
            donors=torch.from_numpy(f["donor"])
        measured={}
        for name,prompt in ep["variants"].items():
            values,attention=probe.signature(prompt,ep["length"])
            scores=np.stack([measure(values,d,attention) for d in donors])
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite target metrics")
            measured[name]=scores
        tmp=final.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,seal=digest(out/"seal.json"),**measured)
        os.replace(tmp,final)
        print(ep["family"], len(measured),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("assets","fresh","raw","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    reveal(a.assets,a.fresh,a.raw,a.out)
