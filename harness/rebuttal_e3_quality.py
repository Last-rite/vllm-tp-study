"""Rebuttal E3 quality check on two H100s (analysis: analysis/rebuttal_e3_quality.py).

Each card takes every other contract group. For a group it does the following:
1. Dense prefill of the origin, keeping its 2,048-token span KV (layers >= FIRST_UPPER) plus the
   probe. This is the same extraction as the live runner's donor bank.
2. For each target, a dense prefill, then a verified prefill with the origin donor
   (`kv_scale_receiver.verified`, no cached prefix).

From each decode cache it records the first generated token and the A/B/C label readout.

  python rebuttal_e3_quality.py            # parent: one subprocess per visible GPU
"""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


@torch.inference_mode()
def card(k, parallel):
    from transformers import DynamicCache
    from kv_executor import load_hf, layer_kv
    from kv_cumulative_prefix import forward
    from kv_packed_prefill import FIRST_UPPER
    from kv_scale_receiver import verified
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    model, _ = load_hf("model", "cuda", "bfloat16")
    with gzip.open("packet.json.gz", "rt") as f:
        p = json.load(f)
    reqs, n, tau, ro = p["requests"], p["span"], p["tau"], p["readout"]
    out = dict(card=k, uuid=str(torch.cuda.get_device_properties(0).uuid), job=os.environ.get("SLURM_JOB_ID"),
               device=torch.cuda.get_device_name(), rows=[])
    path = Path(f"card-{k}.json")
    t0 = time.monotonic()

    def read(lg, cache):
        logits, _ = forward(model, ro["cue"], cache)
        sel = logits[ro["letters"]]
        assert torch.isfinite(sel).all()
        return int(lg.argmax()), int(sel.argmax())

    def dense(rid):
        r = reqs[str(rid)]
        lg, cache = forward(model, r["tokens"])
        token, label = read(lg, cache)
        out["rows"].append(dict(kind="dense", rid=rid, token=token, label=label, gold=r["label"]))
        return cache

    for gi, g in enumerate(p["groups"]):
        if gi % parallel != k:
            continue
        o = reqs[str(g["origin"])]
        cache = dense(g["origin"])
        s = o["start"]
        span = slice(s, s + n)
        kv = {}
        for i in range(FIRST_UPPER, len(model.model.layers)):
            kk, vv = layer_kv(cache, i)
            kv[i] = kk[0, :, span, :].clone(), vv[0, :, span, :].clone()
        _, pv = layer_kv(cache, FIRST_UPPER - 1)
        probe = pv[0, :, span, :].float().clone()
        del cache
        for t in g["targets"]:
            r = reqs[str(t)]
            del_cache = dense(t)
            del del_cache
            e = dict(tokens=r["tokens"], start=r["start"], length=n)
            lg, vc, scores = verified(model, e, dict(start=s), (kv, probe), DynamicCache(config=model.config), tau)
            assert vc.get_seq_length() == len(r["tokens"])
            token, label = read(lg, vc)
            out["rows"].append(dict(kind="verified", rid=t, origin=g["origin"], token=token, label=label,
                                    gold=r["label"], accepted=int((scores <= tau).sum())))
            del vc
        out["elapsed_s"] = time.monotonic() - t0
        save(path, out)
        print("card", k, "group", gi, len(out["rows"]), f"{out['elapsed_s']:.0f}s", flush=True)
    out["done"] = True
    save(path, out)


def main():
    if len(sys.argv) > 2:
        card(int(sys.argv[1]), int(sys.argv[2]))
        return
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(ids) == 2
    procs = [subprocess.Popen([sys.executable, __file__, str(i), str(len(ids))],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=d)) for i, d in enumerate(ids)]
    try:
        for q in procs:
            if q.wait():
                raise RuntimeError("card failed")
    finally:
        for q in procs:
            if q.poll() is None:
                q.terminate()
                q.wait()


if __name__ == "__main__":
    main()
