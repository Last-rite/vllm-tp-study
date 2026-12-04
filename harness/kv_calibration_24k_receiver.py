"""24,576-token calibration on two H100s: ordinary versus forced-fresh logits, verified prefill,
memory high-water and wall seconds per request, each case on both cards in opposite orders.

Reads calibration.json.gz (analysis/kv_calibration_24k.py); writes calibration-<card>.json after
every case so a timeout keeps finished rows. A case that runs out of memory is recorded as a capacity
failure and the card continues. No case starts after CAL_DEADLINE seconds (default 250) from launch.

  python kv_calibration_24k_receiver.py                     # in the Slurm job, two cards
  python kv_calibration_24k_receiver.py --cpu-smoke MODEL   # tiny random model, CPU, FP32
"""
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

START = time.monotonic()


def compare(a, b):
    import torch

    pa, pb = torch.log_softmax(a.float(), -1), torch.log_softmax(b.float(), -1)
    return dict(same_top=bool(a.argmax() == b.argmax()), max_abs=float((a - b).abs().max()),
                kl=float((pa.exp() * (pa - pb)).sum()))


def one_case(model, e, tau, card, idx, device):
    import torch
    from kv_cumulative_prefix import forward, donor_state
    from kv_matched_prefix_service import qualify
    from kv_scale_receiver import cached_prefix, verified
    from kv_stock_decode_repeat import math_decode

    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    peak = {}

    def mark(stage):
        if cuda:
            peak[stage] = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()

    target = e["tokens"]
    w0, w1 = e["workers"]
    row = dict(id=e["id"], role=e["role"], length=len(target), prefixes=[w0["prefix"], w1["prefix"]])
    t0 = time.perf_counter()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    try:
        # Correctness: ordinary exact-prefix prefill against forced-fresh rows of the donor span.
        check, prefix1, _, _ = qualify(model, e, w1, decode=math_decode)
        row["control"] = check
        mark("ordinary_vs_forced_fresh")
        prefix0 = cached_prefix(model, target, w0["prefix"])
        donor = donor_state(model, w1["origin"], e["length"])
        mark("prefix_and_donor_state")
        fresh_logits, _ = forward(model, target)
        mark("fresh")
        paths = {
            "fresh": lambda: (*forward(model, target), None),
            "ordinary": lambda: (*forward(model, target[w0["prefix"]:], prefix0), None),
            "verified": lambda: verified(model, e, w1["origin"], donor, prefix1, tau),
        }
        ms = {k: [] for k in paths}
        for rep in range(-1, 2):
            order = list(paths) if (rep + card + idx) % 2 == 0 else list(paths)[::-1]
            for name in order:
                sync()
                t = time.perf_counter_ns()
                lg, cache, scores = paths[name]()
                sync()
                elapsed = (time.perf_counter_ns() - t) / 1e6
                assert cache.get_seq_length() == len(target)
                if rep == -1:
                    row.setdefault("logits_vs_fresh", {})[name] = compare(lg, fresh_logits)
                    if scores is not None:
                        row["accepted"] = int((scores <= tau).sum())
                else:
                    ms[name].append(elapsed)
                del lg, cache, scores
        mark("timed_paths")
        row["ms"] = ms
        row["status"] = "ok"
    except torch.OutOfMemoryError as err:
        row.update(status="capacity_failure", error=str(err)[:300])
    finally:
        if cuda:
            torch.cuda.empty_cache()
    row["peak_gib"] = peak
    if cuda:
        row["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    row["wall_s"] = time.perf_counter() - t0
    return row


def worker(card, device_id, model_dir, packet_path, deadline, smoke=False):
    if not smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = device_id
    import torch
    from kv_executor import load_hf

    device = "cpu" if smoke else "cuda"
    if not smoke:
        assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0)
    with gzip.open(packet_path, "rt") as f:
        packet = json.load(f)
    cases = list(enumerate(packet["cases"]))
    if card == 1:
        cases = cases[::-1]               # opposite orientation: each case meets the other card state
    out = Path(f"calibration-{card}.json")
    with torch.inference_mode():
        t = time.perf_counter()
        model, _ = load_hf(model_dir, device, "float32" if smoke else "bfloat16")
        result = dict(card=card, design=packet["design"], load_s=time.perf_counter() - t,
                      job=os.environ.get("SLURM_JOB_ID"), rows=[], skipped=[])
        if not smoke:
            p = torch.cuda.get_device_properties(0)
            result.update(device=p.name, uuid=str(p.uuid), total_gib=p.total_memory / 2**30,
                          weights_gib=torch.cuda.memory_allocated() / 2**30)
        for i, e in cases:
            if time.monotonic() - START > deadline:
                result["skipped"].append(e["id"])
                continue
            result["rows"].append(one_case(model, e, packet["tau"], card, i, device))
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False))
            tmp.replace(out)
            r = result["rows"][-1]
            print(card, e["role"], r["length"], r["status"], f"{r['wall_s']:.1f}s", flush=True)
        out.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
        out.with_suffix(".tmp").replace(out)


def main():
    if sys.argv[1:2] == ["--cpu-smoke"]:
        worker(0, None, sys.argv[2], sys.argv[3], 1e9, smoke=True)
        return
    deadline = float(os.environ.get("CAL_DEADLINE", "250"))
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == len(set(devices)) == 2
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(i, d, "model", "calibration.json.gz", deadline))
             for i, d in enumerate(devices)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    cards = [json.loads(Path(f"calibration-{i}.json").read_text()) for i in range(2)]
    assert len({c["uuid"] for c in cards}) == 2, "both workers saw the same card"
    if any(p.exitcode for p in procs):
        raise RuntimeError("calibration worker failed")


if __name__ == "__main__":
    main()
