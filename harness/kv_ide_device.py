"""Offline H100 receiver for paired, resident-cache FIM prefill timings."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from functools import lru_cache

import torch
from kv_cumulative_prefix import donor_state, forward
from kv_executor import load_hf
from kv_full_prefix_precision import unpacked_rows
from kv_scale_receiver import cached_prefix, save, verified


@torch.inference_mode()
def measure(rank):
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    model, _ = load_hf("model", "cuda", "bfloat16")
    with gzip.open("packet.json.gz", "rt") as f:
        packet = json.load(f)
    results = []
    out = dict(
        rank=rank,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        device=torch.cuda.get_device_name(),
        job=os.environ["SLURM_JOB_ID"],
        seal=packet["seal"],
        rows=results,
    )

    @lru_cache(maxsize=3)
    def origin(k):
        v = packet["views"][k]
        o = dict(start=v["start"], tokens=v["tokens"][: v["start"] + 512])
        return o, donor_state(model, o, 512)

    for idx, t in enumerate(packet["tasks"]):
        e = dict(**packet["views"][t["id"]], length=512)
        tokens = e["tokens"]
        chosen = sorted({t["local"], t["joint"]})
        pre = t["pre"]
        splits = {pre[a // 2] for a in chosen}
        assert len(splits) == 1
        p = splits.pop()
        z = cached_prefix(model, tokens, p)
        origins = {a: origin(t["origins"][a // 2]) for a in chosen if a % 2}
        for o, _ in origins.values():
            assert o["tokens"][o["start"] :] == tokens[e["start"] : e["start"] + 512]
        paths = ["ordinary", *map(str, origins)]

        def execute(path, tau=packet["tau"]):
            if path == "ordinary":
                return (*forward(model, tokens[p:], z), None)
            o, ds = origins[int(path)]
            return verified(model, e, o, ds, z, tau)

        def fresh_check():
            pos = range(e["start"], e["start"] + 512)
            stock, sc, _ = execute("ordinary")
            fresh, fc = unpacked_rows(model, tokens, list(pos), z)
            a = next(iter(origins))
            rejected, rc, scores = execute(str(a), -1.0)
            assert bool(torch.isfinite(scores).all()) and bool((scores > -1.0).all())
            assert (
                sc.get_seq_length()
                == fc.get_seq_length()
                == rc.get_seq_length()
                == len(tokens)
            )

            def cache_max(left, right):
                return float(
                    torch.stack(
                        [
                            (getattr(x, k) - getattr(y, k)).abs().max()
                            for x, y in zip(left.layers, right.layers, strict=True)
                            for k in ("keys", "values")
                        ]
                    ).max()
                )

            return dict(
                stock_logit_max=float((stock - fresh).abs().max()),
                stock_cache_max=cache_max(sc, fc),
                stock_top_equal=int(stock.argmax()) == int(fresh.argmax()),
                reject_logit_max=float((rejected - fresh).abs().max()),
                reject_cache_max=cache_max(rc, fc),
                reject_top_equal=int(rejected.argmax()) == int(fresh.argmax()),
            )

        check = fresh_check() if origins else None
        ms = {path: [] for path in paths}
        tops, accepted = {}, {}
        for rep in range(-1, 3):
            # Rotate the third path too, then reverse across cards.
            shift = (idx + rep + 1) % len(paths)
            rotated = paths[shift:] + paths[:shift]
            for path in rotated if (idx + rank + rep) % 2 else rotated[::-1]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                lg, cache, scores = execute(path)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1.0e6
                assert cache.get_seq_length() == len(tokens) and z.get_seq_length() == p
                top = int(lg.argmax())
                if rep < 0:
                    tops[path] = top
                else:
                    assert tops[path] == top
                    ms[path].append(elapsed)
                if scores is not None:
                    assert scores.numel() == 512 and bool(torch.isfinite(scores).all())
                    k = int((scores <= packet["tau"]).sum())
                    assert accepted.setdefault(path, k) == k
                del lg, cache, scores
        results.append(
            dict(id=t["id"], ms=ms, top=tops, accepted=accepted, control=check)
        )
        if (idx + 1) % 8 == 0:
            save(Path(f"card-{rank}.partial.json"), out)
            print("rank", rank, "completed", idx + 1, flush=True)
    save(Path(f"card-{rank}.json"), out)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        measure(int(sys.argv[1]))
    else:
        ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        assert len(set(ids)) == 2 and torch.cuda.device_count() == 2
        procs = []
        try:
            for rank, device in enumerate(ids):
                procs.append(
                    subprocess.Popen(
                        [sys.executable, "-u", __file__, str(rank)],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                    )
                )
            if any(p.wait() != 0 for p in procs):
                raise RuntimeError("device receiver failed")
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
