"""Work item 5 (fallback): paired ordinary versus verified work breakdown, reported as service
attribution. For each case and each worker w that an arm verifies on:

  verified on w : rerotate donor keys | layers 0-4 (probe) | verification and row selection |
                  upper layers and logits          (CUDA events; packed_prefill's own markers)
  ordinary on w : layers 0-4 | layers 5+ and logits (pre-hook on layer 5)
  ordinary on the native worker as well, when it differs.

Three timed rounds after a warmup, action order alternating by round, card and case; both cards run
every case in opposite case orders. Reads breakdown.json.gz; writes breakdown-<card>.json per case.
"""
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time


def worker(card, device_id, smoke=False):
    if not smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = device_id
    import torch
    from kv_executor import load_hf, rerotate
    from kv_cumulative_prefix import forward, donor_state
    from kv_full_prefix_precision import packed_attention
    from kv_packed_prefill import packed_prefill, FIRST_UPPER
    from kv_scale_receiver import cached_prefix

    device = "cpu" if smoke else "cuda"
    with gzip.open("breakdown.json.gz", "rt") as f:
        packet = json.load(f)
    tau = packet["tau"]
    cases = list(enumerate(packet["cases"]))
    if card == 1:
        cases = cases[::-1]
    timing = not smoke

    def ev():
        return torch.cuda.Event(enable_timing=True) if timing else None

    def span(a, b):
        return a.elapsed_time(b) if timing else 0.0

    with torch.inference_mode():
        model, _ = load_hf("model", device, "float32" if smoke else "bfloat16")
        upper = model.model.layers[FIRST_UPPER]
        mark = {}
        upper.register_forward_pre_hook(lambda m, a: mark["upper"].record() if mark.get("upper") else None)
        out = dict(card=card, design=packet["design"], rows=[],
                   uuid=None if smoke else str(torch.cuda.get_device_properties(0).uuid),
                   job=os.environ.get("SLURM_JOB_ID"))
        for idx, e in cases:
            t0 = time.perf_counter()
            target, n, lo = e["tokens"], e["length"], e["start"]
            acts = sorted(set(e["actions"].values()))
            verify_workers = sorted({a // 2 for a in acts if a % 2})
            ordinary_workers = sorted(set(verify_workers) | {e["native"]})
            prefix = {w: cached_prefix(model, target, e["workers"][w]["prefix"]) for w in ordinary_workers}
            donor = {w: donor_state(model, e["workers"][w]["origin"], n) for w in verify_workers}

            def ordinary(w):
                s, m, end = ev(), ev(), ev()
                mark["upper"] = m
                if timing:
                    s.record()
                lg, cache = forward(model, target[e["workers"][w]["prefix"]:], prefix[w])
                if timing:
                    end.record()
                mark["upper"] = None
                return lg, cache, None, lambda: dict(lower=span(s, m), upper=span(m, end), total=span(s, end))

            def verified(w):
                origin = e["workers"][w]["origin"]
                kv, probe = donor[w]
                s, r = ev(), ev()
                stages = {k: ev() for k in ("start", "probe", "selected", "end")}
                if timing:
                    s.record()
                delta = torch.full((n,), lo - origin["start"], device=model.device, dtype=torch.long)
                rr = {i: (rerotate(model, k, delta), v) for i, (k, v) in kv.items()}
                if timing:
                    r.record()
                case = dict(tokens=target, matched=list(range(lo, lo + n)),
                            anchors=list(range(len(target) - 32, len(target))))
                from kv_cumulative_prefix import fork_cache
                with packed_attention(model):
                    lg, cache, _, _, scores = packed_prefill(model, case, (rr, probe), tau,
                                                             prefix_cache=fork_cache(prefix[w]),
                                                             events=stages if timing else None)
                return lg, cache, scores, lambda: dict(
                    rerotate=span(s, r), lower=span(stages["start"], stages["probe"]),
                    verify_select=span(stages["probe"], stages["selected"]),
                    upper=span(stages["selected"], stages["end"]), total=span(s, stages["end"]))

            paths = {f"ordinary-{w}": (lambda w=w: ordinary(w)) for w in ordinary_workers}
            paths.update({f"verified-{w}": (lambda w=w: verified(w)) for w in verify_workers})
            rounds = {k: [] for k in paths}
            accepted = {}
            for rep in range(-1, 3):
                order = sorted(paths) if (rep + card + idx) % 2 == 0 else sorted(paths)[::-1]
                for name in order:
                    if timing:
                        torch.cuda.synchronize()
                    lg, cache, scores, read = paths[name]()
                    if timing:
                        torch.cuda.synchronize()
                    assert cache.get_seq_length() == len(target)
                    if rep == -1 and scores is not None:
                        accepted[name] = int((scores <= tau).sum())
                    if rep >= 0:
                        rounds[name].append(read())
                    del lg, cache, scores
            out["rows"].append(dict(id=e["id"], source=e["source"], length=len(target), span=n,
                                    prefixes=[w["prefix"] for w in e["workers"]], native=e["native"],
                                    actions=e["actions"], accepted=accepted, rounds=rounds,
                                    wall_s=time.perf_counter() - t0))
            Path(f"breakdown-{card}.tmp").write_text(json.dumps(out))
            Path(f"breakdown-{card}.tmp").replace(f"breakdown-{card}.json")
            print(card, e["source"], len(target), f"{time.perf_counter() - t0:.1f}s", flush=True)


def main():
    if sys.argv[1:2] == ["--cpu-smoke"]:
        worker(0, None, smoke=True)
        return
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == 2
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(i, d)) for i, d in enumerate(devices)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise RuntimeError("breakdown worker failed")


if __name__ == "__main__":
    main()
