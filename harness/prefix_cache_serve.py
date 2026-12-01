#!/usr/bin/env python3
"""Proposal 1, serving mode: open-loop Poisson arrivals instead of waves.

Same requests and routing as prefix_cache_bench.py (one shared document from D, Zipf popularity, plus a
unique suffix), but each request is submitted at its own arrival time to a vLLM AsyncLLM engine and
TTFT is measured on the client side (submission -> first output), so it includes queueing.
The arrival schedule is generated for the whole system (seeded) and is identical for TP=2 and for the
two copies; each copy serves only the requests routed to it, at their original arrival times.

Writes results/raw/pserve_<platform>_<tag>_<stamp>[_r<k>].csv (one row per config) and _req.csv.
"""
import argparse
import asyncio
import csv
import datetime as dt
import json
import os
import random
import socket
import sys
import time

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ALLREDUCE_USE_FLASHINFER", "0")
os.environ.setdefault("VLLM_ALLREDUCE_USE_SYMM_MEM", "0")
sys.path.insert(0, os.path.dirname(__file__))
from prefix_cache_bench import make_trace  # noqa: E402

T0 = time.perf_counter()


def log(msg):
    print(f"[pserve {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--platform", required=True)
    p.add_argument("--tag", default="pserve")
    p.add_argument("--docs", default="32,128,512")
    p.add_argument("--rates", default="40,70", help="system-wide arrival rates (requests/s)")
    p.add_argument("--n-req", type=int, default=768)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--doc-len", type=int, default=1024)
    p.add_argument("--suffix-len", type=int, default=64)
    p.add_argument("--out-len", type=int, default=16)
    p.add_argument("--zipf", default="1.0")
    p.add_argument("--blocks", type=int, required=True)
    p.add_argument("--nreplicas", type=int, default=1)
    p.add_argument("--replica", type=int, default=0)
    p.add_argument("--policies", default="random,affinity")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-budget", type=float, default=300)
    p.add_argument("--outdir", default="results/raw")
    return p.parse_args()


def q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(f * len(xs)))] if xs else float("nan")


async def run_config(engine, sp, reqs, arrivals, mine):
    t_start = time.perf_counter() + 0.5
    res = {}

    async def one(r):
        rid, doc, toks = r
        delay = t_start + arrivals[rid] - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        t_sub = time.perf_counter()
        ttft, cached, last = None, 0, None
        async for out in engine.generate({"prompt_token_ids": toks}, sp, request_id=f"r{rid}-{t_sub}"):
            if ttft is None:
                ttft = time.perf_counter() - t_sub
            last = out
        cached = (last.num_cached_tokens or 0) if last is not None else 0
        res[rid] = (ttft, time.perf_counter() - t_sub, cached, len(toks), t_sub - t_start - arrivals[rid])

    await asyncio.gather(*(one(r) for r in mine))
    return res, time.perf_counter() - t_start


async def amain(a):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    t = time.perf_counter()
    eargs = AsyncEngineArgs(model=a.model, tensor_parallel_size=a.tp, dtype="bfloat16",
                            max_model_len=a.doc_len + a.suffix_len + a.out_len + 32,
                            max_num_seqs=a.max_num_seqs, gpu_memory_utilization=0.90,
                            enable_prefix_caching=True, num_gpu_blocks_override=a.blocks, seed=0,
                            compilation_config={"pass_config": {"fuse_allreduce_rms": False}})
    engine = AsyncLLM.from_engine_args(eargs)
    init_s = time.perf_counter() - t
    tok = engine.get_tokenizer()
    vocab = tok.vocab_size
    log(f"engine ready in {init_s:.1f}s")
    sp = SamplingParams(max_tokens=a.out_len, min_tokens=a.out_len, ignore_eos=True, temperature=0.0)
    # warm-up
    async for _ in engine.generate({"prompt_token_ids": [1000] * 300}, sp, request_id="warm"):
        pass
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    sfx = f"_r{a.replica}" if a.nreplicas > 1 else ""
    base = os.path.join(a.outdir, f"pserve_{a.platform}_{a.tag}_{stamp}{sfx}")
    os.makedirs(a.outdir, exist_ok=True)
    rows, reqrows = [], []
    policies = a.policies.split(",") if a.nreplicas > 1 else ["all"]
    for zs in [float(z) for z in a.zipf.split(",")]:
        for D in [int(x) for x in a.docs.split(",")]:
            reqs, rand_route = make_trace(D, a, vocab, zs)
            for rate in [float(x) for x in a.rates.split(",")]:
                arng = random.Random(9000 + 1000 * a.seed + D + int(rate))
                arrivals, tt = [], 0.0
                for _ in reqs:
                    tt += arng.expovariate(rate)
                    arrivals.append(tt)
                for pol in policies:
                    if time.perf_counter() - T0 > a.time_budget - arrivals[-1] - 10:
                        log(f"time budget: skip z={zs} D={D} rate={rate} {pol}")
                        continue
                    if pol == "all":
                        mine = reqs
                    elif pol == "random":
                        mine = [r for r in reqs if rand_route[r[0]] == a.replica]
                    else:
                        mine = [r for r in reqs if r[1] % a.nreplicas == a.replica]
                    await engine.reset_prefix_cache()
                    res, wall = await run_config(engine, sp, reqs, arrivals, mine)
                    tt_ms = [v[0] * 1e3 for v in res.values() if v[0] is not None]
                    e2e = [v[1] * 1e3 for v in res.values()]
                    pt = sum(v[3] for v in res.values())
                    ct = sum(v[2] for v in res.values())
                    lag = max(v[4] for v in res.values()) * 1e3
                    row = dict(platform=a.platform, tag=a.tag, model=os.path.basename(a.model.rstrip("/")),
                               tp=a.tp, nreplicas=a.nreplicas, replica=a.replica, policy=pol, zipf=zs, D=D,
                               rate=rate, n_req=len(mine), wall_s=f"{wall:.3f}",
                               hit_frac=f"{ct / max(1, pt):.4f}",
                               ttft_p50_ms=f"{q(tt_ms, .5):.2f}", ttft_p90_ms=f"{q(tt_ms, .9):.2f}",
                               ttft_p99_ms=f"{q(tt_ms, .99):.2f}",
                               ttft_mean_ms=f"{sum(tt_ms) / max(1, len(tt_ms)):.2f}",
                               e2e_p50_ms=f"{q(e2e, .5):.2f}", max_submit_lag_ms=f"{lag:.2f}")
                    rows.append(row)
                    for rid, v in res.items():
                        reqrows.append(dict(zipf=zs, D=D, rate=rate, policy=pol, replica=a.replica, req=rid,
                                            ttft_ms=f"{v[0] * 1e3:.3f}", e2e_ms=f"{v[1] * 1e3:.3f}",
                                            cached=v[2], prompt=v[3]))
                    log(f"z={zs} D={D:4d} rate={rate:5.1f} {pol:8s} n={len(mine):4d} hit={row['hit_frac']} "
                        f"ttft p50={row['ttft_p50_ms']} p90={row['ttft_p90_ms']} p99={row['ttft_p99_ms']} "
                        f"lag={lag:.1f}ms")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(base + "_req.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reqrows[0]))
        w.writeheader()
        w.writerows(reqrows)
    json.dump(dict(vars(a), host=socket.gethostname(), init_s=init_s,
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   step=os.environ.get("VTP_STEP"), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                   git_commit=os.environ.get("VTP_GIT")), open(base + ".meta.json", "w"), indent=2)
    log(f"wrote {base}.csv")
    engine.shutdown()


def main():
    a = parse_args()
    asyncio.run(amain(a))


if __name__ == "__main__":
    main()
