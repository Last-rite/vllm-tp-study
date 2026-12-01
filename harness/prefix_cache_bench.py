#!/usr/bin/env python3
"""Proposal 1: one shared KV cache (TP=2) or two caches (two TP=1 copies) under prefix reuse.

Requests = one shared document (doc_len tokens, chosen by Zipf popularity out of D documents)
+ a unique suffix, with a short output. vLLM prefix caching is ON. The KV cache is shrunk with
num_gpu_blocks_override so that the "working set > cache" regime is reached in short runs; the
TP=1 : TP=2 capacity ratio is kept at the measured 393,088 : 908,128 tokens (= 1 : 2.31).

Requests arrive in waves (one llm.generate call per wave, in arrival order), so equal offered
load means: TP=2 takes waves of 2w, each TP=1 copy takes waves of w from its share.

Modes
  --nreplicas 1                    TP run (use --tp 2): all requests go to this engine
  --nreplicas 2 --replica k        one copy of a two-copy system; this process serves only the
                                   requests routed to replica k, for each --policies entry:
                                     random   : uniform random replica per request
                                     affinity : replica = doc_id % 2 (all requests for a doc
                                                go to the same copy -> no duplicated documents)

Writes results/raw/pcache_<platform>_<tag>_<stamp>[_r<k>].csv (one row per config) and
..._req.csv (one row per request).
"""
import argparse
import csv
import datetime as dt
import json
import os
import random
import socket
import time

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ALLREDUCE_USE_FLASHINFER", "0")
os.environ.setdefault("VLLM_ALLREDUCE_USE_SYMM_MEM", "0")

T0 = time.perf_counter()


def log(msg):
    print(f"[pcache {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--platform", required=True)
    p.add_argument("--tag", default="pcache")
    p.add_argument("--docs", default="8,16,32,48,64,128", help="working-set sizes D (documents)")
    p.add_argument("--n-req", type=int, default=512, help="requests per config (whole system)")
    p.add_argument("--wave", type=int, default=8, help="requests per wave for THIS engine")
    p.add_argument("--doc-len", type=int, default=1024)
    p.add_argument("--suffix-len", type=int, default=64)
    p.add_argument("--out-len", type=int, default=16)
    p.add_argument("--zipf", default="1.0", help="Zipf skew(s), comma separated")
    p.add_argument("--blocks", type=int, required=True, help="num_gpu_blocks_override (16 tokens/block)")
    p.add_argument("--nreplicas", type=int, default=1)
    p.add_argument("--replica", type=int, default=0)
    p.add_argument("--policies", default="random,affinity")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-budget", type=float, default=300)
    p.add_argument("--outdir", default="results/raw")
    return p.parse_args()


def zipf_choice(rng, n, s, k):
    w = [1.0 / (i + 1) ** s for i in range(n)]
    return rng.choices(range(n), weights=w, k=k)


def make_trace(D, a, vocab, zs):
    rng = random.Random(1000 * a.seed + D + int(100 * zs))
    lo, hi = 1000, vocab - 1000
    docs = [[rng.randrange(lo, hi) for _ in range(a.doc_len)] for _ in range(D)]
    doc_of = zipf_choice(rng, D, zs, a.n_req)
    reqs = []
    for i, d in enumerate(doc_of):
        suf = [rng.randrange(lo, hi) for _ in range(a.suffix_len)]
        reqs.append((i, d, docs[d] + suf))
    route_rng = random.Random(7 + 1000 * a.seed + D)
    rand_route = [route_rng.randrange(2) for _ in range(a.n_req)]
    return reqs, rand_route


def main():
    a = parse_args()
    from vllm import LLM, SamplingParams
    t = time.perf_counter()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, dtype="bfloat16",
              max_model_len=a.doc_len + a.suffix_len + a.out_len + 32,
              max_num_seqs=a.wave, gpu_memory_utilization=0.90,
              enable_prefix_caching=True, num_gpu_blocks_override=a.blocks,
              seed=0, disable_log_stats=False,
              compilation_config={"pass_config": {"fuse_allreduce_rms": False}})
    init_s = time.perf_counter() - t
    cc = llm.llm_engine.vllm_config.cache_config
    cap = int(cc.num_gpu_blocks) * int(cc.block_size)
    log(f"engine ready in {init_s:.1f}s, KV capacity {cap} tokens (block {cc.block_size})")
    vocab = llm.get_tokenizer().vocab_size
    sp = SamplingParams(max_tokens=a.out_len, min_tokens=a.out_len, ignore_eos=True, temperature=0.0)

    # warm-up (compile / graphs), then drop its cache entries
    llm.generate([{"prompt_token_ids": [1000 + i] * 200} for i in range(a.wave)], sp, use_tqdm=False)
    llm.reset_prefix_cache()

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    sfx = f"_r{a.replica}" if a.nreplicas > 1 else ""
    base = os.path.join(a.outdir, f"pcache_{a.platform}_{a.tag}_{stamp}{sfx}")
    os.makedirs(a.outdir, exist_ok=True)
    rows, reqrows = [], []
    policies = a.policies.split(",") if a.nreplicas > 1 else ["all"]
    cfgs = [(zs, D) for zs in [float(z) for z in a.zipf.split(",")] for D in [int(x) for x in a.docs.split(",")]]
    for zs, D in cfgs:
        reqs, rand_route = make_trace(D, a, vocab, zs)
        for pol in policies:
            if time.perf_counter() - T0 > a.time_budget:
                log(f"time budget reached, skipping z={zs} D={D} {pol}")
                continue
            if pol == "all":
                mine = reqs
            elif pol == "random":
                mine = [r for r in reqs if rand_route[r[0]] == a.replica]
            elif pol == "affinity":
                mine = [r for r in reqs if r[1] % a.nreplicas == a.replica]
            else:
                raise SystemExit(f"unknown policy {pol}")
            llm.reset_prefix_cache()
            ttfts, cached, prompt_tok, wave_s = [], 0, 0, []
            t_cfg = time.perf_counter()
            for w0 in range(0, len(mine), a.wave):
                wave = mine[w0:w0 + a.wave]
                tw = time.perf_counter()
                outs = llm.generate([{"prompt_token_ids": r[2]} for r in wave], sp, use_tqdm=False)
                wave_s.append(time.perf_counter() - tw)
                for r, o in zip(wave, outs):
                    nc = o.num_cached_tokens or 0
                    m = o.metrics
                    ttft = getattr(m, "first_token_latency", None) if m is not None else None
                    cached += nc
                    prompt_tok += len(r[2])
                    ttfts.append(ttft)
                    reqrows.append(dict(zipf=zs, D=D, policy=pol, replica=a.replica, req=r[0], doc=r[1],
                                        wave=w0 // a.wave, cached=nc, prompt=len(r[2]),
                                        ttft_ms=f"{ttft * 1e3:.3f}" if ttft else ""))
            total = time.perf_counter() - t_cfg
            tt = sorted(x for x in ttfts if x)
            q = (lambda f: tt[min(len(tt) - 1, int(f * len(tt)))] * 1e3 if tt else float("nan"))
            row = dict(platform=a.platform, tag=a.tag, model=os.path.basename(a.model.rstrip("/")),
                       tp=a.tp, nreplicas=a.nreplicas, replica=a.replica, policy=pol, D=D,
                       doc_len=a.doc_len, zipf=zs, capacity_tokens=cap, wave=a.wave,
                       n_req=len(mine), total_s=f"{total:.4f}", prompt_tokens=prompt_tok,
                       cached_tokens=cached, hit_frac=f"{cached / max(1, prompt_tok):.4f}",
                       ttft_mean_ms=f"{sum(tt) / max(1, len(tt)) * 1e3:.3f}",
                       ttft_p50_ms=f"{q(0.5):.3f}", ttft_p95_ms=f"{q(0.95):.3f}",
                       wave_mean_ms=f"{sum(wave_s) / max(1, len(wave_s)) * 1e3:.3f}")
            rows.append(row)
            log(f"z={zs} D={D:4d} {pol:8s} n={len(mine):4d} total={total:6.2f}s hit={row['hit_frac']} "
                f"ttft p50={row['ttft_p50_ms']}ms p95={row['ttft_p95_ms']}ms")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(base + "_req.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reqrows[0]))
        w.writeheader()
        w.writerows(reqrows)
    meta = dict(vars(a), host=socket.gethostname(), init_s=init_s, capacity_tokens=cap,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                step=os.environ.get("VTP_STEP"), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                git_commit=os.environ.get("VTP_GIT"), log=os.environ.get("VTP_LOG"))
    with open(base + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log(f"wrote {base}.csv")


if __name__ == "__main__":
    main()
