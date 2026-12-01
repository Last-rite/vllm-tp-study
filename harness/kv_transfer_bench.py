#!/usr/bin/env python3
"""Stage 1 of the KV-replication proposal: how much does it cost to move KV between two GPUs?

Measures, on one node with two GPUs (cuda:0 = donor, cuda:1 = receiver):

  1. raw:    one contiguous copy of n bytes, n = 4 KiB .. 256 MiB, three paths:
               p2p   - device-to-device copy (NVLink / PCIe P2P when available)
               host  - device -> pinned host -> device (what a GPU pair without P2P must do)
             each timed two ways: "sync" (one copy, then wait: latency incl. launch) and
             "stream" (100 copies back-to-back, divided by 100: pipelined cost per copy).
  2. tiles:  KV-shaped transfers for Qwen3-8B: k demanded tiles of w token rows, over the
             34 deep layers (row = 2 x 8 KV heads x 128 dims x 2 B = 4 KiB per layer), using
               per_tile   - one copy per (tile, layer)                 -> k*34 copies
               per_layer  - gather rows on donor, one copy per layer, scatter -> 34 copies
               packed     - gather all layers into one buffer, 1 copy, scatter
               span       - the whole contiguous passage (k*w rows), one copy per layer
             (the passage case is what "whole-passage replication" would move).

Writes results/raw/kvxfer_<platform>_<stamp>.csv and .meta.json. Needs 2 GPUs (or --dry-run
on CPU to test the code paths). Total runtime is about 1-2 minutes on H100.

  python harness/kv_transfer_bench.py --platform h100
"""
import argparse
import csv
import datetime as dt
import json
import os
import socket
import statistics
import time

L_DEEP, ROW_ELEMS = 34, 2 * 8 * 128          # Qwen3-8B: 36 layers - 2 dense check layers; K+V
ROW_BYTES = ROW_ELEMS * 2                     # bf16 -> 4096 B per token row per layer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--platform", required=True)
    p.add_argument("--outdir", default="results/raw")
    p.add_argument("--src-tokens", type=int, default=4096, help="rows held in each KV store")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--dry-run", action="store_true", help="CPU only, tiny sizes, tests code paths")
    return p.parse_args()


def main():
    a = parse_args()
    import torch
    t_start = time.perf_counter()
    if a.dry_run:
        d0 = d1 = torch.device("cpu")
        a.src_tokens, a.warmup, a.iters = 256, 2, 3
        sync = lambda: None  # noqa: E731
    else:
        assert torch.cuda.device_count() >= 2, "needs 2 GPUs"
        d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
        sync = lambda: (torch.cuda.synchronize(d0), torch.cuda.synchronize(d1))  # noqa: E731
    dtype = torch.bfloat16
    p2p = (not a.dry_run) and torch.cuda.can_device_access_peer(0, 1)

    def timeit(fn, stream_mode):
        for _ in range(a.warmup):
            fn()
        sync()
        if stream_mode:            # back-to-back, amortized per op
            t = time.perf_counter()
            for _ in range(a.iters):
                fn()
            sync()
            per = (time.perf_counter() - t) / a.iters
            return per, per, per
        xs = []
        for _ in range(a.iters):   # one op, wait, repeat
            t = time.perf_counter()
            fn()
            sync()
            xs.append(time.perf_counter() - t)
        xs.sort()
        return statistics.median(xs), xs[len(xs) // 10], xs[(9 * len(xs)) // 10]

    rows = []

    def rec(kind, path, method, tiles, width, nbytes, ncopies, mode, t):
        med, p10, p90 = t
        rows.append(dict(platform=a.platform, kind=kind, path=path, method=method, tiles=tiles,
                         width=width, bytes=nbytes, copies=ncopies, mode=mode,
                         time_us=f"{med * 1e6:.2f}", p10_us=f"{p10 * 1e6:.2f}", p90_us=f"{p90 * 1e6:.2f}",
                         gbps=f"{nbytes / med / 1e9:.3f}"))

    # ---- 1. raw contiguous copies -------------------------------------------------------
    pin = not a.dry_run
    sizes = [2 ** k for k in range(12, 29, 2)] if not a.dry_run else [4096, 65536]   # 4 KiB..256 MiB
    for n in sizes:
        src = torch.empty(n // 2, dtype=dtype, device=d0).fill_(1)
        dst = torch.empty(n // 2, dtype=dtype, device=d1)
        hst = torch.empty(n // 2, dtype=dtype, pin_memory=pin)

        def f_p2p():
            dst.copy_(src, non_blocking=True)

        def f_host():
            hst.copy_(src, non_blocking=True)
            dst.copy_(hst, non_blocking=True)

        for path, fn in (("p2p", f_p2p), ("host", f_host)):
            for mode in ("sync", "stream"):
                rec("raw", path, "contig", 1, n // ROW_BYTES, n, 1 if path == "p2p" else 2, mode,
                    timeit(fn, mode == "stream"))
        del src, dst, hst

    # ---- 2. KV-shaped tile transfers ----------------------------------------------------
    S = a.src_tokens
    src_store = torch.randn(L_DEEP, S, ROW_ELEMS, dtype=dtype, device=d0)
    dst_store = torch.zeros(L_DEEP, S, ROW_ELEMS, dtype=dtype, device=d1)
    g = torch.Generator().manual_seed(0)
    for w in (1, 4, 16):
        for k in (1, 4, 16, 64):
            if k * w * 2 > S:
                continue
            # k non-overlapping tiles at random tile-aligned offsets (donor and receiver differ)
            slots = S // w
            so = (torch.randperm(slots, generator=g)[:k] * w).tolist()
            do = (torch.randperm(slots, generator=g)[:k] * w).tolist()
            sidx = torch.tensor([o + i for o in so for i in range(w)], device=d0)
            didx = torch.tensor([o + i for o in do for i in range(w)], device=d1)
            nrows = k * w
            nbytes = L_DEEP * nrows * ROW_BYTES
            pk_src = torch.empty(L_DEEP, nrows, ROW_ELEMS, dtype=dtype, device=d0)
            pk_dst = torch.empty(L_DEEP, nrows, ROW_ELEMS, dtype=dtype, device=d1)
            pk_hst = torch.empty(L_DEEP, nrows, ROW_ELEMS, dtype=dtype, pin_memory=pin)

            def per_tile():
                for l in range(L_DEEP):
                    for s0, d0_ in zip(so, do):
                        dst_store[l, d0_:d0_ + w].copy_(src_store[l, s0:s0 + w], non_blocking=True)

            def per_layer():
                for l in range(L_DEEP):
                    torch.index_select(src_store[l], 0, sidx, out=pk_src[l])
                    pk_dst[l].copy_(pk_src[l], non_blocking=True)
                    dst_store[l].index_copy_(0, didx, pk_dst[l])

            def packed():
                torch.index_select(src_store, 1, sidx, out=pk_src)
                pk_dst.copy_(pk_src, non_blocking=True)
                dst_store.index_copy_(1, didx, pk_dst)

            def packed_host():
                torch.index_select(src_store, 1, sidx, out=pk_src)
                pk_hst.copy_(pk_src, non_blocking=True)
                pk_dst.copy_(pk_hst, non_blocking=True)
                dst_store.index_copy_(1, didx, pk_dst)

            def span():
                for l in range(L_DEEP):
                    dst_store[l, :nrows].copy_(src_store[l, :nrows], non_blocking=True)

            for method, fn, path, nc in (("per_tile", per_tile, "p2p", k * L_DEEP),
                                         ("per_layer", per_layer, "p2p", L_DEEP),
                                         ("packed", packed, "p2p", 1),
                                         ("packed", packed_host, "host", 2),
                                         ("span", span, "p2p", L_DEEP)):
                rec("tiles", path, method, k, w, nbytes, nc, "sync", timeit(fn, False))
        print(f"[kvxfer {time.perf_counter() - t_start:6.1f}s] width {w} done", flush=True)

    # correctness spot check: re-run the last packed transfer (span may have overwritten rows)
    dst_store.zero_()
    packed()
    sync()
    ok = bool(torch.equal(dst_store[:, didx].to("cpu"), src_store[:, sidx].to("cpu")))

    os.makedirs(a.outdir, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = os.path.join(a.outdir, f"kvxfer_{a.platform}_{stamp}")
    with open(base + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    meta = dict(platform=a.platform, host=socket.gethostname(), torch=torch.__version__,
                p2p_access=p2p, dry_run=a.dry_run, src_tokens=a.src_tokens, warmup=a.warmup,
                iters=a.iters, row_bytes=ROW_BYTES, deep_layers=L_DEEP, correctness_ok=ok,
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if not a.dry_run else [],
                step=os.environ.get("VTP_STEP"), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                git_commit=os.environ.get("VTP_GIT"), log=os.environ.get("VTP_LOG"))
    with open(base + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[kvxfer {time.perf_counter() - t_start:6.1f}s] p2p_access={p2p} correctness_ok={ok} "
          f"rows={len(rows)} -> {base}.csv", flush=True)


if __name__ == "__main__":
    main()
