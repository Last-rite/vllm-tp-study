#!/usr/bin/env python3
"""Proposal 1 analysis: TP=2 (one shared prefix cache) vs two TP=1 copies (two caches).

Input: results/raw/pcache_h100_<tag>_*.csv (+ _req.csv) from harness/prefix_cache_bench.py.
Output: results/analysis/p1/p1_summary.csv (one row per zipf x D x system) and a printed table.
  system = tp2 | dp_random | dp_affinity
  makespan_s : TP=2 total time, or the slower of the two copies (they run concurrently)
  hit_frac   : prefix-cache hit tokens / prompt tokens, whole system
  ttft p50/p95 over all requests of the system
  imbalance  : requests on the busier copy / mean requests per copy (two-copy systems)
"""
import argparse
import csv
import glob
import os
from collections import defaultdict


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp2", nargs="+", required=True, help="pcache TP=2 csv (not _req)")
    ap.add_argument("--dp", nargs="+", required=True, help="pcache two-copy csvs (_r0, _r1)")
    ap.add_argument("--out", default="results/analysis/p1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = []
    # TP=2
    for f in a.tp2:
        rq = read(f.replace(".csv", "_req.csv"))
        for row in read(f):
            z, D = float(row["zipf"]), int(row["D"])
            tt = [float(r["ttft_ms"]) for r in rq if float(r["zipf"]) == z and int(r["D"]) == D and r["ttft_ms"]]
            out.append(dict(zipf=z, D=D, system="tp2", capacity_tokens=row["capacity_tokens"],
                            n_req=int(row["n_req"]), makespan_s=float(row["total_s"]),
                            hit_frac=float(row["hit_frac"]), ttft_p50_ms=pct(tt, 0.5),
                            ttft_p95_ms=pct(tt, 0.95), ttft_mean_ms=sum(tt) / max(1, len(tt)),
                            imbalance=1.0))
    # two copies
    agg = defaultdict(list)
    reqs = defaultdict(list)
    for f in a.dp:
        for row in read(f):
            agg[(float(row["zipf"]), int(row["D"]), row["policy"])].append(row)
        for r in read(f.replace(".csv", "_req.csv")):
            if r["ttft_ms"]:
                reqs[(float(r["zipf"]), int(r["D"]), r["policy"])].append(float(r["ttft_ms"]))
    for (z, D, pol), rows in sorted(agg.items()):
        if len(rows) != 2:
            print(f"skip z={z} D={D} {pol}: {len(rows)} replica rows")
            continue
        n = [int(r["n_req"]) for r in rows]
        pt = sum(int(r["prompt_tokens"]) for r in rows)
        ct = sum(int(r["cached_tokens"]) for r in rows)
        tt = reqs[(z, D, pol)]
        out.append(dict(zipf=z, D=D, system=f"dp_{pol}", capacity_tokens=rows[0]["capacity_tokens"],
                        n_req=sum(n), makespan_s=max(float(r["total_s"]) for r in rows),
                        hit_frac=ct / max(1, pt), ttft_p50_ms=pct(tt, 0.5), ttft_p95_ms=pct(tt, 0.95),
                        ttft_mean_ms=sum(tt) / max(1, len(tt)), imbalance=max(n) / (sum(n) / 2)))
    out.sort(key=lambda r: (r["zipf"], r["D"], r["system"]))
    with open(os.path.join(a.out, "p1_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{'zipf':>5} {'D':>5} {'system':12} {'makespan_s':>10} {'hit':>6} {'p50ms':>7} {'p95ms':>7} {'imb':>5}")
    for r in out:
        print(f"{r['zipf']:5.1f} {r['D']:5d} {r['system']:12} {r['makespan_s']:10.2f} {r['hit_frac']:6.3f} "
              f"{r['ttft_p50_ms']:7.1f} {r['ttft_p95_ms']:7.1f} {r['imbalance']:5.2f}")


if __name__ == "__main__":
    main()
