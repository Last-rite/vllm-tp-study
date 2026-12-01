#!/usr/bin/env python3
"""P1 serving mode: TTFT under Poisson arrivals, TP=2 vs two copies (random / affinity routing).

Usage: p1_serve_analysis.py --tp2 pserve_..._tp2_*.csv --dp pserve_..._r0.csv pserve_..._r1.csv --out DIR
Combines per-request rows (the _req.csv next to each csv) per (zipf, D, rate, system).
"""
import argparse
import csv
import os
from collections import defaultdict


def q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(f * len(xs)))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp2", required=True)
    ap.add_argument("--dp", nargs=2, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    groups = defaultdict(list)
    for f, sysname in [(a.tp2, "tp2")] + [(x, None) for x in a.dp]:
        for r in csv.DictReader(open(f.replace(".csv", "_req.csv"))):
            s = sysname or f"dp_{r['policy']}"
            groups[(float(r["zipf"]), int(r["D"]), float(r["rate"]), s)].append(r)
    out = []
    for (z, D, rate, s), rs in sorted(groups.items()):
        tt = [float(r["ttft_ms"]) for r in rs]
        pt = sum(int(r["prompt"]) for r in rs)
        ct = sum(int(r["cached"]) for r in rs)
        n = defaultdict(int)
        for r in rs:
            n[r["replica"]] += 1
        out.append(dict(zipf=z, D=D, rate=rate, system=s, n=len(rs), hit_frac=round(ct / max(1, pt), 4),
                        ttft_p50_ms=round(q(tt, .5), 2), ttft_p90_ms=round(q(tt, .9), 2),
                        ttft_p99_ms=round(q(tt, .99), 2), ttft_mean_ms=round(sum(tt) / len(tt), 2),
                        imbalance=round(max(n.values()) / (len(rs) / len(n)), 3)))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "p1_serve_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"z={r['zipf']} D={r['D']:4d} rate={r['rate']:5.1f} {r['system']:12s} n={r['n']:4d} hit={r['hit_frac']:.3f} "
              f"p50={r['ttft_p50_ms']:7.2f} p90={r['ttft_p90_ms']:7.2f} p99={r['ttft_p99_ms']:7.2f} imb={r['imbalance']}")


if __name__ == "__main__":
    main()
