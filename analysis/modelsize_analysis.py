#!/usr/bin/env python3
"""Original topic, model-size axis: TP=2 vs two TP=1 copies for Qwen3-1.7B / 4B / 8B on H100.

Reads the main sweeps (input 256, output 128, batches 1..64) results/raw/h100_<model>_tp{1,2}_main_*.csv
and compares, at equal total load B (requests in flight on the GPU pair):
  TP=2           : one engine with B requests            -> throughput B / tpot_tp2(B)
  two copies     : two TP=1 engines with B/2 each         -> throughput B / tpot_tp1(B/2)
  ratio = copies / TP2 (>1: two copies win)
Also latency speedup S2 = tpot_tp1(B) / tpot_tp2(B), and the analytical model's predictions
(roofline + all-reduce alpha/beta calibrated on TP=1 and the all-reduce microbenchmark).
Writes results/analysis/modelsize/modelsize_summary.csv
"""
import csv
import glob
import json
import os
import statistics as st
import sys

F, BW = 989e12, 3350e9
EC, EM = 0.6306, 0.7535
ALPHA, BETA = 20.23e-6, 242.3e9

QWEN3 = {  # hidden, layers, q heads, kv heads, head_dim, intermediate, vocab, tied
    "Qwen3-1.7B": (2048, 28, 16, 8, 128, 6144, 151936, True),
    "Qwen3-4B": (2560, 36, 32, 8, 128, 9728, 151936, True),
    "Qwen3-8B": (4096, 36, 32, 8, 128, 12288, 151936, False),
    "Qwen3-14B": (5120, 40, 40, 8, 128, 17408, 151936, False),
}


def mparams(name):
    h, L, qh, kv, hd, I, V, tied = QWEN3[name]
    per = h * qh * hd * 2 + h * kv * hd * 2 + 3 * h * I + 2 * h
    tot = L * per + V * h + (0 if tied else V * h) + h
    return dict(L=L, h=h, P=L * per + V * h, W=tot * 2, kvpt=2 * L * kv * hd * 2)


def ar(n, p):
    return 0 if p == 1 else ALPHA + 2 * (p - 1) / p * n / BETA


def decode(m, B, p, ctx=320):
    tc = 2 * m["P"] * B / (p * F * EC)
    tm = (m["W"] + B * ctx * m["kvpt"]) / (p * BW * EM)
    return max(tc, tm) + 2 * m["L"] * ar(B * m["h"] * 2, p)


def load(model, tp):
    rows = []
    # 1.7B/4B sweeps live in results/raw/modelsize/ so that analysis/model.py (8B only) skips them
    for f in sorted(glob.glob(f"results/raw/h100_{model}_tp{tp}_main_*.csv")
                    + glob.glob(f"results/raw/modelsize/h100_{model}_tp{tp}_main_*.csv")):
        rows += list(csv.DictReader(open(f)))
    by = {}
    for r in rows:
        if r.get("tag", "main") != "main" or r.get("enforce_eager", "0") not in ("0", "False", "false"):
            continue
        if r.get("disable_custom_all_reduce", "0") not in ("0", "False", "false"):
            continue
        by.setdefault(int(r["batch"]), []).append(float(r["tpot_s"]))
    return {b: st.median(v) for b, v in by.items()}


def main():
    out = []
    for name in ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]:
        t1, t2 = load(name, 1), load(name, 2)
        if not t1 or not t2:
            print(f"{name}: missing data (tp1 {len(t1)} batches, tp2 {len(t2)})")
            continue
        m = mparams(name)
        for B in sorted(t2):
            row = dict(model=name, B=B, tpot_tp1_ms=t1.get(B, float("nan")) * 1e3, tpot_tp2_ms=t2[B] * 1e3)
            row["S2_meas"] = t1[B] / t2[B] if B in t1 else float("nan")
            row["S2_pred"] = decode(m, B, 1) / decode(m, B, 2)
            if B % 2 == 0 and B // 2 in t1:
                row["copies_over_tp2_meas"] = t2[B] / t1[B // 2]
            else:
                row["copies_over_tp2_meas"] = float("nan")
            row["copies_over_tp2_pred"] = decode(m, B, 2) / decode(m, B // 2, 1) if B >= 2 else float("nan")
            out.append(row)
    os.makedirs("results/analysis/modelsize", exist_ok=True)
    with open("results/analysis/modelsize/modelsize_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{'model':11} {'B':>3} {'tp1ms':>7} {'tp2ms':>7} {'S2':>5} {'S2pred':>6} {'cp/tp2':>6} {'pred':>5}")
    for r in out:
        print(f"{r['model']:11} {r['B']:3d} {r['tpot_tp1_ms']:7.2f} {r['tpot_tp2_ms']:7.2f} {r['S2_meas']:5.2f} "
              f"{r['S2_pred']:6.2f} {r['copies_over_tp2_meas']:6.2f} {r['copies_over_tp2_pred']:5.2f}")


if __name__ == "__main__":
    sys.exit(main())
