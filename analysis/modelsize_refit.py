#!/usr/bin/env python3
"""Refit the decode model on all three model sizes (1.7B, 4B, 8B; TP=1 and TP=2; B=1..64).

T_step = T0 + bytes_read / (p * BW_eff) + n_ar * alpha_eff * [p > 1]
  bytes_read = weights (+ embedding again for the LM head when tied) + B * ctx * KV bytes per token
  n_ar = 2 * layers (all-reduces per step); ctx = 256 + 64 (mean context during the 128-token decode)
Linear least squares in (T0, 1/BW_eff, alpha_eff). Prints fit, residuals and the predicted
copies/TP2 throughput ratio per model and batch, and writes results/analysis/modelsize/refit.csv.
"""
import csv
import glob
import importlib.util
import os
import statistics as st

import numpy as np

spec = importlib.util.spec_from_file_location("m", os.path.join(os.path.dirname(__file__), "modelsize_analysis.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

CTX = 320


def bytes_read(name, B):
    h, L, qh, kv, hd, I, V, tied = m.QWEN3[name]
    p = m.mparams(name)
    w = p["W"] + (V * h * 2 if tied else 0)
    return w + B * CTX * p["kvpt"], 2 * L


X, y, keys = [], [], []
for name in ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]:
    for tp in (1, 2):
        t = m.load(name, tp)
        for B, v in t.items():
            b, nar = bytes_read(name, B)
            X.append([1.0, b / tp / 1e9, nar if tp == 2 else 0.0])
            y.append(v * 1e3)
            keys.append((name, tp, B))
X, y = np.array(X), np.array(y)
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
T0, x, alpha = coef
pred = X @ coef
print(f"T0 = {T0:.3f} ms, BW_eff = {1000 / x:.0f} GB/s ({1000 / x / 3350:.2f} of 3.35 TB/s), alpha_eff = {alpha * 1e3:.2f} us per all-reduce")
print(f"max |residual| {np.max(np.abs(pred - y) / y) * 100:.1f}%, mean {np.mean(np.abs(pred - y) / y) * 100:.1f}%")
os.makedirs("results/analysis/modelsize", exist_ok=True)
rows = []


def T(name, tp, B):
    b, nar = bytes_read(name, B)
    return T0 + x * b / tp / 1e9 + (alpha * nar if tp == 2 else 0)


for name in ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]:
    for B in (8, 16, 32, 64):
        r = dict(model=name, B=B, tp1_ms=T(name, 1, B), tp2_ms=T(name, 2, B),
                 copies_over_tp2=T(name, 2, B) / T(name, 1, B // 2))
        rows.append(r)
        print(f"{name:11} B={B:3d} TP1 {r['tp1_ms']:.2f} TP2 {r['tp2_ms']:.2f} copies/TP2 {r['copies_over_tp2']:.2f}")
with open("results/analysis/modelsize/refit.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
