#!/usr/bin/env python3
"""Approximate (non-prefix) KV-reuse analysis from the probe pair table.

Inputs: the RAG request trace (JSON) and the exact gate pair table written by
harness/kvreuse_probe.py (NPZ + JSON). For every (copy c, target r) pair of the
same passage the table holds npass = rows passing the layer-5 gate at 4
thresholds, so every policy below is evaluated exactly (no re-running the model).

  A  descriptive: H1 pass-fraction distribution + variance decomposition,
     H2 persistence of a copy's quality over its donor uses, metadata correlations
  B  proposal 2: choosing between two copies held by two GPUs (routing)
  C  proposal 3: cache admission/eviction simulator (+ two-GPU split vs pooled)

Cost model (H100, Qwen3-8B, vLLM, measured):
  prefill_ms(N, A) = 8.8 + 0.0229 * (N*5/36 + A*31/36),  A = rows active in layers 6..36
  NVLink KV pull: 147456 B/token / 396 GB/s + 0.036 ms;  host-staged 55 GB/s + 0.031 ms
  layer-5 V sketch for a cross-GPU probe: 2048 B/token

Only numpy + pandas. Figures are drawn elsewhere (pgfplots) from the CSVs.

  python analysis/kvreuse_analysis.py --trace data_ext/kvtrace_hotpot_2000.json \
      --pairs results/raw/kvprobe_h100_qwen3-8b.npz --pairs-meta results/raw/kvprobe_h100_qwen3-8b.json
"""
import argparse
import heapq
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---------------------------------------------------------------- cost model
T0_MS, K_MS = 8.8, 0.0229
ROW_MS = K_MS * 31 / 36                 # ms saved per reused row (layers 6..36)
KV_BYTES_TOK = 147456                   # all 36 layers, bytes/token
SKETCH_BYTES_TOK = 2048                 # layer-5 V only
NVL_BW, NVL_LAT_MS = 396e9, 0.036
HOST_BW, HOST_LAT_MS = 55e9, 0.031


def prefill_ms(N, A):
    return T0_MS + K_MS * (N * 5 / 36 + A * 31 / 36)


def xfer_ms(tokens, bw=NVL_BW, lat=NVL_LAT_MS, bytes_tok=KV_BYTES_TOK):
    return tokens * bytes_tok / bw * 1e3 + lat


SEED = 0
C_FRACS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
RHOS = [0.3, 0.5, 1.0]
SIM_LEVELS = [1, 2]
POLICIES = ["lru", "lfu", "gdsf", "er", "er_noshare", "oracle"]
EWMA_ALPHA = 0.3
SHRINK_K = 2.0                          # n/(n+K) shrinkage for history_margin_mse


def log(*a):
    print(*a, flush=True)


def corr_pair(x, y):
    x, y = pd.Series(np.asarray(x, float)), pd.Series(np.asarray(y, float))
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].std() == 0 or y[ok].std() == 0:
        return float("nan"), float("nan")
    x, y = x[ok], y[ok]
    return float(x.corr(y)), float(x.rank().corr(y.rank()))   # Spearman = Pearson on avg ranks (no scipy)


def fnum(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def jclean(o):
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    return fnum(o)


# ---------------------------------------------------------------- loading
class Data:
    pass


def load(args):
    D = Data()
    tr = json.load(open(args.trace))
    meta = json.load(open(args.pairs_meta))
    z = np.load(args.pairs)
    D.pass_levels = list(meta.get("pass_levels", [0.95, 0.85, 0.70, 0.50]))
    D.plen = np.asarray(tr["plen"], dtype=np.int64)
    if "plen" in z.files:
        zp = z["plen"]
        if len(zp) != len(D.plen) or (zp != D.plen).any():
            log(f"WARNING: plen in {os.path.basename(args.pairs)} disagrees with the trace; "
                "using the trace (segs lengths) as authoritative")
    reqs = sorted(tr["reqs"], key=lambda q: q["r"])
    max_req = args.max_req
    n_probed = meta.get("n_req_probed")
    if n_probed is not None and n_probed < len(reqs):
        log(f"note: probe covered only {n_probed} requests; restricting to r < {n_probed}")
        max_req = n_probed if max_req is None else min(max_req, n_probed)
    if max_req is not None:
        reqs = [q for q in reqs if q["r"] < max_req]
    D.reqs = reqs
    D.req_r = np.array([q["r"] for q in reqs], dtype=np.int64)
    D.req_N = np.array([len(q["ids"]) for q in reqs], dtype=np.int64)
    D.R = int(D.req_r.max()) + 1
    D.NP = len(D.plen)
    r2i = {int(r): i for i, r in enumerate(D.req_r)}
    D.r2i = r2i

    # passage occurrences in arrival / prompt order
    op, orr, opos, oreq = [], [], [], []
    D.prec = {}                         # (r, pos) -> (frozenset, tuple) of preceding passage ids
    for i, q in enumerate(reqs):
        seen = []
        for p, pos, ln in sorted(q["segs"], key=lambda s: s[1]):
            assert ln == D.plen[p], f"seg length {ln} != plen[{p}]={D.plen[p]}"
            D.prec[(q["r"], pos)] = (frozenset(seen), tuple(seen))
            op.append(p); orr.append(q["r"]); opos.append(pos); oreq.append(i)
            seen.append(p)
    D.occ_p = np.array(op, np.int64); D.occ_r = np.array(orr, np.int64)
    D.occ_pos = np.array(opos, np.int64); D.occ_req = np.array(oreq, np.int64)
    D.occ_len = D.plen[D.occ_p]

    # pair table
    keep = np.isin(z["r_req"], D.req_r) & np.isin(z["c_req"], D.req_r)
    P = {k: z[k][keep] for k in ["passage", "c_req", "r_req", "c_pos", "r_pos",
                                 "mean_s", "mean_logm", "mean_mse"]}
    P["npass"] = z["npass"][keep].astype(np.int64)
    for k in ["passage", "c_req", "r_req", "c_pos", "r_pos"]:
        P[k] = P[k].astype(np.int64)
    pl = D.plen[P["passage"]]
    P["plen"] = pl
    assert (P["c_req"] < P["r_req"]).all(), "copy must precede target"
    assert (P["npass"] >= 0).all() and (P["npass"] <= pl[:, None]).all(), "npass outside [0, plen]"
    assert (np.diff(P["npass"], axis=1) <= 0).all(), "npass must be monotone in the threshold level"
    P["frac"] = P["npass"] / pl[:, None]
    # sort by (r, p, c): target-occurrence groups, c ascending inside
    key = (P["r_req"] * D.NP + P["passage"]) * D.R + P["c_req"]
    o = np.argsort(key, kind="stable")
    for k in list(P):
        P[k] = P[k][o]
    D.key = key[o]
    assert (np.diff(D.key) > 0).all(), "duplicate (c_req, r_req, passage) pairs"
    D.P = P
    D.n = len(key)
    log(f"loaded: {len(reqs)} requests, {len(D.occ_p)} passage occurrences, "
        f"{len(np.unique(D.occ_p))} distinct passages, {D.n} pairs")
    return D


def pair_features(D):
    """Metadata of each pair: preceding-passage Jaccard etc. and the copy's online history."""
    P = D.P
    jac = np.empty(D.n); same_seq = np.empty(D.n, bool)
    prec = D.prec
    for i, (c, cp, r, rp) in enumerate(zip(P["c_req"].tolist(), P["c_pos"].tolist(),
                                           P["r_req"].tolist(), P["r_pos"].tolist())):
        sa, ta = prec[(c, cp)]
        sb, tb = prec[(r, rp)]
        u = len(sa | sb)
        jac[i] = 1.0 if u == 0 else len(sa & sb) / u
        same_seq[i] = ta == tb
    P["jac"] = jac
    P["same_prec_seq"] = same_seq.astype(float)
    P["abs_pos_diff"] = np.abs(P["c_pos"] - P["r_pos"]).astype(float)
    P["gap_req"] = (P["r_req"] - P["c_req"]).astype(float)

    # history of each copy (passage, c_req) over its strictly earlier donor uses (r_req < now)
    df = pd.DataFrame({"p": P["passage"], "c": P["c_req"], "r": P["r_req"], "mse": P["mean_mse"]})
    for l in range(4):
        df[f"f{l}"] = P["frac"][:, l]
    df = df.sort_values(["p", "c", "r"], kind="stable")
    g = df.groupby(["p", "c"], sort=False)
    nprev = g.cumcount().to_numpy()
    hist = {"n": np.empty(D.n)}
    hist["n"][df.index.to_numpy()] = nprev
    for col in ["mse"] + [f"f{l}" for l in range(4)]:
        cs = g[col].cumsum().to_numpy() - df[col].to_numpy()
        m = np.where(nprev > 0, cs / np.maximum(nprev, 1), np.nan)
        arr = np.empty(D.n); arr[df.index.to_numpy()] = m
        hist[col] = arr
    # global running mean over all pairs with r_req < now (prior: nominal pass level)
    o = np.argsort(P["r_req"], kind="stable")
    rs = P["r_req"][o]
    nbefore = np.searchsorted(rs, P["r_req"], side="left")
    glob = {}
    for col, vals in [("mse", P["mean_mse"].astype(float))] + [(f"f{l}", P["frac"][:, l]) for l in range(4)]:
        cs = np.concatenate([[0.0], np.cumsum(vals[o])])
        s = cs[nbefore]
        if col == "mse":
            prior = float(np.nan)
            g_ = np.where(nbefore > 0, s / np.maximum(nbefore, 1), np.nan)
        else:
            prior = D.pass_levels[int(col[1])]
            g_ = np.where(nbefore > 0, s / np.maximum(nbefore, 1), prior)
        glob[col] = g_
    D.hist, D.glob = hist, glob


# ---------------------------------------------------------------- A: descriptive
def part_a(D, out):
    P = D.P
    S = {}
    rows = []
    for l, lv in enumerate(D.pass_levels):
        h, e = np.histogram(P["frac"][:, l], bins=20, range=(0, 1))
        for b in range(20):
            rows.append(dict(level_index=l, pass_level=lv, bin_lo=e[b], bin_hi=e[b + 1],
                             count=int(h[b]), share=h[b] / max(D.n, 1)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "kv_h1_frac_hist.csv"), index=False)

    def share_between(x, groups):
        df = pd.DataFrame({"x": x, "g": groups})
        tot = ((x - x.mean()) ** 2).sum()
        gm = df.groupby("g")["x"].agg(["mean", "size"])
        btw = (gm["size"] * (gm["mean"] - x.mean()) ** 2).sum()
        return float(btw / tot) if tot > 0 else float("nan")

    copy_id = P["passage"] * D.R + P["c_req"]
    targ_id = P["r_req"] * D.NP + P["passage"]
    h1 = {}
    for l, lv in enumerate(D.pass_levels):
        f = P["frac"][:, l]
        d = dict(pass_level=lv, n_pairs=D.n, mean=f.mean(), std=f.std(),
                 cv=f.std() / f.mean() if f.mean() > 0 else float("nan"),
                 p10=np.percentile(f, 10), p50=np.percentile(f, 50), p90=np.percentile(f, 90),
                 share_zero=(f == 0).mean(), share_full=(f == 1).mean(),
                 var_share_between_passage=share_between(f, P["passage"]),
                 var_share_between_copy=share_between(f, copy_id),
                 var_share_between_target=share_between(f, targ_id))
        d["var_share_within_passage"] = 1 - d["var_share_between_passage"]
        gt = pd.DataFrame({"t": targ_id, "f": f}).groupby("t")["f"]
        st = gt.agg(["std", "size", "min", "max"])
        st = st[st["size"] >= 2]
        sd0 = gt.std(ddof=0)[st.index]
        d["targets_with_ge2_copies"] = len(st)
        d["between_copy_std_fixed_target_mean"] = sd0.mean() if len(st) else float("nan")
        d["between_copy_range_fixed_target_mean"] = (st["max"] - st["min"]).mean() if len(st) else float("nan")
        h1[f"level{l}"] = d
    S["h1"] = h1

    # H2 persistence
    df = pd.DataFrame({"passage": P["passage"], "c_req": P["c_req"], "r_req": P["r_req"]})
    for l in range(4):
        df[f"f{l}"] = P["frac"][:, l]
    pmean = df.groupby("passage")[[f"f{l}" for l in range(4)]].transform("mean")
    df = df.sort_values(["passage", "c_req", "r_req"], kind="stable")
    g = df.groupby(["passage", "c_req"], sort=False)
    df["k"] = g.cumcount()
    df["n"] = g["r_req"].transform("size")
    df = df[df["n"] >= 4].copy()
    df["half"] = np.where(df["k"] < df["n"] // 2, "first", "second")
    h2rows, h2 = [], {}
    for l, lv in enumerate(D.pass_levels):
        df["d"] = df[f"f{l}"] - pmean.loc[df.index, f"f{l}"]
        a = df.pivot_table(index=["passage", "c_req", "n"], columns="half",
                           values=[f"f{l}", "d"], aggfunc="mean")
        if len(a) == 0:
            h2[f"level{l}"] = dict(n_copies=0)
            continue
        t = pd.DataFrame({"mean_first": a[(f"f{l}", "first")], "mean_second": a[(f"f{l}", "second")],
                          "dm_first": a[("d", "first")], "dm_second": a[("d", "second")]}).reset_index()
        pr, sp = corr_pair(t["mean_first"], t["mean_second"])
        prw, spw = corr_pair(t["dm_first"], t["dm_second"])
        h2[f"level{l}"] = dict(pass_level=lv, n_copies=len(t), pearson=pr, spearman=sp,
                               pearson_within_passage=prw, spearman_within_passage=spw,
                               mean_abs_change=float((t["mean_second"] - t["mean_first"]).abs().mean()))
        for r_ in t.itertuples(index=False):
            h2rows.append(dict(level_index=l, pass_level=lv, passage=r_.passage, c_req=r_.c_req,
                               n_uses=r_.n, mean_first=r_.mean_first, mean_second=r_.mean_second))
    cols = ["level_index", "pass_level", "passage", "c_req", "n_uses", "mean_first", "mean_second"]
    pd.DataFrame(h2rows, columns=cols).to_csv(os.path.join(out, "kv_h2_persistence.csv"), index=False)
    S["h2"] = h2

    # pass fraction vs pair metadata (and the gate's own summary signals)
    feats = ["jac", "same_prec_seq", "abs_pos_diff", "gap_req", "c_pos", "r_pos", "mean_mse", "mean_logm"]
    crow = []
    for l, lv in enumerate(D.pass_levels):
        for ft in feats:
            pr, sp = corr_pair(P[ft], P["frac"][:, l])
            crow.append(dict(level_index=l, pass_level=lv, feature=ft, pearson=pr, spearman=sp))
    cdf = pd.DataFrame(crow)
    cdf.to_csv(os.path.join(out, "kv_meta_corr.csv"), index=False)
    S["meta_corr"] = {f"level{l}": {r_.feature: dict(pearson=r_.pearson, spearman=r_.spearman)
                                    for r_ in cdf[cdf.level_index == l].itertuples()}
                      for l in range(4)}
    return S


# ---------------------------------------------------------------- B: routing
def part_b(D, out):
    P = D.P
    rng = np.random.default_rng(SEED)
    tkey = P["r_req"] * D.NP + P["passage"]
    _, start, cnt = np.unique(tkey, return_index=True, return_counts=True)
    iA, iB = [], []
    for s, k in zip(start.tolist(), cnt.tolist()):
        if k < 2:
            continue
        allp = k * (k - 1) // 2
        if allp <= 3:
            prs = [(a, b) for a in range(k) for b in range(a + 1, k)]
        else:
            prs = set()
            while len(prs) < 3:
                a, b = rng.choice(k, 2, replace=False)
                prs.add((min(a, b), max(a, b)))
            prs = sorted(prs)
        for a, b in prs:
            if rng.random() < 0.5:      # which copy sits on "GPU A" is random
                a, b = b, a
            iA.append(s + a); iB.append(s + b)
    iA, iB = np.array(iA, np.int64), np.array(iB, np.int64)
    ns = len(iA)
    coin = rng.random(ns) < 0.5
    rows, S = [], {"n_samples": ns,
                   "n_target_occurrences_ge2": int((cnt >= 2).sum())}
    if ns == 0:
        pd.DataFrame(rows).to_csv(os.path.join(out, "kv_p2_routing.csv"), index=False)
        return S
    pl = P["plen"][iA].astype(float)
    pull_nvl = xfer_ms(pl, NVL_BW, NVL_LAT_MS)
    pull_host = xfer_ms(pl, HOST_BW, HOST_LAT_MS)
    sketch = xfer_ms(pl, NVL_BW, NVL_LAT_MS, SKETCH_BYTES_TOK)
    recentA = P["c_req"][iA] > P["c_req"][iB]
    jA, jB = P["jac"][iA], P["jac"][iB]
    meta_pick = np.where(jA != jB, jA > jB, recentA)
    hn = D.hist["n"]
    for l, lv in enumerate(D.pass_levels):
        nA, nB = P["npass"][iA, l], P["npass"][iB, l]
        best = np.maximum(nA, nB)
        diff = np.abs(nA - nB)
        hA, hB = D.hist[f"f{l}"][iA], D.hist[f"f{l}"][iB]
        known = (hn[iA] > 0) & (hn[iB] > 0)
        hist_pick = np.where(known & (hA != hB), np.nan_to_num(hA) > np.nan_to_num(hB), meta_pick)
        g = D.glob[f"f{l}"][iA]          # same target -> same global mean for A and B
        wA, wB = hn[iA] / (hn[iA] + SHRINK_K), hn[iB] / (hn[iB] + SHRINK_K)
        prA = wA * np.nan_to_num(hA) + (1 - wA) * g
        prB = wB * np.nan_to_num(hB) + (1 - wB) * g
        gm = np.nan_to_num(D.glob["mse"][iA], nan=0.0)
        mA = wA * np.nan_to_num(D.hist["mse"][iA]) + (1 - wA) * gm
        mB = wB * np.nan_to_num(D.hist["mse"][iB]) + (1 - wB) * gm
        hmm_pick = np.where(np.abs(prA - prB) > 1e-12, prA > prB,
                            np.where(mA != mB, mA < mB, meta_pick))
        picks = {"random": coin, "recent": recentA, "metadata": meta_pick, "history": hist_pick,
                 "history_margin_mse": hmm_pick, "probe": nA >= nB, "oracle": nA >= nB}
        res = {}
        for name, pa in picks.items():
            ch = np.where(pa, nA, nB)
            reg = best - ch
            res[name] = reg
            rows.append(dict(level_index=l, pass_level=lv, policy=name, n_samples=ns,
                             rows_regret=reg.mean(), ms_regret=reg.mean() * ROW_MS,
                             frac_optimal=(reg == 0).mean(),
                             frac_matters=(diff > 0.05 * pl).mean(),
                             mean_abs_diff_rows=diff.mean(), mean_abs_diff_ms=diff.mean() * ROW_MS,
                             pull_nvlink_ms=pull_nvl.mean(), pull_host_ms=pull_host.mean(),
                             probe_sketch_nvlink_ms=sketch.mean(), mean_plen=pl.mean()))
        assert res["oracle"].max() == 0 and (res["probe"] == res["oracle"]).all()
        # pull policies: route at random; if the local copy is worse and the gain exceeds
        # the pull cost, pull the better copy's KV (knowing which is better needs the probe)
        for name, pc in [("pull_nvlink", pull_nvl), ("pull_host", pull_host)]:
            ch = np.where(coin, nA, nB)
            lost_ms = (best - ch) * ROW_MS
            do = lost_ms > pc
            reg_rows = np.where(do, 0, best - ch)
            ms = np.where(do, pc, lost_ms)
            rows.append(dict(level_index=l, pass_level=lv, policy=name, n_samples=ns,
                             rows_regret=reg_rows.mean(), ms_regret=ms.mean(),
                             frac_optimal=(reg_rows == 0).mean(),
                             frac_matters=(diff > 0.05 * pl).mean(),
                             mean_abs_diff_rows=diff.mean(), mean_abs_diff_ms=diff.mean() * ROW_MS,
                             pull_nvlink_ms=pull_nvl.mean(), pull_host_ms=pull_host.mean(),
                             probe_sketch_nvlink_ms=sketch.mean(), mean_plen=pl.mean(),
                             frac_pulled=do.mean()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "kv_p2_routing.csv"), index=False)
    for l in range(4):
        d = df[df.level_index == l].set_index("policy")
        S[f"level{l}"] = {"ms_regret": d["ms_regret"].to_dict(), "rows_regret": d["rows_regret"].to_dict(),
                          "frac_matters": float(d["frac_matters"].iloc[0]),
                          "mean_abs_diff_ms": float(d["mean_abs_diff_ms"].iloc[0]),
                          "pull_nvlink_ms": float(d["pull_nvlink_ms"].iloc[0]),
                          "pull_host_ms": float(d["pull_host_ms"].iloc[0])}
    return S, df


# ---------------------------------------------------------------- C: cache simulator
class Lookup:
    """npass for (copy c_req, target occurrence index) via per-occurrence slices of the sorted table."""

    def __init__(self, D):
        P = D.P
        tkey = P["r_req"] * D.NP + P["passage"]
        okey = D.occ_r * D.NP + D.occ_p
        self.lo = np.searchsorted(tkey, okey, side="left")
        self.hi = np.searchsorted(tkey, okey, side="right")
        self.c = P["c_req"]
        self.npass = [P["npass"][:, l].copy() for l in range(4)]

    def get(self, occ, cs, lvl):
        """npass (0 if no pair row) and found mask for copies cs (array of c_req) at occurrence occ."""
        lo, hi = self.lo[occ], self.hi[occ]
        if hi == lo:
            z = np.zeros(len(cs), np.int64)
            return z, z.astype(bool)
        sl = self.c[lo:hi]
        pos = np.searchsorted(sl, cs)
        posc = np.minimum(pos, hi - lo - 1)
        found = sl[posc] == cs
        return np.where(found, self.npass[lvl][lo + posc], 0), found

    def one(self, occ, c, lvl):
        lo, hi = self.lo[occ], self.hi[occ]
        if hi == lo:
            return 0
        sl = self.c[lo:hi]
        k = int(np.searchsorted(sl, c))
        return int(self.npass[lvl][lo + k]) if k < hi - lo and sl[k] == c else 0


# copy record layout (python list for speed)
_P, _C, _SZ, _LAST, _CNT, _EW, _SEQ, _ALIVE, _GPU, _H = range(10)


def simulate(D, LK, order, C, policy, rho, lvl, gpu_of=None):
    """Run one cache over the occurrence indices `order` (arrival order).
    gpu_of: None (single cache) or array r -> gpu id; then the cache is pooled across
    GPUs and using a copy that lives on the other GPU costs an NVLink pull."""
    t0 = time.perf_counter()
    occ_p, occ_r, occ_len, occ_req = D.occ_p, D.occ_r, D.occ_len, D.occ_req
    res = defaultdict(dict)             # p -> {c_req: rec}
    heap, seq, total, nres = [], 0, 0, 0
    L = 0.0
    pass_sum, pass_cnt = defaultdict(float), defaultdict(int)
    g_sum, g_cnt, g_prior = 0.0, 0, D.pass_levels[lvl]
    saved_req = np.zeros(len(D.reqs), np.int64)
    rows_recomp = hits = hit_rows = saved_hit = admitted = evicted = 0
    xfer_total = 0.0
    n_pulls = 0
    use_oracle = policy == "oracle"
    caching = policy != "no_cache"
    INF = 1 << 60
    nxt_pos = None
    if use_oracle:                       # next occurrence of the same passage within `order`
        nxt_pos = [INF] * len(order)
        last = {}
        for k in range(len(order) - 1, -1, -1):
            p = int(occ_p[order[k]])
            nxt_pos[k] = last.get(p, INF)
            last[p] = k

    def prio(rec):
        if policy == "lru":
            return (rec[_LAST],)
        if policy == "lfu":
            return (rec[_CNT], rec[_LAST])
        if policy == "gdsf":            # cost = full passage = size -> cost/size = 1
            return (L + (rec[_CNT] + 1) * 1.0,)
        if policy in ("er", "er_noshare", "infinite"):
            return (L + (rec[_CNT] + 1) * rec[_EW] / rec[_SZ],)
        raise ValueError(policy)

    def push(rec, pr):
        nonlocal seq
        seq += 1
        rec[_SEQ] = seq
        rec[_H] = pr[0]
        heapq.heappush(heap, pr + (seq, rec))

    for k, occ in enumerate(order):
        p, r, pl = int(occ_p[occ]), int(occ_r[occ]), int(occ_len[occ])
        cands = res.get(p) if caching else None
        saved = 0
        if cands:
            recs = list(cands.values())[::-1]          # newest first -> ties go to the newest copy
            cs = np.fromiter((rc[_C] for rc in recs), np.int64, len(recs))
            npv, found = LK.get(occ, cs, lvl)
            if gpu_of is None:
                j = int(np.argmax(npv))
            else:
                g = gpu_of[r]
                pull = xfer_ms(pl)
                val = npv * ROW_MS - np.array([0.0 if rc[_GPU] == g else pull for rc in recs])
                j = int(np.argmax(val))
                if val[j] <= 0:
                    j = -1
                elif recs[j][_GPU] != g:
                    xfer_total += pull
                    n_pulls += 1
            saved = int(npv[j]) if j >= 0 else 0
            assert 0 <= saved <= pl
            hits += 1
            hit_rows += pl
            saved_hit += saved
            npl, fl = npv.tolist(), found.tolist()
            for rc, nv, fd in zip(recs, npl, fl):
                rc[_CNT] += 1
                if fd:
                    rc[_EW] = (1 - EWMA_ALPHA) * rc[_EW] + EWMA_ALPHA * nv
                    pass_sum[p] += nv
                    pass_cnt[p] += 1
                    g_sum += nv / pl
                    g_cnt += 1
            if j >= 0:
                recs[j][_LAST] = k
            if not use_oracle and policy != "infinite":
                for rc in recs:
                    push(rc, prio(rc))
        rows_recomp += pl - saved
        saved_req[occ_req[occ]] += saved
        if not caching:
            continue
        # admission of the target's own full copy
        if (not cands or saved < rho * pl) and pl <= C and r not in res.get(p, ()):
            gm = g_sum / g_cnt if g_cnt else g_prior
            if policy == "er" and pass_cnt[p] > 0:
                ew = pass_sum[p] / pass_cnt[p]
            else:
                ew = gm * pl
            rec = [p, r, pl, k, 0, ew, 0, True, None if gpu_of is None else gpu_of[r], 0.0]
            res[p][r] = rec
            total += pl
            nres += 1
            admitted += 1
            if not use_oracle and policy != "infinite":
                push(rec, prio(rec))
        if use_oracle and p in res:      # all copies of p share the next use; tie -> lower npass there
            nk = nxt_pos[k]
            nocc = order[nk] if nk < INF else None
            for rc in res[p].values():
                v = LK.one(nocc, rc[_C], lvl) if nocc is not None else 0
                push(rc, (-nk, v))
        while total > C:
            item = heapq.heappop(heap)
            rec = item[-1]
            if not rec[_ALIVE] or rec[_SEQ] != item[-2]:
                continue
            rec[_ALIVE] = False
            del res[rec[_P]][rec[_C]]
            if not res[rec[_P]]:
                del res[rec[_P]]
            total -= rec[_SZ]
            nres -= 1
            evicted += 1
            if policy in ("gdsf", "er", "er_noshare"):
                L = rec[_H]
        if len(heap) > 8 * (nres + 64):   # compact stale entries
            heap = [it for it in heap if it[-1][_ALIVE] and it[-1][_SEQ] == it[-2]]
            heapq.heapify(heap)
    reqs_in = np.unique(occ_req[np.asarray(order)])
    N = D.req_N[reqs_in].astype(float)
    A = N - saved_req[reqs_in]
    occ_rows = int(occ_len[np.asarray(order)].sum())
    return dict(rows_recomputed=rows_recomp, rows_saved=occ_rows - rows_recomp, n_occ=len(order),
                n_req=len(reqs_in), rows_recomputed_per_req=rows_recomp / len(reqs_in),
                ttft_ms_per_req=float(prefill_ms(N, A).mean()),
                dense_ttft_ms_per_req=float(prefill_ms(N, N).mean()),
                text_hit_ratio=hits / len(order), useful_hit_ratio=saved_hit / hit_rows if hit_rows else 0.0,
                admitted=admitted, evicted=evicted, transfer_ms=xfer_total, n_pulls=n_pulls,
                runtime_s=time.perf_counter() - t0)


def part_c(D, out):
    LK = Lookup(D)
    cnt = pd.Series(D.occ_p).value_counts()
    rep = cnt[cnt >= 2].index.to_numpy()
    W = int(D.plen[rep].sum())
    order = list(range(len(D.occ_p)))
    rows = []
    t0 = time.perf_counter()
    for lvl in SIM_LEVELS:
        lv = D.pass_levels[lvl]
        base = simulate(D, LK, order, 0, "no_cache", 1.0, lvl)
        for rho in RHOS:
            rows.append(dict(level_index=lvl, pass_level=lv, policy="no_cache", C_frac=0.0, C_tokens=0,
                             rho=rho, W_tokens=W, **base))
            inf = simulate(D, LK, order, math.inf, "infinite", rho, lvl)
            rows.append(dict(level_index=lvl, pass_level=lv, policy="infinite", C_frac=math.inf,
                             C_tokens=math.inf, rho=rho, W_tokens=W, **inf))
            for cf in C_FRACS:
                C = cf * W
                for pol in POLICIES:
                    r_ = simulate(D, LK, order, C, pol, rho, lvl)
                    assert r_["rows_recomputed"] <= base["rows_recomputed"]
                    rows.append(dict(level_index=lvl, pass_level=lv, policy=pol, C_frac=cf, C_tokens=C,
                                     rho=rho, W_tokens=W, **r_))
        log(f"  sim level {lvl} done ({time.perf_counter() - t0:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "kv_p3_sim.csv"), index=False)

    # two GPUs: two private caches of C/2 vs one pooled cache of C (remote use = NVLink pull)
    trows = []
    gpu_of = {int(r): int(r) % 2 for r in D.req_r}
    rho, lvl = 0.5, 1
    for cf in C_FRACS:
        C = cf * W
        for pol in ["er", "lru"]:
            parts = [simulate(D, LK, [o for o in order if D.occ_r[o] % 2 == g], C / 2, pol, rho, lvl)
                     for g in (0, 1)]
            split = {k: sum(p_[k] for p_ in parts) for k in ["rows_recomputed", "transfer_ms", "n_pulls",
                                                              "admitted", "evicted"]}
            pooled = simulate(D, LK, order, C, pol, rho, lvl, gpu_of=gpu_of)
            for mode, m in [("split", split), ("pooled", pooled)]:
                trows.append(dict(level_index=lvl, pass_level=D.pass_levels[lvl], policy=pol, mode=mode,
                                  C_frac=cf, C_tokens=C, rho=rho,
                                  rows_recomputed=m["rows_recomputed"], transfer_ms=m["transfer_ms"],
                                  n_pulls=m["n_pulls"], recompute_ms=m["rows_recomputed"] * ROW_MS,
                                  total_ms=m["rows_recomputed"] * ROW_MS + m["transfer_ms"],
                                  total_ms_per_req=(m["rows_recomputed"] * ROW_MS + m["transfer_ms"])
                                  / len(D.reqs),
                                  admitted=m["admitted"], evicted=m["evicted"]))
    tdf = pd.DataFrame(trows)
    tdf.to_csv(os.path.join(out, "kv_p3_twogpu.csv"), index=False)

    S = {"W_tokens": W, "n_repeated_passages": int(len(rep)),
         "oracle_note": "oracle = Belady on copies (evict the copy whose passage recurs farthest in "
                        "the future; ties -> lowest npass at that recurrence). Heuristic upper "
                        "reference only, not a provable optimum with variable sizes/values."}
    for lvl in SIM_LEVELS:
        d = df[(df.level_index == lvl) & (df.rho == 0.5)]
        piv = d[d.policy.isin(POLICIES)].pivot(index="C_frac", columns="policy", values="rows_recomputed")
        S[f"level{lvl}_rho0.5_rows_recomputed"] = {str(c): piv.loc[c].to_dict() for c in piv.index}
        S[f"level{lvl}_rho0.5_no_cache_rows"] = int(d[d.policy == "no_cache"]["rows_recomputed"].iloc[0])
        S[f"level{lvl}_rho0.5_infinite_rows"] = int(d[d.policy == "infinite"]["rows_recomputed"].iloc[0])
        S[f"level{lvl}_rho0.5_er_vs_lru_rows_reduction_pct"] = {
            str(c): 100 * (1 - piv.loc[c, "er"] / piv.loc[c, "lru"]) if piv.loc[c, "lru"] > 0 else None
            for c in piv.index}
        S[f"level{lvl}_rho0.5_er_vs_gdsf_rows_reduction_pct"] = {
            str(c): 100 * (1 - piv.loc[c, "er"] / piv.loc[c, "gdsf"]) if piv.loc[c, "gdsf"] > 0 else None
            for c in piv.index}
    S["twogpu"] = {f"{r_.policy}_{r_.mode}_C{r_.C_frac}": dict(rows=r_.rows_recomputed,
                                                              transfer_ms=r_.transfer_ms,
                                                              total_ms=r_.total_ms)
                   for r_ in tdf.itertuples()}
    S["sim_runtime_s"] = time.perf_counter() - t0
    return S, df, tdf


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default=os.path.join(ROOT, "data_ext", "kvtrace_hotpot_2000.json"))
    ap.add_argument("--pairs", default=os.path.join(ROOT, "results", "raw", "kvprobe_h100_qwen3-8b.npz"))
    ap.add_argument("--pairs-meta", default=None, help="probe JSON (default: --pairs with .json)")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "analysis", "kvreuse"))
    ap.add_argument("--max-req", type=int, default=None)
    ap.add_argument("--level-index", type=int, default=1, help="threshold level for the headline numbers")
    a = ap.parse_args()
    if a.pairs_meta is None:
        a.pairs_meta = os.path.splitext(a.pairs)[0] + ".json"
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.perf_counter()
    D = load(a)
    pair_features(D)
    log(f"features done ({time.perf_counter() - t0:.1f}s)")
    SA = part_a(D, a.outdir)
    log(f"A done ({time.perf_counter() - t0:.1f}s)")
    SB, p2 = part_b(D, a.outdir)
    log(f"B done ({time.perf_counter() - t0:.1f}s)")
    SC, p3, p3t = part_c(D, a.outdir)
    log(f"C done ({time.perf_counter() - t0:.1f}s)")

    L = a.level_index
    summary = dict(
        inputs=dict(trace=a.trace, pairs=a.pairs, pairs_meta=a.pairs_meta, max_req=a.max_req,
                    n_req=len(D.reqs), n_occ=len(D.occ_p), n_pairs=D.n, pass_levels=D.pass_levels,
                    headline_level_index=L),
        cost_model=dict(prefill_ms="8.8 + 0.0229*(N*5/36 + A*31/36)", row_ms=ROW_MS,
                        nvlink=dict(bytes_per_token=KV_BYTES_TOK, GBps=NVL_BW / 1e9, lat_ms=NVL_LAT_MS),
                        host=dict(GBps=HOST_BW / 1e9, lat_ms=HOST_LAT_MS), sketch_bytes_per_token=SKETCH_BYTES_TOK),
        h1=SA["h1"], h2=SA["h2"], meta_corr=SA["meta_corr"], p2_routing=SB, p3_cache=SC,
        method_notes=[
            "Trace plen (segment lengths) is authoritative; pair rows whose request is outside the trace "
            "(or --max-req / probe coverage) are dropped.",
            "H2 halves: a copy's donor uses sorted by r_req, first floor(n/2) vs the rest; "
            "'within_passage' correlations subtract the passage's mean pass fraction (all pairs).",
            "P2: per target occurrence with k>=2 copies, all pairs if k(k-1)/2<=3 else 3 distinct "
            "random pairs; GPU assignment of the two copies randomised; seed 0.",
            "P2 history: copy's mean pass fraction over its pair rows with earlier r_req; if either copy "
            "has no history -> metadata (preceding-passage-set Jaccard, ties -> newer copy).",
            f"P2 history_margin_mse: pred = n/(n+{SHRINK_K:g})*hist_mean + {SHRINK_K:g}/(n+{SHRINK_K:g})"
            "*global_running_mean (global mean over all pairs with earlier r_req, prior = nominal pass "
            "level); tie -> lower shrunk past mean_mse; tie -> metadata. mean_logm is not used by any "
            "policy (only reported in kv_meta_corr.csv).",
            "P2 pull_*: route at random; if the local copy is worse and the lost recompute time exceeds "
            "the KV pull time, pull the better copy (ms_regret = pull time) else keep (ms_regret = lost rows).",
            "P3: choice = argmax true npass among resident copies (probe), ties -> newest; resident copies "
            "with no pair row (probe window) count npass=0 and do not update history. Every candidate's "
            "hit count / EWMA is updated (probe sees all). LRU recency is updated only for the chosen copy "
            "and at admission. Admission if miss or saved < rho*plen (rho=1 -> unless saved==plen).",
            "P3 er: GDSF priority L + (hits+1)*EWMA_npass/plen, EWMA alpha 0.3; new copy starts at the "
            "running mean npass observed for other copies of the same passage, else running global mean "
            "pass fraction * plen (prior before any observation = nominal pass level). er_noshare: global only.",
            "P3 two-GPU: split = two independent caches of C/2 (requests r%2); pooled = one cache of C, "
            "copy lives on the GPU of the request that created it; a remote copy is used if "
            "npass*row_ms - pull_ms is the best net value (local copies pay no pull).",
            SC["oracle_note"],
        ],
        runtime_s=time.perf_counter() - t0)
    with open(os.path.join(a.outdir, "kv_summary.json"), "w") as f:
        json.dump(jclean(summary), f, indent=2)

    # ---------------------------------------------------------- stdout summary
    pd.set_option("display.width", 160)
    h = SA["h1"][f"level{L}"]
    log(f"\n=== level {L} (nominal pass {D.pass_levels[L]}) ===")
    log(f"H1 pass frac mean {h['mean']:.3f} p10/50/90 {h['p10']:.2f}/{h['p50']:.2f}/{h['p90']:.2f} "
        f"cv {h['cv']:.2f} | var share between-passage {h['var_share_between_passage']:.2f} "
        f"| std across copies (fixed target) {h['between_copy_std_fixed_target_mean']:.3f}")
    h2 = SA["h2"][f"level{L}"]
    if h2.get("n_copies"):
        log(f"H2 persistence: {h2['n_copies']} copies, pearson {h2['pearson']:.2f} spearman "
            f"{h2['spearman']:.2f} (within-passage {h2['pearson_within_passage']:.2f})")
    else:
        log("H2 persistence: no copy with >= 4 donor uses")
    mc = SA["meta_corr"][f"level{L}"]
    log("meta corr (spearman): " + ", ".join(f"{k} {v['spearman']:.2f}" for k, v in mc.items()))
    if len(p2):
        t = p2[p2.level_index == L][["policy", "rows_regret", "ms_regret", "frac_optimal"]]
        r0 = p2[p2.level_index == L].iloc[0]
        log(f"\nP2 routing ({int(r0.n_samples)} samples; choice matters in {r0.frac_matters:.1%}, "
            f"mean |diff| {r0.mean_abs_diff_rows:.1f} rows = {r0.mean_abs_diff_ms:.3f} ms; "
            f"pull nvlink {r0.pull_nvlink_ms:.3f} ms, host {r0.pull_host_ms:.3f} ms)")
        log(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    d = p3[(p3.level_index == L) & (p3.rho == 0.5)]
    piv = d[d.policy.isin(POLICIES)].pivot(index="C_frac", columns="policy",
                                           values="rows_recomputed_per_req")[POLICIES]
    log(f"\nP3 rows recomputed / request (rho 0.5, W = {SC['W_tokens']} tokens); "
        f"no_cache {d[d.policy == 'no_cache'].rows_recomputed_per_req.iloc[0]:.1f}, "
        f"infinite {d[d.policy == 'infinite'].rows_recomputed_per_req.iloc[0]:.1f}")
    log(piv.to_string(float_format=lambda v: f"{v:.1f}"))
    tp = p3t.pivot_table(index="C_frac", columns=["policy", "mode"], values="total_ms_per_req")
    log("\nP3 two-GPU total ms/request (recompute + pulls), rho 0.5, level 1")
    log(tp.to_string(float_format=lambda v: f"{v:.3f}"))
    log(f"\nwrote {a.outdir}/kv_*.csv, kv_summary.json  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
