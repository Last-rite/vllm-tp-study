#!/usr/bin/env python3
"""How good is a cache-copy router on N GPUs? Offline simulation on measured layer-5 gate outcomes.

Data: the H100 probe pair tables (harness/kvreuse_probe.py probe; steps N27/N37). For every later
occurrence r of a passage p they hold the exact number of rows that pass the gate when the KV copy
created by an earlier request c is reused (up to 256 copies per target). A system with N GPUs that
each hold one copy of p is simulated by sampling N of these copies; the router must pick one.

Routers (all use only information available before dispatch):
  random, newest                              fixed rules
  similar-context                             most identical passages directly before p, then set overlap
  history                                     copy's mean pass fraction over its earlier verifications
  learned metadata                            ridge regression on context features (no history)
  learned metadata+history                    same features plus the copy's verification history
  probe-first (exact)                         one shared 5-layer pass scores every copy -> best copy
Models are fitted on targets from the first half of the trace and evaluated on the second half.

Metrics per N: rows lost against the best copy (regret), rows gained over a random choice, share of
the best-of-N gain captured, and time at the measured H100 prefill cost (22.9 us x 31/36 per row).
Writes results/analysis/kv_ngpu/ngpu_router.csv and prints a table.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

US_PER_ROW = 22.9 * 31 / 36
PULL_US_PER_TOKEN, PULL_FIXED_US = 147456 / 396e9 * 1e6, 36.0   # measured NVLink packed transfer


def features(trace_path, pairs_path, level):
    tr = json.load(open(trace_path))
    reqs = tr["reqs"]
    plen = np.array(tr["plen"])
    prec = {}                                   # (req, passage) -> list of passages before it
    for x in reqs:
        seq = [p for p, _, _ in x["segs"]]
        for i, p in enumerate(seq):
            prec[(x["r"], p)] = seq[:i]
    z = dict(np.load(pairs_path))           # load every array once (NpzFile re-reads on each access)
    c, r, p = z["c_req"].astype(int), z["r_req"].astype(int), z["passage"].astype(int)
    mse_all = z["mean_mse"].astype(float)
    L = plen[p]
    y = z["npass"][:, level] / L
    n = len(c)
    jac, run, shift = np.zeros(n), np.zeros(n), np.abs(z["r_pos"] - z["c_pos"]) / 1000.0
    for i in range(n):
        a, b = prec[(c[i], p[i])], prec[(r[i], p[i])]
        sa, sb = set(a), set(b)
        jac[i] = len(sa & sb) / len(sa | sb) if (sa or sb) else 1.0
        k = 0
        while k < min(len(a), len(b)) and a[-1 - k] == b[-1 - k]:
            k += 1
        run[i] = k + (1 if len(a) == len(b) == k else 0)     # identical whole prefix counts extra
    age = (r - c) / 1000.0
    # copy history: verifications of the same copy (p, c) by strictly earlier targets
    order = np.lexsort((c, p, r))
    hsum, hcnt, hmse = np.zeros(n), np.zeros(n), np.zeros(n)
    acc = defaultdict(lambda: [0.0, 0, 0.0])
    i = 0
    while i < n:                                 # process one target request at a time
        j = i
        while j < n and r[order[j]] == r[order[i]]:
            j += 1
        for k in order[i:j]:
            s, cnt, m = acc[(p[k], c[k])]
            hsum[k], hcnt[k], hmse[k] = s, cnt, m
        for k in order[i:j]:
            a = acc[(p[k], c[k])]
            a[0] += y[k]
            a[1] += 1
            a[2] += mse_all[k]
        i = j
    gmean = float(y.mean())
    hmean = (hsum + 2 * gmean) / (hcnt + 2)
    hm = np.where(hcnt > 0, hmse / np.maximum(hcnt, 1), np.nan)
    hm = np.where(np.isnan(hm), np.nanmedian(hm), hm)
    meta = np.column_stack([jac, run, shift, age, np.log(L)])
    hist = np.column_stack([hmean, np.log1p(hcnt), np.log(hm + 1e-12)])
    return dict(c=c, r=r, p=p, L=L, y=y, jac=jac, run=run, age=age, hmean=hmean, hcnt=hcnt,
                meta=meta, hist=hist, n_req=len(reqs))


def ridge(X, y, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ y)
    return lambda Z: np.column_stack([np.ones(len(Z)), (Z - mu) / sd]) @ w


def simulate(d, Ns, reps, seed):
    split = d["n_req"] // 2
    tr = d["r"] < split
    m_meta = ridge(d["meta"][tr], d["y"][tr])
    m_both = ridge(np.column_stack([d["meta"], d["hist"]])[tr], d["y"][tr])
    score = {
        "newest": -d["age"],
        "similar-context": d["run"] * 10 + d["jac"],
        "history": d["hmean"] + 1e-6 * (-d["age"]),
        "learned metadata": m_meta(d["meta"]),
        "learned metadata+history": m_both(np.column_stack([d["meta"], d["hist"]])),
    }
    groups = defaultdict(list)
    for i in np.flatnonzero(~tr):
        groups[(d["r"][i], d["p"][i])].append(i)
    rng = np.random.default_rng(seed)
    rows = []
    for N in Ns:
        acc = defaultdict(list)
        nt = 0
        for idx in groups.values():
            if len(idx) < N:
                continue
            nt += 1
            idx = np.array(idx)
            for _ in range(reps if len(idx) > N else 1):
                sel = rng.choice(idx, N, replace=False)
                L = d["L"][sel[0]]
                yv = d["y"][sel] * L
                best, mean = yv.max(), yv.mean()
                acc["random"].append((best - mean, 0.0, 1.0 / N, best - mean))
                for name, sc in score.items():
                    ch = yv[np.argmax(sc[sel])]
                    acc[name].append((best - ch, ch - mean, float(ch == best), best - mean))
                acc["probe-first (exact)"].append((0.0, best - mean, 1.0, best - mean))
                pull = PULL_FIXED_US + PULL_US_PER_TOKEN * L
                acc["_pull_us"].append((pull, 0, 0, 0))
        for name, v in acc.items():
            if name.startswith("_"):
                continue
            a = np.array(v)
            regret, gain, hit, opp = a.mean(0)
            rows.append(dict(N=N, targets=nt, router=name, regret_rows=regret, gain_rows=gain,
                             gain_us=gain * US_PER_ROW, regret_us=regret * US_PER_ROW, picks_best=hit,
                             captured=gain / opp if opp > 0 else float("nan"), best_of_n_rows=opp,
                             pull_us=float(np.mean([x[0] for x in acc["_pull_us"]]))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/analysis/kv_ngpu")
    ap.add_argument("--Ns", default="2,4,8,16")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    work = [("A", "data_ext/kvtrace_hotpot_2000.json", "results/raw/kvprobe_h100_qwen3-8b.npz"),
            ("B", "data_ext/kvtrace_hotpot_2000_b.json", "results/raw/kvprobe_h100_qwen3-8b_b.npz")]
    allrows = []
    for wl, trace, pairs in work:
        for level, gate in ((1, "85%"), (2, "70%")):
            d = features(trace, pairs, level)
            for row in simulate(d, [int(x) for x in a.Ns.split(",")], a.reps, seed=0):
                row.update(workload=wl, gate=gate)
                allrows.append(row)
    keys = ["workload", "gate", "N", "targets", "router", "regret_rows", "gain_rows", "gain_us", "regret_us",
            "picks_best", "captured", "best_of_n_rows", "pull_us"]
    with open(os.path.join(a.out, "ngpu_router.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in allrows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in allrows:
        if r["gate"] == "85%":
            print(f"{r['workload']} N={r['N']:2d} {r['router']:26s} regret {r['regret_rows']:5.2f} rows "
                  f"gain {r['gain_us']:6.1f} us  best {r['picks_best']:.2f}  captured {r['captured']:.2f}")


if __name__ == "__main__":
    main()
