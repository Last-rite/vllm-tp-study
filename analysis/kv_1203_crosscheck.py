#!/usr/bin/env python3
"""Cross-checks of the 12/02-12/03 pushes (Ian: kv/ian-fresh-time-routing 10ab237; Last-rite: kv/executor b520286).

Reads every input with `git show <commit>:<path>`, so no checkout of the teammates' branches is needed.
  1. headline reproduction: fresh SWE cohort policy means, paired SQuAD history saving
  2. Last-rite's executor: hoisted assembly (job 513554) vs in-path verifier (job 513672); where the in-path
     time goes (assembly cost per matched row = a host sync per row)
  3. the same 24 SQuAD test requests on both executors (Ian job 513062 vs Last-rite 513554/513672):
     absolute time, A-B gap agreement, value of Ian's two history overrides on each executor
  4. Ian's dense service grid (job 513420): where the cliffs are (row count mod 32/64) and what padding the
     active set up to a faster shape (recompute a few extra rows fresh) would save; fresh-cohort reuse share
Writes results/analysis/kv_1203/summary.json and figures/kv_1203_shapes.pdf.
"""
import argparse
import csv
import io
import json
import os
import subprocess

import numpy as np
import pandas as pd

IAN, EXE = "10ab237", "b520286"


def show(commit, path):
    return subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True, check=True).stdout


def jshow(commit, path):
    return json.loads(show(commit, path))


def e3(path):
    return pd.read_csv(io.StringIO(show(EXE, path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/analysis/kv_1203")
    ap.add_argument("--fig", default="figures/kv_1203_shapes.pdf")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = {"inputs": {"ian": IAN, "executor": EXE}}

    # 1 headline reproduction ---------------------------------------------------------------------------
    fr = jshow(IAN, "results/kv/fresh_time_routing/summary.json")
    pol = {k: round(v["ms"], 4) for k, v in fr["policies"].items()}
    S["fresh_swe"] = {"policy_mean_ms": pol, "metadata_minus_carry_ms": round(pol["metadata"] - pol["carry"], 4),
                      "split_oracle_ms": fr["split_oracle_ms"]["mean"], "tasks": len(fr["tasks"])}
    pt = jshow(IAN, "results/kv/paired_executor/test-articles/summary.json")
    rows = [r for r in pt["rows"] if r["group"] == "test_articles"]
    S["paired_squad_ian"] = {"requests": len(rows), "tau": pt["job"]["tau"],
                             "history_saved_ms": round(np.mean([r["timing"]["history_saved_ms"] for r in rows]), 4),
                             "changed": sum(r["history"] != r["metadata"] for r in rows)}

    # 2 Last-rite executor: no-gate vs in-path gate ------------------------------------------------------
    d0 = e3("results/kv/executor/runs_e3-test-o0_20261202-235342_513554.csv")
    d1 = e3("results/kv/executor/runs_e3-test-o0_20261203-012909_513672.csv")
    comp = {}
    for tag, d in (("513554_mask_precomputed", d0), ("513672_inpath_gate", d1)):
        cols = [c for c in ("probe_ms", "gate_ms", "feedback_ms", "assembly_ms", "upper_ms", "head_ms", "sparse_ms")
                if c in d]
        med = d.groupby("worker")[cols].median()
        p = d.pivot_table(index="request", columns="worker", values="sparse_ms", aggfunc="median")
        sav = pd.concat([p["dense_packed"] - p["A"], p["dense_packed"] - p["B"]])
        comp[tag] = {"median_ms": {w: {c: round(float(med.loc[w, c]), 3) for c in cols} for w in ("dense_packed", "A", "B")},
                     "median_saving_vs_dense_ms": round(float(sav.median()), 3),
                     "share_donor_runs_faster_than_dense": round(float((sav > 0).mean()), 3)}
    m = d1[d1.worker.isin(["A", "B"])]
    slope, icpt = np.polyfit(m["matched"], m["assembly_ms"], 1)
    r = float(np.corrcoef(m["matched"], m["assembly_ms"])[0, 1])
    base_asm = float(d0[d0.worker.isin(["A", "B"])]["assembly_ms"].median())
    extra = float(m["assembly_ms"].median()) - base_asm
    proj = float(d1[d1.worker.isin(["A", "B"])]["sparse_ms"].median()) - extra
    comp["inpath_assembly"] = {"us_per_matched_row": round(slope * 1e3, 2), "intercept_ms": round(icpt, 3), "r": round(r, 4),
                               "extra_vs_precomputed_mask_ms": round(extra, 3),
                               "projected_inpath_sparse_ms_without_per_row_sync": round(proj, 3),
                               "dense_ms": round(float(d1[d1.worker == "dense_packed"]["sparse_ms"].median()), 3),
                               "cause": "swap = [t for t in matched if not bool(keep[t])]: one GPU->host sync per matched row"}
    S["lastrite_e3"] = comp

    # 3 same requests, two executors ---------------------------------------------------------------------
    I = pd.DataFrame([dict(request=r["request"], ianA=r["timing"]["service_A_ms"], ianB=r["timing"]["service_B_ms"],
                           ian_rowsA=r["A"]["active"], ian_rowsB=r["B"]["active"],
                           meta=r["metadata"], hist=r["history"]) for r in rows])
    for tag, d in (("lr", d0), ("lrg", d1)):
        p = d.pivot_table(index="request", columns="worker", values="sparse_ms", aggfunc="median")
        I = I.merge(p[["A", "B", "dense_packed"]].add_prefix(tag + "_"), left_on="request", right_index=True)
    rr = d0.pivot_table(index="request", columns="worker", values="active_rows", aggfunc="first")
    I = I.merge(rr[["A", "B"]].add_prefix("lr_rows"), left_on="request", right_index=True)
    gi, gl = I.ianA - I.ianB, I.lr_A - I.lr_B
    x = {"requests": len(I), "ian_mean_ms": round(float((I.ianA + I.ianB).mean() / 2), 2),
         "lastrite_mean_ms_precomputed_mask": round(float((I.lr_A + I.lr_B).mean() / 2), 2),
         "lastrite_dense_ms": round(float(I.lr_dense_packed.mean()), 2),
         "corr_AminusB_ian_vs_lastrite": round(float(np.corrcoef(gi, gl)[0, 1]), 3),
         "same_faster_donor": int((np.sign(gi) == np.sign(gl)).sum()),
         "mean_abs_gap_ms": {"ian": round(float(gi.abs().mean()), 3), "lastrite": round(float(gl.abs().mean()), 3)},
         "note": "Ian's run used tau 5.35e-4 and eager attention; Last-rite's used tau 1.09e-3 and SDPA"}
    for tag, A, B in (("ian", I.ianA, I.ianB), ("lastrite_precomputed", I.lr_A, I.lr_B), ("lastrite_inpath", I.lrg_A, I.lrg_B)):
        tm = np.where(I["meta"] == 0, A, B)
        th = np.where(I["hist"] == 0, A, B)
        ch = (I["meta"] != I["hist"]).to_numpy()
        x[f"history_saving_ms_{tag}"] = {"mean": round(float((tm - th).mean()), 4),
                                         "changed_requests": [round(float(v), 3) for v in (tm - th)[ch]],
                                         "best_of_two_over_metadata": round(float((tm - np.minimum(A, B)).mean()), 3)}
    S["same_requests_two_executors"] = x
    I.to_csv(os.path.join(a.out, "squad24_two_executors.csv"), index=False)

    # 4 service grid: cliffs and padding ----------------------------------------------------------------
    g = jshow(IAN, "results/kv/fresh_time_routing/grid-samples.json")
    grids = {}
    for grp in g["groups"]:
        t = pd.DataFrame(grp["samples"], columns=["rep", "n", "ms"]).groupby("n")["ms"].median()
        grids[grp["split"]] = t
    t = grids["development"]
    b, a0 = np.polyfit(t.index, t.values, 1)
    res = t - (a0 + b * t.index)
    env = {k: pd.Series([t.loc[n:n + k].min() for n in t.index], index=t.index) for k in (8, 32)}
    S["service_grid"] = {
        "range": [int(t.index.min()), int(t.index.max())], "us_per_row": round(b * 1e3, 2),
        "residual_sd_ms": round(float(res.std()), 3),
        "largest_residuals_ms": {int(k): round(float(val), 2) for k, val in res.sort_values(ascending=False).head(8).items()},
        "mean_residual_by_mod": {"n%64==0": round(float(res[t.index % 64 == 0].mean()), 2),
                                 "n%32==0, not %64": round(float(res[(t.index % 32 == 0) & (t.index % 64 != 0)].mean()), 2),
                                 "other": round(float(res[(t.index % 16) != 0].mean()), 2)},
        "pad_gain_ms": {f"pad<={k}": {"mean": round(float((t - e).mean()), 3), "max": round(float((t - e).max()), 3),
                                       "share_counts_gain_gt_0.1ms": round(float(((t - e) > 0.1).mean()), 3)}
                        for k, e in env.items()}}
    L = jshow(IAN, "results/kv/fresh_time_routing/lock.json")
    elig = {r["task"]: r["eligible"] for r in L["roster"]}
    T = pd.DataFrame([dict(task=x_["task"], A=x_["active"][0], B=x_["active"][1], meta=x_["choices"]["metadata"],
                           eligible=elig[x_["task"]]) for x_ in fr["tasks"]])
    sel = np.where(T.meta == 0, T.A, T.B)
    pad = {k: float(np.mean([t[n] - e[n] for n in sel])) for k, e in env.items()}
    S["fresh_swe_workload"] = {"eligible_rows_median": float(T.eligible.median()),
                               "reused_rows_selected_median": float(np.median(1024 - sel)),
                               "reused_share_of_prompt_median": round(float(np.median((1024 - sel) / 1024)), 4),
                               "tasks_reusing_zero_rows_on_selected_donor": int((sel == 1024).sum()),
                               "tasks_with_256plus_eligible": int((T.eligible >= 256).sum()),
                               "metadata_time_plus_padding_gain_ms_estimated": {f"pad<={k}": round(v_, 3) for k, v_ in pad.items()},
                               "note": "padding estimate looks up Ian's development grid (another 1,024-token prompt); "
                                       "Ian validated that grid transfers with 0.041 ms MAE on adjacent differences"}
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(S, indent=1))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42,
                             "savefig.bbox": "tight", "lines.linewidth": 1.0})
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.33 * 2, 2.2), gridspec_kw={"width_ratios": [1.4, 1]})
        a1.plot(t.index, t.values, color="#1f77b4", label="measured (median of repeats)")
        a1.plot(env[8].index, env[8].values, color="#2ca02c", lw=0.8, label="pad up to 8 rows")
        for n in (704, 832, 896):
            a1.annotate(str(n), (n, t[n]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6)
        a1.set_xlabel("active rows in the upper 31 blocks (1,024-token prompt)")
        a1.set_ylabel("prefill service (ms)")
        a1.set_title("Ian's executor, job 513420", fontsize=8)
        a1.legend(fontsize=6.5)
        lab = ["dense", "reuse\n(mask\ngiven)", "reuse +\nverifier", "verifier,\nsync fixed\n(projected)"]
        c0, c1 = comp["513554_mask_precomputed"]["median_ms"], comp["513672_inpath_gate"]["median_ms"]
        vals = [c1["dense_packed"]["sparse_ms"], (c0["A"]["sparse_ms"] + c0["B"]["sparse_ms"]) / 2,
                (c1["A"]["sparse_ms"] + c1["B"]["sparse_ms"]) / 2, proj]
        a2.bar(range(4), vals, color=["#7f7f7f", "#2ca02c", "#d62728", "#98df8a"])
        a2.axhline(vals[0], color="k", lw=0.6, ls="--")
        for i, v_ in enumerate(vals):
            a2.text(i, v_ + 0.1, f"{v_:.1f}", ha="center", fontsize=6.5)
        a2.set_xticks(range(4))
        a2.set_xticklabels(lab, fontsize=6)
        a2.set_ylim(20, 30)
        a2.set_ylabel("median ms (N42 test, ~640 tokens)")
        a2.set_title("Last-rite's executor, jobs 513554/513672", fontsize=8)
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.fig), exist_ok=True)
        fig.savefig(a.fig)
        print("wrote", a.fig)
    except ImportError:
        print("matplotlib not available; no figure")


if __name__ == "__main__":
    main()
