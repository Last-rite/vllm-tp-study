#!/usr/bin/env python3
"""Analysis of step N49 (harness/kv_tp2.py): selective KV reuse on TP=2 vs TP=1, same executor, same episodes.

Per passage length: median over episodes of the per-episode median time (3 timed repeats after a warm-up) for
dense / reuse_all / reuse_half / gate_n42, on TP=2 and TP=1; time saved vs dense on the same TP; TP=2 speedup
per config; component split (probe = blocks 0-4, gate, assembly, upper = blocks 5-35, head). Correctness:
TP=1 vs TP=2 logits, same argmax, both ranks choosing identical rows, first token vs HF dense.
Writes results/analysis/kv_tp2/{summary.json,by_length.csv} and figures/kv_tp2.pdf.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

COMP = ["probe_ms", "gate_ms", "assembly_ms", "upper_ms", "head_ms", "sparse_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="results/raw/kvtp2_h100_qwen3-8b")
    ap.add_argument("--out", default="results/analysis/kv_tp2")
    ap.add_argument("--fig", default="figures/kv_tp2.pdf")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = pd.read_csv(a.prefix + ".csv")
    meta = json.load(open(a.prefix + ".json"))
    E = R.groupby(["request", "passage_len", "n_tokens", "tp", "config"])[COMP + ["active_rows"]].median().reset_index()
    rows = []
    for (L, tp, c), g in E.groupby(["passage_len", "tp", "config"]):
        d = E[(E.passage_len == L) & (E.tp == tp) & (E.config == "dense")].set_index("request").sparse_ms
        sv = 100 * (d.loc[g.request].to_numpy() - g.sparse_ms.to_numpy()) / d.loc[g.request].to_numpy()
        rows.append(dict(passage_len=int(L), tp=int(tp), config=c, episodes=len(g), n_tokens=float(g.n_tokens.median()),
                         active_rows=float(g.active_rows.median()), saving_pct=float(np.median(sv)),
                         **{k: float(g[k].median()) for k in COMP}))
    B = pd.DataFrame(rows)
    sp = []
    for (L, c), g in B.groupby(["passage_len", "config"]):
        t1 = g[g.tp == 1].sparse_ms.iloc[0]
        t2 = g[g.tp == 2].sparse_ms.iloc[0]
        sp.append(dict(passage_len=int(L), config=c, tp1_ms=t1, tp2_ms=t2, tp2_speedup=t1 / t2))
    SP = pd.DataFrame(sp)
    ch = pd.DataFrame(meta["checks"])
    checks = dict(max_abs_logit_diff_tp1_vs_tp2=float(ch.tp1_vs_tp2_max_abs_logit.max()),
                  median_abs_logit_diff=float(ch.tp1_vs_tp2_max_abs_logit.median()),
                  logit_scale_median=float(ch.logit_scale.median()),
                  same_argmax_share=float(ch.same_argmax.mean()), n_checks=int(len(ch)),
                  ranks_agree_share=float(R[R.tp == 2].ranks_agree.mean()),
                  first_token_matches_dense={f"tp{tp}/{c}": float(g.first_token_matches_dense.mean())
                                             for (tp, c), g in R.groupby(["tp", "config"])})
    S = dict(source=a.prefix, gpu=meta["gpu"], episodes=meta["done"], checks=checks,
             by_length=B.round(3).to_dict(orient="records"), tp2_speedup=SP.round(3).to_dict(orient="records"))
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    B.to_csv(os.path.join(a.out, "by_length.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 220)
    print(B.pivot_table(index="passage_len", columns=["tp", "config"], values="sparse_ms").round(1).to_string())
    print(B.pivot_table(index="passage_len", columns=["tp", "config"], values="saving_pct").round(1).to_string())
    print(SP.pivot_table(index="passage_len", columns="config", values="tp2_speedup").round(2).to_string())
    print(B[B.config.isin(["dense", "reuse_all"])].pivot_table(index=["passage_len", "config"], columns="tp",
          values=["probe_ms", "assembly_ms", "upper_ms", "head_ms"]).round(2).to_string())
    print(json.dumps(checks, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42, "savefig.bbox": "tight",
                             "lines.markersize": 4})
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.5))
        Ls = sorted(B.passage_len.unique())
        for tp, col in ((1, "#dd8452"), (2, "#4c72b0")):
            for c, sty in (("dense", "o--"), ("reuse_all", "s-"), ("gate_n42", "^:")):
                g = B[(B.tp == tp) & (B.config == c)].set_index("passage_len").loc[Ls]
                a1.plot(Ls, g.sparse_ms, sty, color=col, label=f"TP={tp} {c}")
            g = B[(B.tp == tp) & (B.config == "gate_n42")].set_index("passage_len").loc[Ls]
            a2.plot(Ls, g.saving_pct, "o-", color=col, label=f"TP={tp}, gate in path")
            g = B[(B.tp == tp) & (B.config == "reuse_all")].set_index("passage_len").loc[Ls]
            a2.plot(Ls, g.saving_pct, "s--", color=col, label=f"TP={tp}, whole passage reused")
        for ax in (a1, a2):
            ax.set_xscale("log", base=2)
            ax.set_xticks(Ls)
            ax.set_xticklabels([str(x) for x in Ls])
            ax.set_xlabel("reusable passage length (tokens)")
        a1.set_yscale("log")
        a1.set_ylabel("prefill time (ms)")
        a1.legend(fontsize=5.5)
        a2.axhline(0, color="k", lw=0.7)
        a2.set_ylabel("time saved vs. dense, same TP (%)")
        a2.legend(fontsize=6)
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.fig), exist_ok=True)
        fig.savefig(a.fig)
        print("wrote", a.fig)
    except ImportError:
        print("matplotlib not available")


if __name__ == "__main__":
    main()
