#!/usr/bin/env python3
"""Summarise E3 paired timing (harness/kv_executor.py e3 runs CSV). Standard library only.

  python3 analysis/kv_e3_summary.py results/kv/executor/runs_e3-test-o0_20261202-235342_513554.csv \
      [--replicate results/kv/executor/runs_e3-test-o0_20261202-193924_513187.csv] [--skip-repeat0]

Reports per-variant component medians, the same-donor null, the donor gap |A-B| for distinct and
identical donors, time vs active rows, the sparse saving against the packed all-fresh baseline,
choose-on-one-group / evaluate-on-the-other gain with a family bootstrap, and (optionally) how well
per-episode A-B replicates in another job. Two-GPU runs (T13) get a within-device donor comparison,
--pad-multiple runs a padding section, and --decisions joins frozen routing choices (metadata, history,
...) to measured times with the split-half oracle.
"""
import argparse
import collections
import csv
import json
import math
import random
import statistics as st


def load(path, skip0=False):
    rows = [r for r in csv.DictReader(open(path)) if not (skip0 and r["repeat"] == "0")]
    ep = collections.defaultdict(lambda: collections.defaultdict(list))
    meta = {}
    for r in rows:
        w = r["worker"]
        ep[r["request"]][w].append(float(r["sparse_ms"]))
        ep[r["request"]]["act_" + w].append(int(r["active_rows"]))
        ep[r["request"]][f"g{r['group']}_{w}"].append(float(r["sparse_ms"]))
        meta[r["request"]] = dict(family=r["family"], identical=r["identical_donors"] == "True")
    return rows, ep, meta


def q(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))]


def fit(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    return dict(slope=sxy / sxx, intercept=my - mx * sxy / sxx, r=sxy / math.sqrt(sxx * syy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--replicate", default=None)
    ap.add_argument("--skip-repeat0", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--decisions", default=None, help='JSON {request: {policy: "A"|"B"}} from the routing owner')
    ap.add_argument("--baseline-policy", default="metadata_time")
    a = ap.parse_args()
    rows, ep, meta = load(a.csv, a.skip_repeat0)
    med = lambda v: round(st.median(v), 4)
    out = dict(source=a.csv, episodes=len(ep), rows=len(rows),
               status=dict(collections.Counter(r["status"] for r in rows)))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["worker"]].append(r)
    out["components_ms"] = {
        w: {c: med([float(r[c]) for r in rs if r.get(c) not in (None, "")])
            for c in ("sparse_ms", "probe_ms", "gate_ms", "feedback_ms", "assembly_ms", "upper_ms", "head_ms")
            if rs[0].get(c) not in (None, "")}
        for w, rs in sorted(by.items())}
    out["first_token_agreement"] = {w: round(sum(r["first_token_matches_dense"] == "True" for r in rs) / len(rs), 4)
                                    for w, rs in sorted(by.items())}
    diff = [int(r["mask_rows_differing_from_hf_gate"]) for r in rows if r.get("mask_rows_differing_from_hf_gate")]
    if diff:
        out["inpath_vs_hf_gate_mask"] = dict(runs=len(diff), identical=round(sum(d == 0 for d in diff) / len(diff), 4),
                                             median_rows=st.median(diff), max_rows=max(diff))
    per_rep = collections.defaultdict(dict)
    for r in rows:
        per_rep[(r["request"], r["repeat"])][r["worker"]] = float(r["sparse_ms"])
    null = [v[w + "_null"] - v[w] for v in per_rep.values() for w in "AB" if w + "_null" in v]
    m0 = st.median(null)
    out["null_ms"] = dict(median=round(m0, 4), iqr=[round(q(null, .25), 4), round(q(null, .75), 4)],
                          mad=round(st.median(abs(x - m0) for x in null), 4))
    gap = {k: st.median(e["A"]) - st.median(e["B"]) for k, e in ep.items()}
    distinct = [abs(v) for k, v in gap.items() if not meta[k]["identical"]]
    ident = [abs(v) for k, v in gap.items() if meta[k]["identical"]]
    out["abs_A_minus_B_ms"] = dict(distinct_median=med(distinct), distinct_p90=round(q(distinct, .9), 4),
                                   identical_median=med(ident) if ident else None, identical_n=len(ident))
    f = fit([st.median(e["act_A"]) - st.median(e["act_B"]) for e in ep.values()], list(gap.values()))
    out["gap_vs_active_row_gap"] = dict(r=round(f["r"], 3), us_per_row=round(1000 * f["slope"], 2))
    xs, ys, rel = [], [], []
    for e in ep.values():
        for w in "AB":
            xs.append(st.median(e["act_dense_packed"]) - st.median(e["act_" + w]))
            ys.append(st.median(e["dense_packed"]) - st.median(e[w]))
            rel.append(ys[-1] / st.median(e["dense_packed"]))
    f = fit(xs, ys)
    out["saving_vs_packed_all_fresh"] = dict(
        median_ms=med(ys), median_relative=med(rel), frac_faster=round(sum(y > 0 for y in ys) / len(ys), 4),
        us_per_removed_row=round(1000 * f["slope"], 2), fixed_ms=round(f["intercept"], 3), r=round(f["r"], 3))
    gains = {}
    for k, e in ep.items():
        g = []
        for c, h in (("0", "1"), ("1", "0")):
            pick = "A" if st.median(e[f"g{c}_A"]) <= st.median(e[f"g{c}_B"]) else "B"
            ev = {w: st.median(e[f"g{h}_{w}"]) for w in "AB"}
            g.append((ev["A"] + ev["B"]) / 2 - ev[pick])
        gains[k] = st.mean(g)
    fam = collections.defaultdict(list)
    for k, g in gains.items():
        fam[meta[k]["family"]].append(g)
    fams = sorted(fam)
    rnd = random.Random(0)
    boot = sorted(st.mean([x for f_ in (rnd.choice(fams) for _ in fams) for x in fam[f_]]) for _ in range(a.boot))
    out["choose_then_evaluate_gain_vs_random_ms"] = dict(
        mean=round(st.mean(gains.values()), 4), median=med(list(gains.values())),
        family_bootstrap_95=[round(q(boot, .025), 4), round(q(boot, .975), 4)], families=len(fams))
    if rows and rows[0].get("device_index") not in (None, "") and len({r["device_index"] for r in rows}) > 1:
        cell = collections.defaultdict(list)          # (request, device, worker) -> ms
        for r in rows:
            if r["worker"] in ("A", "B", "dense_packed"):
                cell[(r["request"], r["device_index"], r["worker"])].append(float(r["sparse_ms"]))
        ks = [k for k in sorted(ep) if all(cell[(k, d, w)] for d in "01" for w in ("A", "B", "dense_packed"))]
        m_ = lambda k, d, w: st.median(cell[(k, d, w)])
        g0 = [m_(k, "0", "A") - m_(k, "0", "B") for k in ks]           # A-B with both donors on GPU 0
        g1 = [m_(k, "1", "A") - m_(k, "1", "B") for k in ks]           # ... and on GPU 1
        f = fit(g0, g1)
        dev = [m_(k, "1", "dense_packed") - m_(k, "0", "dense_packed") for k in ks]
        sv = {d: [m_(k, d, "dense_packed") - m_(k, d, w) for k in ks for w in "AB"] for d in "01"}
        donor = {k: (x + y) / 2 for k, x, y in zip(ks, g0, g1)}
        out["device_swap"] = dict(
            episodes=len(ks),
            r_within_device_gap_gpu0_vs_gpu1=round(f["r"], 3),
            sign_agreement=round(sum((x > 0) == (y > 0) for x, y in zip(g0, g1)) / len(ks), 4),
            abs_gap_median_ms={"gpu0": med([abs(x) for x in g0]), "gpu1": med([abs(x) for x in g1])},
            baseline_gpu1_minus_gpu0_ms=dict(median=med(dev), iqr=[round(q(dev, .25), 4), round(q(dev, .75), 4)]),
            saving_vs_same_device_all_fresh_ms={d: dict(median=med(v), frac_faster=round(sum(x > 0 for x in v) / len(v), 4))
                                                for d, v in sv.items()},
            note="A-B is compared within each GPU (each donor ran on both GPUs across placements), so a device "
                 "offset cancels; a donor effect keeps its sign on both GPUs")
    pads = {w: [(st.median(e[w + "_pad"]) - st.median(e[w]), st.median(e["act_" + w + "_pad"]) - st.median(e["act_" + w]))
                for e in ep.values() if e.get(w + "_pad")] for w in "AB"}
    if any(pads.values()):
        allp = [x for v in pads.values() for x in v]
        d_ = [x for x, _ in allp]
        out["padding"] = dict(
            pad_minus_unpadded_ms=dict(median=med(d_), mean=round(st.mean(d_), 4),
                                       frac_faster=round(sum(x < 0 for x in d_) / len(d_), 4)),
            rows_added_median=st.median([n for _, n in allp]),
            by_donor={w: med([x for x, _ in v]) for w, v in pads.items() if v},
            note="negative = the padded mask (more recomputed rows) is faster")
    per_ep = {k: st.mean([st.median(e["dense_packed"]) - st.median(e[w]) for w in "AB"]) for k, e in ep.items()}
    fam_sv = collections.defaultdict(list)
    for k, v in per_ep.items():
        fam_sv[meta[k]["family"]].append(v)
    out["saving_vs_packed_all_fresh"]["family_weighted_mean_ms"] = round(st.mean(st.mean(v) for v in fam_sv.values()), 4)
    if a.decisions:
        dec = json.load(open(a.decisions))                       # {request: {policy: "A" | "B"}}
        ks = [k for k in sorted(ep) if k in dec]
        pol = sorted({p for k in ks for p in dec[k]})
        t = {k: {w: st.median(ep[k][w]) for w in "AB"} for k in ks}
        res = {p: {k: t[k][dec[k][p]] for k in ks if dec[k].get(p) in ("A", "B")} for p in pol}
        res["oracle_split_half"] = {k: st.mean(st.median(ep[k][f"g{h}_" + ("A" if st.median(ep[k][f"g{c}_A"]) <= st.median(ep[k][f"g{c}_B"]) else "B")])
                                               for c, h in (("0", "1"), ("1", "0"))) for k in ks}
        base_p = a.baseline_policy if a.baseline_policy in res else pol[0]
        rep_ = {}
        for p, v in res.items():
            common = [k for k in v if k in res[base_p]]
            diff = {k: res[base_p][k] - v[k] for k in common}            # positive = p faster than baseline
            fam = collections.defaultdict(list)
            for k, x in diff.items():
                fam[meta[k]["family"]].append(x)
            fams = sorted(fam)
            rnd = random.Random(1)
            boot = sorted(st.mean([x for f_ in (rnd.choice(fams) for _ in fams) for x in fam[f_]]) for _ in range(a.boot))
            rep_[p] = dict(requests=len(v), mean_ms=round(st.mean(v.values()), 4),
                           saving_vs_baseline_ms=round(st.mean(diff.values()), 4) if diff else None,
                           family_bootstrap_95=[round(q(boot, .025), 4), round(q(boot, .975), 4)] if diff else None,
                           changed_choices=sum(dec[k].get(p) != dec[k].get(base_p) for k in common) if p in pol else None)
        out["policies"] = dict(source=a.decisions, baseline=base_p, by_policy=rep_)
    if a.replicate:
        _, ep2, _ = load(a.replicate, skip0=True)
        ks = sorted(set(ep) & set(ep2))
        g2 = {k: st.median(ep2[k]["A"]) - st.median(ep2[k]["B"]) for k in ks}
        f = fit([gap[k] for k in ks], [g2[k] for k in ks])
        out["replication"] = dict(source=a.replicate, episodes=len(ks), r=round(f["r"], 3),
                                  note="per-episode A-B in another job (repeat 0 dropped there)")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
