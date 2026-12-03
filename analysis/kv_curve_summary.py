#!/usr/bin/env python3
"""Summarise a service-curve run (harness/kv_executor.py curve). Standard library only.

  python3 analysis/kv_curve_summary.py results/kv/executor/runs_curve_20261203-152806_514813.csv

Per prompt: ms per active row from a straight-line fit of upper_ms, residual spread, and the steps between
adjacent counts larger than --step-ms. Pooled: per active count, the median residual across prompts
(the shape table a router can add to a linear rows model) and the counts that are slow on every prompt
that covers them.
"""
import argparse
import collections
import csv
import json
import statistics as st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--step-ms", type=float, default=0.5)
    ap.add_argument("--slow-ms", type=float, default=0.5)
    a = ap.parse_args()
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    n_tok = {}
    for r in csv.DictReader(open(a.csv)):
        by[r["request"]][int(r["active_rows"])].append(float(r["upper_ms"]))
        n_tok[r["request"]] = int(r["n_tokens"])
    prompts, resid = {}, collections.defaultdict(dict)
    for q, d in sorted(by.items()):
        xs = sorted(d)
        m = {x: st.median(d[x]) for x in xs}
        mx, my = st.mean(xs), st.mean(m.values())
        slope = sum((x - mx) * (m[x] - my) for x in xs) / sum((x - mx) ** 2 for x in xs)
        for x in xs:
            resid[x][q] = m[x] - (my + slope * (x - mx))
        prompts[q] = dict(
            n_tokens=n_tok[q], active_range=[xs[0], xs[-1]], us_per_row=round(1000 * slope, 2),
            repeat_spread_ms=round(st.median(max(d[x]) - min(d[x]) for x in xs), 4),
            resid_mad_ms=round(st.median(abs(resid[x][q]) for x in xs), 4),
            steps=[[x, round(m[x] - m[x - 1], 3)] for x in xs[1:] if abs(m[x] - m[x - 1]) > a.step_ms])
    table = {x: round(st.median(v.values()), 4) for x, v in sorted(resid.items())}
    slow = [x for x, v in sorted(resid.items()) if len(v) >= 2 and all(r > a.slow_ms for r in v.values())]
    print(json.dumps(dict(source=a.csv, prompts=prompts, slow_counts_all_prompts=slow,
                          residual_table_ms=table,
                          note="upper_ms residual vs each prompt's straight line; slow = above --slow-ms on every "
                               "prompt covering that count (needs >= 2 prompts)"), indent=1))


if __name__ == "__main__":
    main()
