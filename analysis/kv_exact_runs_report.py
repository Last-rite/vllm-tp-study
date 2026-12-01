"""Replay the locked choices against the pair of measured target donor costs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.kv_context_overlap import DOSES, write
from analysis.kv_exact_runs import ARMS
from analysis.kv_history_report import paired
from analysis.kv_history_sweep import digest


def summarize(rows):
    families = defaultdict(list)
    for r in rows:
        families[r["family"]].append(r)
    if len({len(rs) for rs in families.values()}) != 1:
        raise ValueError("unbalanced family weights")
    contrasts = {"l1_after_exact": ("exact", "exact_l1"),
                 "l1_without_exact": ("metadata", "metadata_l1"),
                 "exact_without_l1": ("metadata", "exact"),
                 "exact_with_l1": ("metadata_l1", "exact_l1")}
    means = {}
    for family, group in families.items():
        avg = {a:float(np.mean([r["costs"][a] for r in group])) for a in ARMS}
        avg["oracle"] = float(np.mean([min(r["active"]) for r in group]))
        for name,(base,model) in contrasts.items():
            avg[name] = avg[base]-avg[model]
        avg["change_in_l1_gain"] = avg["l1_after_exact"]-avg["l1_without_exact"]
        means[family] = avg
    def series(name):
        return [v[name] for v in means.values()]
    gains = np.array([r["costs"]["exact"]-r["costs"]["exact_l1"] for r in rows])
    return dict(families=len(families), settings=len(rows), unique_targets=len({r["token_id"] for r in rows}),
                costs={a:float(np.mean(series(a))) for a in (*ARMS,"oracle")},
                excess={a:float(np.mean(np.array(series(a))-series("oracle"))) for a in ARMS},
                paired={a:paired(series(a)) for a in (*contrasts,"change_in_l1_gain")},
                changed_decisions=sum(r["chosen"]["exact"] != r["chosen"]["exact_l1"] for r in rows),
                wins_ties_losses=[int((gains>0).sum()),int((gains==0).sum()),int((gains<0).sum())],
                family_gain={k:v["l1_after_exact"] for k,v in means.items()})


def report(out):
    seal = json.loads((out/"seal.json").read_text())
    for field,file in (("choices","choices.json"),("fits","fits.json"),("protocol","protocol.md")):
        if digest(out/file) != seal[field]:
            raise ValueError("mismatched freeze: "+field)
    choices = json.loads((out/"choices.json").read_text())
    tau = json.loads((out/"fits.json").read_text())["tau"]
    by_request = defaultdict(list)
    for row in choices:
        by_request[row["request"]].append(row)
    rows = []
    for request, records in by_request.items():
        with np.load(out/"observations"/(request+".npz")) as raw:
            assert str(raw["seal"]) == digest(out/"seal.json")
            assert set(raw.files)-{"seal"} == {r["token_id"] for r in records}
            for r in records:
                active = (r["tokens"]-(raw[r["token_id"]] <= tau).sum(axis=1)).tolist()
                rows.append(dict(r, active=active, costs={a:active[w] for a,w in r["chosen"].items()}))
        for k in (0,40):
            a,b = [r for r in records if r["k"]==k]
            assert a["token_id"]==b["token_id"] and a["chosen"]==b["chosen"]
    all_results = summarize(rows)
    assert (all_results["families"],all_results["settings"],all_results["unique_targets"]) == (16,160,128)
    # Old opposite-owner rule, diagnostic only, evaluated once per full-match family.
    full = [r for r in rows if r["k"]==40 and r["side"]=="near"]
    gains = []
    for r in full:
        owners = [i for i,runs in enumerate(r["runs"]) if runs==[40,40]]
        if len(owners) != 1:
            raise ValueError("ambiguous full-match owner")
        opposite_cost = r["active"][1-owners[0]]
        gains.append(opposite_cost-r["costs"]["exact_l1"])
    return dict(full_match_l1_vs_opposite_owner=paired(gains), overall=all_results,
                by_dose={str(k):summarize([r for r in rows if r["k"]==k]) for k in DOSES},
                by_dose_side={f"{k}_{s}":summarize([r for r in rows if r["k"]==k and r["side"]==s])
                              for k in DOSES for s in ("near","far")}, measurements=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/kv/exact_runs"))
    out = parser.parse_args().out
    write(out/"report.json",report(out))
