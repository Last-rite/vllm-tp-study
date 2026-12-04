"""Descriptive replay of the original frozen metadata/L1 pair on the new test prompts."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.kv_context_overlap import DOSES, HISTORY, token_id, write
from analysis.kv_exact_runs import frozen_choices, settings
from analysis.kv_history_report import paired
from analysis.kv_history_sweep import digest, jsonlines


def replay(out, episodes):
    seal = json.loads((out/"seal.json").read_text())
    assert seal["episodes"] == digest(episodes) and seal["historical_l1"] == digest(out/"prior_l1.npz")
    old_file = HISTORY/"fits.json"
    assert digest(old_file) == json.loads((HISTORY/"seal.json").read_text())["fits"]
    old = json.loads(old_file.read_text())
    assert old["tau"] == json.loads((out/"fits.json").read_text())["tau"]
    fitted = dict(scale=old["scales"]["l1"], models={k:old["models"][k] for k in ("public","l1/none")})
    measured = json.loads((out/"report.json").read_text())["measurements"]
    lookup = {r["token_id"]: r["active"] for r in measured}
    selected_rows = defaultdict(list)
    family_gains = defaultdict(lambda: defaultdict(list))
    with np.load(out/"prior_l1.npz") as priors:
        for ep in jsonlines(episodes):
            for _,k,_,target in settings(ep,(ep["owner"],)):
                picks = frozen_choices(ep,target,priors[ep["request"]],fitted)
                costs = lookup[token_id(target)]
                for arm, worker in picks.items():
                    selected_rows[arm].append(costs[worker])
                family_gains[ep["family"]][k].append(costs[picks["public"]]-costs[picks["l1/none"]])
    by_dose = {str(k):paired([np.mean(g[k]) for g in family_gains.values()]) for k in DOSES}
    overall = paired([np.mean([np.mean(g[k]) for k in DOSES]) for g in family_gains.values()])
    return dict(original_fit_sha256=digest(old_file),by_dose=by_dose, overall=overall,
                mean_active_rows={arm:float(np.mean(vals)) for arm,vals in selected_rows.items()})


if __name__ == "__main__":
    out = Path("results/kv/exact_runs")
    write(out/"transfer.json",replay(out, Path("../kv-shape-work/episodes.jsonl")))
