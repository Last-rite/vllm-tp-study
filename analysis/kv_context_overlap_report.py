"""Summarize sealed choices against both measured donor costs, paired by article."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from analysis.kv_context_overlap import DOSES, HISTORY, write
from analysis.kv_history_report import paired
from analysis.kv_history_sweep import digest, jsonlines


def report(out):
    seal = json.loads((out/"seal.json").read_text())
    if digest(out/"choices.json") != seal["choices"]:
        raise ValueError("choice file differs from the seal")
    records = json.loads((out/"choices.json").read_text())
    earlier = json.loads((HISTORY/"report.json").read_text())["families"]
    old = {(r["request"], r["variant"]): r["active"] for r in earlier if r["scenario"] == "both"}
    swap = {r["request"]: r for r in json.loads((HISTORY/"swap.json").read_text())["paired"]}
    rows = []
    prompts = [r for r in jsonlines(HISTORY/"predictions.jsonl") if r["variant"] == "novel_new"]
    for ep in prompts:
        request = ep["request"]
        with np.load(HISTORY/"fresh_priors.npz") as shard:
            prior = shard[request]
        with np.load(HISTORY/"observations"/(request+".targets.npz")) as archive:
            historical = {0: archive["novel_new"], 40: archive["recurrent_new"]}
        original_owner = 1-swap[request]["owner"]
        with np.load(out/"observations"/(request+".npz")) as obs:
            assert str(obs["seal"]) == digest(out/"seal.json")
            for rec in (r for r in records if r["request"] == request):
                scores = obs[rec["token_id"]]
                owner, k = rec["owner"], rec["k"]
                active = (ep["tokens"] - (scores[:, :, 0] <= seal["tau"]).sum(1)).tolist()
                if k == 0 or (k == 40 and owner == original_owner):
                    np.testing.assert_array_equal(scores, historical[k])
                if k == 0:
                    assert active == old[request, "novel_new"]
                if k == 40:
                    assert active == (old[request, "recurrent_new"] if owner == original_owner else swap[request]["active"])
                costs = {arm: active[c] for arm, c in rec["chosen"].items()}
                l1 = costs["l1/none"]
                rows.append(dict(family=ep["family"], k=k, side=rec["side"], owner=owner, active=active,
                                 public_rows=costs["public"], l1_rows=l1, oracle_rows=min(active),
                                 gain=costs["public"]-l1, vs_original_metadata=costs["metadata"]-l1,
                                 vs_original_margin_mse=costs["margin_mse"]-l1,
                                 vs_opposite_owner=active[1-owner]-l1 if k else None,
                                 prior_l1_mae=float(np.abs(scores[owner,:,2]-prior[owner,:,2]).mean()),
                                 assigned_run=rec["tail"] if rec["side"]=="near" else rec["head"]))
    fields = ("gain", "public_rows", "l1_rows", "oracle_rows", "prior_l1_mae",
              "vs_original_metadata", "vs_original_margin_mse")
    groups = defaultdict(list)
    for r in rows:
        groups[r["k"], r["side"], r["family"]].append(r)
    families = sorted({r["family"] for r in rows})
    assert len(rows) == 160 and len(families) == 8
    summary = []
    contrasts = []
    for k in DOSES:
        by_side = {}
        for side in ("near", "far"):
            pairs = [groups[k, side, family] for family in families]
            assert all(sorted(r["owner"] for r in group)==[0,1] for group in pairs)
            by_side[side] = {f: np.array([np.mean([r[f] for r in group]) for group in pairs]) for f in fields}
            condition = {f: paired(x) for f, x in by_side[side].items()}
            if k:
                condition["vs_opposite_owner"] = paired([np.mean([r["vs_opposite_owner"] for r in group])
                                                          for group in pairs])
            summary.append(dict(k=k, side=side, **condition))
        diffs = {f: by_side["near"][f]-by_side["far"][f] for f in fields}
        contrast = dict(k=k, **{f: paired(x) for f,x in diffs.items()})
        if k == 20:
            contrast["gain_by_family"] = dict(zip(families, diffs["gain"].tolist(), strict=True))
            exact = [all(r["assigned_run"]==k for s in ("near","far") for r in groups[k,s,f]) for f in families]
            contrast["gain_exact_run_families_only"] = paired(diffs["gain"][exact])
        contrasts.append(contrast)
    return dict(measurements=rows, conditions=summary, near_minus_far=contrasts,
                endpoint_controls_reproduced=len(families)*3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/kv/context_overlap"))
    args = parser.parse_args()
    write(args.out/"report.json", report(args.out))
