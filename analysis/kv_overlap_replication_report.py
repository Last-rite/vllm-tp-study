"""Report per-article savings and deletion sensitivity in the untouched replication."""
from collections import Counter, defaultdict

import numpy as np

from analysis.kv_context_overlap import write
from analysis.kv_frozen_overlap import OverlapStudy, load, read_scores, setup, verify_seal
from analysis.kv_frozen_overlap_report import costs
from analysis.kv_history_report import paired
from analysis.kv_history_sweep import digest
from analysis.kv_overlap_replication_inputs import DISCOVERY, OUT, WORK, new_targets

STUDY = OverlapStudy(OUT, WORK, 32, 5, new_targets)
ENDPOINTS = ("saved", "saved_vs_random")


def deletion_summary(values):
    total = sum(values.values())
    n = len(values)
    loo = {name:(total-value)/(n-1) for name,value in values.items()}
    positive = sorted(((name, v) for name,v in values.items() if v > 0), key=lambda pair:-pair[1])
    return dict(leave_one_out=loo, range=[min(loo.values()), max(loo.values())],
                improved=sum(x > 0 for x in values.values()), tied=sum(x == 0 for x in values.values()),
                worse=sum(x < 0 for x in values.values()), largest_two=positive[:2])


def report():
    eps, fit = setup(STUDY)
    verify_seal(STUDY)
    split = load("split.json", STUDY)
    assert split["discovery_report"] == digest(DISCOVERY/"report.json")
    binding = digest(OUT/"seal.json")
    locked = defaultdict(list)
    for row in load("choices.json", STUDY):
        locked[row["family"]].append(row)
    assert set(locked) == set(split["holdout"])
    per_article = {k:{} for k in (0, 20, 40)}
    measured = []
    for ep in eps:
        name = ep["family"]
        choices = locked[name]
        keys = {r["token_id"] for r in choices}
        assert len(keys) == len(choices) == 5
        scores = read_scores(OUT/"observations"/(ep["request"]+".npz"), binding, keys, ep["length"])
        groups = defaultdict(list)
        for row in choices:
            assert row["relation"] == "new" and not row["replay"] and row["request"] == ep["request"]
            active = (row["tokens"] - (scores[row["token_id"]] <= fit["tau"]).sum(axis=1)).tolist()
            measured.append(dict(**row, active=active))
            entry = costs(active, row["chosen"])
            entry["saved_vs_random"] = entry["random"] - entry["l1"]
            groups[row["overlap"]].append(entry)
        assert Counter((r["overlap"], r["owner"]) for r in choices) == Counter([(0,None),(20,0),(20,1),(40,0),(40,1)])
        for k, rows in groups.items():
            per_article[k][name] = {m:float(np.mean([r[m] for r in rows])) for m in rows[0]}
    cells = {}
    for k, families in per_article.items():
        cells[k] = dict(estimates={m:paired([r[m] for r in families.values()]) for m in next(iter(families.values()))},
                        sensitivity={m:deletion_summary({f:r[m] for f,r in families.items()}) for m in ENDPOINTS},
                        families=families)
    contrasts = {k:{m:paired([r[m]-per_article[0][f][m] for f,r in per_article[k].items()])
                   for m in (*ENDPOINTS, "gap")} for k in (20, 40)}
    return dict(cells=cells, minus_fresh=contrasts, measurements=measured, discovery_report=split["discovery_report"])


if __name__ == "__main__":
    write(OUT/"report.json", report())
    print("Replication report complete.", flush=True)
