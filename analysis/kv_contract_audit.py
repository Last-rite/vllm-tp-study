"""Check replay identity, release ordering, frozen features and history attribution."""

from collections import Counter, defaultdict
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_contract_four_arm import PUB, WORK, SCREEN, SIZES, SPLIT, load, score
from analysis.kv_joint_finish import choose
from analysis.kv_local_mode_transfer import LOCK
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import private_rows
from analysis.kv_scale_frame import PILOT
from analysis.kv_trust_inputs import GATE


def audit():
    rows, _ = load()
    model = read(LOCK)["models"]["feedback"]
    margin = read(PILOT / "decisions.json")["margin_ms"]
    threshold = read(GATE)["threshold"]
    scores = private_rows(WORK / "features.json.gz")
    panel = read(PUB / "past-panel.json")
    assert panel["features"] == digest(WORK / "features.json.gz")
    labels = {
        (r["i"], r["n"]): r
        for card in read(PUB / "past-raw.json")["cards"]
        for r in card["rows"]
    }
    choices = private_rows(PUB / "decisions.json.gz")
    draws = read(PUB / "dynamo.json")["workers"]
    same_states = defaultdict(dict)
    presence_equal = Counter()
    any_prior = Counter()
    categories = defaultdict(Counter)
    priors_used = set()
    split_rates = defaultdict(list)
    for s, entry in zip(scores, choices, strict=True):
        i, n = s["i"], s["n"]
        row = rows[i]
        old, _ = score(s, row, row["w"], {}, model, margin, threshold)
        if old["A_plus"] != old["B"]:
            same_states[n][row["id"]] = (old["A_plus"], old["B"])
        a, prior = score(s, row, draws[i], labels, model, margin, threshold)
        assert (i, n, a) == (entry["i"], entry["n"], entry["choices"])
        active = [j for j in prior if labels[j, n].get("control", True)]
        for j in active:
            w = rows[j]["w"]
            assert j < i and row["banks"][str(n)][w][1] == j
            priors_used.add((j, n))
            split_rates[n].append(labels[j, n]["failed"] / n)
        presence = choose(s["gap"], [None, None], draws[i]) if active else a["B"]
        any_prior[n] += bool(active)
        presence_equal[n] += presence == a["C"]
        if a["A_plus"] // 2 != a["B"] // 2:
            pair = f"{a['A_plus'] % 2}_to_{a['B'] % 2}"
            categories[n][pair] += 1
    assert priors_used == set(labels)
    out = {}
    for n in SIZES:
        compared = {}
        if SPLIT == "train":
            expected = {
                v["request"]: (v["local"], v["joint"])
                for v in read(SCREEN / f"contract_nli-release-{n}-switches.json")
            }
            assert expected == same_states[n]
            compared["reproduced_screen_switches"] = len(expected)
        rates = split_rates[n]
        out[str(n)] = dict(
            **compared,
            baseline_tie_draws_different=sum(r["w"] != draws[r["i"]] for r in rows),
            margin_or_tie_with_prior=any_prior[n],
            presence_matches_C=presence_equal[n],
            requests=len(rows),
            switched_worker_mode_counts=dict(categories[n]),
            prior_failed_fraction_median=float(np.median(rates)) if rates else None,
        )
    keep(
        PUB / "audit.json",
        dict(
            by_span=out,
            unique_prior_observations=len(priors_used),
            frame=digest(PUB / "frame.json"),
            decisions=digest(PUB / "decisions.json.gz"),
        ),
    )
    print(out)


if __name__ == "__main__":
    audit()
