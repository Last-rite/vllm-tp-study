"""Combine both H100 runs and estimate contract-level paired effects."""

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_contract_census import N, OLD, OUT, fallback, load
from analysis.kv_contract_validation_report import gold_labels, interval
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import private_rows

SAME = "000-same"
UNLOCK = "010-0to1"
RANK = "010-1to1"
ARMS = ("A_plus", "fallback", "B", "ordinary")
PAIRS = (("A_plus", "B"), ("A_plus", "fallback"), ("fallback", "B"), ("ordinary", "B"))


def read_measurements(root):
    manifest = read(root / "service-panel.json")
    job = read(root / "service-job.json")
    assert job["seal"] == digest(root / "service-panel.json")
    assert job["inputs"] == digest(root / "service-inputs.sha256")
    receipt = read(root / "service-cost.json")["accounting"]
    assert receipt[:3] == [job["job"], "COMPLETED", "0:0"]
    cards = sorted(read(root / "service-raw.json")["cards"], key=lambda c: c["rank"])
    assert len(cards) == len({c["uuid"] for c in cards}) == 2
    for rank, c in enumerate(cards):
        assert (c["rank"], c["job"], c["seal"], c["mode"]) == (
            rank,
            job["job"],
            job["seal"],
            "service",
        )
        assert "H100" in c["device"]
    for t, *pair in zip(manifest["tasks"], *(c["rows"] for c in cards), strict=True):
        assert all((c["i"], c["n"]) == (t["i"], t["n"]) for c in pair)
        if t["n"] == N:
            yield t, pair


def build():
    u = read(OUT / "service-panel.json")
    assert u["previous_raw"] == digest(OLD / "service-raw.json")
    assert u["previous_panel"] == digest(OLD / "service-panel.json")
    assert u["decisions"] == digest(OLD / "decisions.json.gz")

    def runtime_files(root):
        return {
            name: h
            for h, name in (
                s.split("  ")
                for s in (root / "service-inputs.sha256").read_text().splitlines()
            )
            if name.endswith(".py") or name.startswith("model/")
        }

    assert runtime_files(OLD) == runtime_files(OUT)
    raw_rows, _ = load()
    draw = read(OLD / "dynamo.json")["workers"]
    decisions = [d for d in private_rows(OLD / "decisions.json.gz") if d["n"] == N]
    names = sorted({r["doc"] for r in raw_rows})
    doc_index = {name: i for i, name in enumerate(names)}
    counts = np.bincount([doc_index[r["doc"]] for r in raw_rows])
    assert len(counts) == 61 and set(counts) == {17}
    gold = gold_labels()
    assert set(gold) == {r["id"] for r in raw_rows}
    population = defaultdict(list)
    sampled = defaultdict(list)
    seen = set()
    measures = Counter()
    for d, raw in zip(decisions, raw_rows, strict=True):
        assert d["i"] == raw["i"]
        population[d["group"]].append(doc_index[raw["doc"]])
    for root, newer in ((OLD, False), (OUT, True)):
        for t, cards in read_measurements(root):
            i = t["i"]
            assert i not in seen
            seen.add(i)
            d = decisions[i]
            raw = raw_rows[i]
            a, b = t["choices"]["A_plus"], t["choices"]["B"]
            assert d["choices"] == t["choices"] and d["group"] == t["group"]
            assert raw["pre"] == t["pre"] and a // 2 == draw[i]
            assert a == t["choices"]["A_star"] and b == t["choices"]["C"]
            f = fallback(raw, draw[i])
            assert f == (b if t["group"] == UNLOCK else a)
            codes = dict(A_plus=a, fallback=f, B=b, ordinary=2 * draw[i])
            values, labels = [], []
            expected_actions = set(t["choices"].values())
            expected_labels = expected_actions | {
                2 * (x // 2) for x in expected_actions
            }
            verifiers = {str(x // 2) for x in expected_actions if x % 2}
            for c in cards:
                assert (
                    set(map(int, c["ms"])) == expected_actions
                    and set(map(int, c["labels"])) == expected_labels
                )
                assert (
                    all(0 <= v < 3 for v in c["labels"].values())
                    and set(c["quality"]) == verifiers
                )
                assert all(
                    len(v) == 2 and all(isfinite(x) and x > 0 for x in v)
                    for v in [*c["ms"].values(), *c["ordinary_ms"].values()]
                )
                values.append(
                    {
                        k: median(c["ordinary_ms"][str(draw[i])])
                        if k == "ordinary"
                        else median(c["ms"][str(x)])
                        for k, x in codes.items()
                    }
                )
                labels.append({k: c["labels"][str(x)] for k, x in codes.items()})
            for w in verifiers:
                left, right = (c["quality"][w] for c in cards)
                assert 0 <= left["accepted"] <= N and 0 <= right["accepted"] <= N
                assert (
                    left["forced_fresh"] is not None and right["forced_fresh"] is None
                )
                measures["forced_total"] += 1
                measures["forced_passed"] += bool(left["forced_fresh"])
                measures["accepted_card_mismatch"] += (
                    left["accepted"] != right["accepted"]
                )
            measures["sampled"] += 1
            measures["label_card_mismatch_requests"] += labels[0] != labels[1]
            times = {k: mean(v[k] for v in values) for k in ARMS}
            sampled[d["group"]].append(
                dict(
                    i=i,
                    doc=doc_index[raw["doc"]],
                    new=newer,
                    ms=times,
                    card=values,
                    codes=codes,
                    labels=labels,
                    gold=gold[raw["id"]],
                )
            )
    for g in (UNLOCK, RANK):
        assert {r["i"] for r in sampled[g]} == {
            d["i"] for d in decisions if d["group"] == g
        }
    assert [len(sampled[g]) for g in (SAME, UNLOCK, RANK)] == [20, 53, 181]
    assert sum(r["new"] for pool in sampled.values() for r in pool) == 172
    draws = np.random.default_rng(41173).integers(0, len(names), (5000, len(names)))

    def stat(fn):
        return interval(sampled, population, draws, counts, fn)

    def correct(r, k):
        return mean(int(v[k] == r["gold"]) for v in r["labels"])

    absolute = {
        k: dict(ms=stat(lambda r: r["ms"][k]), accuracy=stat(lambda r: correct(r, k)))
        for k in ARMS
    }
    effects = {}
    for a, b in PAIRS:
        saved = stat(lambda r: r["ms"][a] - r["ms"][b])
        changed = [
            r
            for group in sampled.values()
            for r in group
            if r["codes"][a] != r["codes"][b]
        ]
        across_contracts = {}
        if a != "ordinary":
            totals = np.zeros(len(names))
            for r in changed:
                totals[r["doc"]] += r["ms"][a] - r["ms"][b]
            assert np.isclose(saved["mean"], totals.sum() / len(decisions))
            direct = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            assert np.allclose(saved["contract95"], np.quantile(direct, [0.025, 0.975]))
            leave_one_out = (totals.sum() - totals) / (len(decisions) - counts)
            across_contracts = dict(
                faster_contracts=int(np.sum(totals > 0)),
                slower_contracts=int(np.sum(totals < 0)),
                equal_contracts=int(np.sum(totals == 0)),
                leave_one_contract_out_ms=[
                    float(leave_one_out.min()),
                    float(leave_one_out.max()),
                ],
            )
        effects[a + "-" + b] = dict(
            **across_contracts,
            saved_ms=saved,
            percent_of_estimated_baseline=100
            * saved["mean"]
            / absolute[a]["ms"]["mean"],
            accuracy_delta=stat(lambda r: correct(r, b) - correct(r, a)),
            mappings_ms=[
                stat(
                    lambda r: (
                        r["card"][(r["codes"][a] // 2) ^ s][a]
                        - r["card"][(r["codes"][b] // 2) ^ s][b]
                    )
                )["mean"]
                for s in (0, 1)
            ],
            sampled_predictions_changed=sum(
                r["labels"][0][a] != r["labels"][0][b] for r in changed
            ),
            sampled_to_correct=sum(
                r["labels"][0][a] != r["gold"] == r["labels"][0][b] for r in changed
            ),
            sampled_to_wrong=sum(
                r["labels"][0][a] == r["gold"] != r["labels"][0][b] for r in changed
            ),
        )
    transitions = {}
    for g in (UNLOCK, RANK):
        pool = sampled[g]
        summary = {}
        for label, rs in (
            ("initial", [r for r in pool if not r["new"]]),
            ("extension", [r for r in pool if r["new"]]),
            ("all", pool),
        ):
            gains = [r["ms"]["A_plus"] - r["ms"]["B"] for r in rs]
            summary[label] = dict(
                requests=len(rs),
                documents=len({r["doc"] for r in rs}),
                wins=sum(v > 0 for v in gains),
                mean_saved_ms=mean(gains),
                median_saved_ms=median(gains),
            )
        transitions[g] = summary
    costs = read(OUT / "service-cost.json")
    keep(
        OUT / "results.json",
        dict(
            arrivals=len(decisions),
            documents=len(names),
            counts={g: len(v) for g, v in population.items()},
            agreement_sample=len(sampled[SAME]),
            absolute=absolute,
            effects=effects,
            transitions=transitions,
            checks=dict(measures),
            new_su=costs["su"],
            bootstrap_seed=41173,
            bootstrap_draws=len(draws),
            raw_sha256=[digest(p / "service-raw.json") for p in (OLD, OUT)],
        ),
    )
    return transitions, sampled, effects


def figure(groups, effects):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for y, key in enumerate(("A_plus-B", "A_plus-fallback", "fallback-B")):
        s = effects[key]["saved_ms"]
        left.hlines(y, *s["contract95"], color="#28658b", lw=2)
        left.scatter(s["mean"], y, color="#174b6b", s=45)
        left.text(s["mean"], y + 0.17, f"{s['mean']:.2f}", ha="center", fontsize=9)
    left.set_yticks(
        [0, 1, 2], ["Joint vs. local", "Fallback vs. local", "Joint vs. fallback"]
    )
    left.set_ylim(2.50, -0.5)
    left.axvline(0, color=".6", ls="--")
    left.set_xlabel("Mean ms saved per incoming request")
    left.set_title("Across 1,037 arrivals")
    for key, name, color in (
        (UNLOCK, "Ordinary → verify", "#28658b"),
        (RANK, "Verify → verify", "#be561c"),
    ):
        vals = np.sort([r["ms"]["A_plus"] - r["ms"]["B"] for r in groups[key]])
        right.step(
            vals,
            np.arange(1, len(vals) + 1) / len(vals),
            where="post",
            color=color,
            label=f"{name} (n={len(vals)})",
        )
    right.axvline(0, color=".6", ls="--")
    right.set_xlabel("Paired ms saved on a worker change")
    right.set_ylabel("Fraction of changes at or below x")
    right.set_title("Every changed placement")
    right.legend(frameon=False, fontsize=9)
    fig.savefig(Path("docs/figures/kv-contract-census.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    t, s, e = build()
    figure(s, e)
    print(t)
