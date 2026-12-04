"""Score paired validation paths against local gold labels and resample whole contracts."""

from collections import Counter, defaultdict
import json
from statistics import mean, median
import zipfile

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_contract_four_arm import ARMS, PUB, SIZES, SPLIT, QUALITY
from analysis.kv_contract_report import PAIRS
from analysis.kv_docqa_report import estimate
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import private_rows
from analysis.kv_scrolls_input_screen import WORK as ARCHIVES, HASHES

LABELS = ("Entailment", "Contradiction", "Not mentioned")
NATIVE = "Dynamo_ordinary"


def gold_labels():
    archive = ARCHIVES / "contract_nli.zip"
    assert digest(archive) == HASHES["contract_nli"]
    with (
        zipfile.ZipFile(archive) as z,
        z.open("contract_nli/validation.jsonl") as stream,
    ):
        return {r["id"]: LABELS.index(r["output"]) for r in map(json.loads, stream)}


def interval(strata, population, draws, doc_counts, value):
    # Assign each document its known stratum means and calibrated sample residuals.
    # Summing all documents exactly reproduces the poststratified point estimate.
    totals = np.zeros(len(doc_counts))
    groups = []
    for group, doc_ids in population.items():
        sample = strata[group]
        values = [value(r) for r in sample]
        avg = mean(values)
        h, k = len(doc_ids), len(sample)
        np.add.at(totals, doc_ids, avg)
        np.add.at(
            totals, [r["doc"] for r in sample], (np.asarray(values) - avg) * h / k
        )
        groups.append((h, sample))
    point, frame_interval = estimate(groups, value)
    assert np.isclose(point, totals.sum() / np.sum(doc_counts))
    replicates = totals[draws].sum(axis=1) / doc_counts[draws].sum(axis=1)
    return dict(
        mean=point,
        sampling95=frame_interval,
        contract95=np.quantile(replicates, [0.025, 0.975]).tolist(),
    )


def report():
    assert SPLIT == "validation" or QUALITY
    panel = read(PUB / "service-panel.json")
    raw = read(PUB / "service-raw.json")
    assert digest(PUB / "decisions.json.gz") == panel["decisions"]
    cards = sorted(raw["cards"], key=lambda c: c["rank"])
    frame = private_rows(PUB / "request-index.json.gz")
    docs = {d: i for i, d in enumerate(sorted({r["doc"] for r in frame}))}
    doc_counts = np.bincount([docs[r["doc"]] for r in frame])
    names = LABELS
    if QUALITY:
        from analysis.kv_quality_articles import answers

        names = tuple("ABCD")
        truth = answers("validation", {r["id"] for r in frame})
    else:
        assert len(doc_counts) == 61 and set(doc_counts) == {17}
        truth = gold_labels()
    assert set(truth) == {r["id"] for r in frame}
    decisions = private_rows(PUB / "decisions.json.gz")
    assert len(decisions) == len(SIZES) * len(frame)
    draw = np.random.default_rng(41173).integers(0, len(docs), (5000, len(docs)))
    results = {}
    for n in SIZES:
        pop = defaultdict(list)
        strata = defaultdict(list)
        for r in decisions:
            if r["n"] == n:
                pop[r["group"]].append(docs[frame[r["i"]]["doc"]])
        sampled = []
        for t, c0, c1 in zip(
            panel["tasks"], cards[0]["rows"], cards[1]["rows"], strict=True
        ):
            if t["n"] != n:
                continue
            assert t["i"] == c0["i"] == c1["i"] and c0["n"] == c1["n"] == n
            i = t["i"]
            doc = docs[frame[i]["doc"]]
            arms = {**t["choices"], NATIVE: 2 * (t["choices"]["A_plus"] // 2)}
            expected = set(t["choices"].values()) | {
                2 * (a // 2) for a in t["choices"].values()
            }
            for card in (c0, c1):
                assert set(map(int, card["labels"])) == expected and all(
                    0 <= x < len(names) for x in card["labels"].values()
                )
            ms = {
                a: mean(
                    median(c["ms"][str(act)])
                    if a != NATIVE
                    else median(c["ordinary_ms"][str(act // 2)])
                    for c in (c0, c1)
                )
                for a, act in arms.items()
            }
            row = dict(
                doc=doc,
                group=t["group"],
                i=i,
                ms=ms,
                gold=truth[frame[i]["id"]],
                labels=[
                    {a: c["labels"][str(act)] for a, act in arms.items()}
                    for c in (c0, c1)
                ],
            )
            strata[t["group"]].append(row)
            sampled.append(row)
        for g, pool in pop.items():
            assert panel["strata"][f"{n}/{g}"] == [len(pool), len(strata[g])]

        def calc(fn):
            estimate = interval(strata, pop, draw, doc_counts, fn)
            if QUALITY:
                estimate["article95"] = estimate.pop("contract95")
            return estimate

        def accuracy(row, arm):
            return mean(int(card[arm] == row["gold"]) for card in row["labels"])

        arms = (*ARMS, NATIVE)
        rates = {a: calc(lambda r: accuracy(r, a)) for a in arms}
        diffs = {}
        for a, b in [*PAIRS, (NATIVE, "C")]:
            diffs[f"{a}_to_{b}"] = dict(
                saved_ms=calc(lambda r: r["ms"][a] - r["ms"][b]),
                accuracy_change=calc(lambda r: accuracy(r, b) - accuracy(r, a)),
                changed_predictions_card0=sum(
                    r["labels"][0][a] != r["labels"][0][b] for r in sampled
                ),
                changed_to_correct_card0=sum(
                    r["labels"][0][a] != r["gold"] == r["labels"][0][b] for r in sampled
                ),
                changed_to_wrong_card0=sum(
                    r["labels"][0][a] == r["gold"] != r["labels"][0][b] for r in sampled
                ),
            )
        selection_strata = {}
        for name, pool in strata.items():
            selection_strata[name] = dict(
                frame=len(pop[name]),
                sample=len(pool),
                sample_documents=len({r["doc"] for r in pool}),
                population_documents=len(set(pop[name])),
                observed_mean_saving_Aplus_B=mean(
                    r["ms"]["A_plus"] - r["ms"]["B"] for r in pool
                ),
                observed_wins_Aplus_B=sum(
                    r["ms"]["A_plus"] > r["ms"]["B"] for r in pool
                ),
            )
        results[str(n)] = dict(
            accuracy=rates,
            effects=diffs,
            sample=len(sampled),
            sample_documents=len({r["doc"] for r in sampled}),
            label_card_disagreements={
                a: sum(r["labels"][0][a] != r["labels"][1][a] for r in sampled)
                for a in arms
            },
            strata=selection_strata,
            sampled_predictions=[
                dict(
                    i=r["i"],
                    card0=r["labels"][0],
                    card1=r["labels"][1],
                )
                for r in sampled
            ],
        )
    keep(
        PUB / "validation-inference.json",
        dict(
            by_span=results,
            document_bootstrap_seed=41173,
            bootstrap_replicates=5000,
            label_codes=list(names),
            gold_census={names[k]: v for k, v in Counter(truth.values()).items()},
            raw=digest(PUB / "service-raw.json"),
        ),
    )


if __name__ == "__main__":
    report()
