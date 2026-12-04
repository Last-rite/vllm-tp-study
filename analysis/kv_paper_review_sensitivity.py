"""Reproduce the review sensitivities from research commit 844c5ae (CPU only)."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def cases(root, releases):
    for release in releases:
        folder = root / release
        tasks = load(folder / "service-panel.json")["tasks"]
        cards = load(folder / "service-raw.json")["cards"]
        assert len({c["uuid"] for c in cards}) == 2
        for task, left, right in zip(
            tasks, cards[0]["rows"], cards[1]["rows"], strict=True
        ):
            assert all(
                (task["i"], task["n"]) == (r["i"], r["n"]) for r in (left, right)
            )
            if task["n"] == 2048:
                yield task, (left, right)


def measured(cards, field, action):
    return mean(median(card[field][str(action)]) for card in cards)


def contracts(root):
    folder = root / "contract_validation"
    frame = load(folder / "request-index.json.gz")
    native = load(folder / "dynamo.json")["workers"]
    docs = sorted({r["doc"] for r in frame})
    per_doc = Counter(r["doc"] for r in frame)
    net = Counter()
    unlock_reuse, gaps, rank = [], [], []
    rank_at_equal_prefix = []
    changed = set()
    for t, cards in cases(root, ["contract_validation", "contract_census"]):
        a, b = (t["choices"][k] for k in ("A_plus", "B"))
        if a == b:
            continue
        i = t["i"]
        assert i not in changed and native[i] == a // 2 and b % 2
        changed.add(i)
        raw = measured(cards, "ms", a) - measured(cards, "ms", b)
        if a % 2:
            gain = raw
            rank.append(raw)
            if t["pre"][a // 2] == t["pre"][b // 2]:
                rank_at_equal_prefix.append(raw)
        else:
            gap = measured(cards, "ordinary_ms", a // 2) - measured(
                cards, "ordinary_ms", b // 2
            )
            gain = measured(cards, "ordinary_ms", b // 2) - measured(cards, "ms", b)
            assert abs(raw - (gap + gain)) < 1e-8
            gaps.append(gap)
            unlock_reuse.append(gain)
        net[frame[i]["doc"]] += gain
    assert (len(unlock_reuse), len(rank), len(changed)) == (53, 181, 234)
    n = len(frame)
    draws = np.random.default_rng(41173).integers(len(docs), size=(5000, len(docs)))
    samples = np.array([net[d] for d in docs])[draws].sum(axis=1)
    counts = np.array([per_doc[d] for d in docs])[draws].sum(axis=1)
    ties = Counter(
        w for r, w in zip(frame, native, strict=True) if r["pre"][0] == r["pre"][1]
    )
    assert all(r["pre"][w] == max(r["pre"]) for r, w in zip(frame, native, strict=True))
    return dict(
        arrivals=n,
        tie_counts=dict(ties),
        snapshot_writer_differences=sum(
            r["w"] != w for r, w in zip(frame, native, strict=True)
        ),
        unlock_same_worker=mean(unlock_reuse),
        unlock_same_worker_wins=sum(v > 0 for v in unlock_reuse),
        unlock_gap=mean(gaps),
        raw_unlock=mean(gaps) + mean(unlock_reuse),
        ranked_equal_prefix=len(rank_at_equal_prefix),
        rank_equal_prefix_ms=mean(rank_at_equal_prefix),
        rank_equal_per_arrival=sum(rank_at_equal_prefix) / n,
        rank_unequal_per_arrival=(sum(rank) - sum(rank_at_equal_prefix)) / n,
        gap_per_arrival=sum(gaps) / n,
        reuse_per_arrival=sum(unlock_reuse) / n,
        rank_per_arrival=sum(rank) / n,
        raw=(sum(net.values()) + sum(gaps)) / n,
        standardized=sum(net.values()) / n,
        contract95=np.quantile(samples / counts, [0.025, 0.975]).tolist(),
    )


def suffix_check(root, name, releases):
    """Retrospective guard: revert only ordinary-to-verify moves with tail longer than donor."""
    folder = root / name
    frame = load(folder / "request-index.json.gz")
    decisions = [d for d in load(folder / "decisions.json.gz") if d["n"] == 2048]
    sizes = Counter(d["group"] for d in decisions)

    def veto(d):
        row = frame[d["i"]]
        a, b = (d["choices"][k] for k in ("A_plus", "B"))
        return a % 2 == 0 and b % 2 == 1 and row["length"] - row["start"] - 2048 > 2048

    values, guarded = defaultdict(list), defaultdict(list)
    timed_veto = 0
    for t, cards in cases(root, releases):
        a, b = (t["choices"][k] for k in ("A_plus", "B"))
        gain = measured(cards, "ms", a) - measured(cards, "ms", b)
        values[t["group"]].append(gain)
        guarded[t["group"]].append(0.0 if veto(t) else gain)
        timed_veto += int(veto(t))

    def weighted(groups):
        return sum(sizes[k] * mean(groups[k]) for k in sizes) / len(frame)

    return dict(
        vetoes=sum(map(veto, decisions)),
        vetoes_timed=timed_veto,
        original=weighted(values),
        guarded=weighted(guarded),
    )


def agents(root):
    t = load(root / "openhands_final/timing.json")
    p = load(root / "openhands_final/panel.json")
    changed = {k: p["populations"][k] for k in ["shared_move", "other_donor"]}
    rows = t["rows"]
    means = {
        arm: sum(
            size * mean(r["arm_ms"][arm] for r in rows if r["stratum"] == k)
            for k, size in changed.items()
        )
        / sum(changed.values())
        for arm in ["A_plus", "B"]
    }
    saved = means["A_plus"] - means["B"]
    assert (
        abs(
            saved * sum(changed.values()) / p["admitted"]
            - t["all_arrival_saved_ms"]["A_plus"]
        )
        < 1e-9
    )
    excluded = set(load(root / "openhands_fresh_cpu/coverage.json")["excluded_issues"])
    observed = {r["id"]: r for r in rows}
    guard_differences = []
    protected = 0
    shared = 0
    for r in load(root / "openhands_fresh_cpu/donor-decisions.json.gz"):
        if r["issue"] in excluded:
            continue
        w = r["native"]
        a = next(o for o in r["options"] if o["native"] == w)
        guard = a["fallback"]
        loss = r["prefixes"][w] - r["prefixes"][1 - w]
        if guard // 2 != w and loss >= 2048:
            guard = 2 * w
            protected += 1
        if a["B"] == a["fallback"] and a["B"] != a["A_plus"]:
            shared += 1
            assert guard == a["B"]
        if guard != a["B"]:
            row = observed[f"{r['record']}/{r['turn']}"]
            assert guard == a["fallback"]
            guard_differences.append(row["comparisons"]["fallback"]["saving"])
    assert (protected, shared, len(guard_differences)) == (20, 141, 9)
    return dict(
        changed=sum(changed.values()),
        weighted_changed_service_ms=means,
        guard_disagreements=len(guard_differences),
        guard_to_joint_us_per_arrival=1000 * sum(guard_differences) / p["admitted"],
        protected=protected,
        shared_moves=shared,
        changed_only_saving=saved,
        unchanged=p["admitted"] - sum(changed.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    print(
        json.dumps(
            dict(
                contracts=contracts(root),
                agents=agents(root),
                quality_guard=suffix_check(
                    root, "quality_validation", ["quality_validation"]
                ),
                contract_guard=suffix_check(
                    root,
                    "contract_validation",
                    ["contract_validation", "contract_census"],
                ),
            ),
            indent=2,
        )
    )
