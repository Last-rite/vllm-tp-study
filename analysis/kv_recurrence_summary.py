"""Summarize the matched runs and verify their public hash chain without private data."""

from collections import Counter, defaultdict
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_recurrence_inputs import DESIGN, OUT, PROTOCOL, N
from analysis.kv_recurrence_replay import PRIMARY, SEEDS
from analysis.kv_recurrence_score import HARDWARE, LOCK, key, paths


def main():
    d = read(DESIGN)
    roster = read(HARDWARE)
    score = private_rows(OUT / "scored.json.gz")
    assert d["protocol"] == digest(PROTOCOL) and roster["choices_sha256"] == digest(
        LOCK
    )
    assert score["hardware_lock"] == digest(HARDWARE)
    frozen = private_rows(LOCK)
    assert set(frozen["rows"]) == set(score["rows"])
    cells = score["cells"]
    assert len(cells) == 384
    groups = defaultdict(list)
    for c in cells:
        groups[c["width"], c["reference"], c["rate"]].append(c)
    summary = []
    for (w, reference, rate), runs in groups.items():
        assert {r["seed"] for r in runs} == set(SEEDS)
        counts = sum((Counter(r["counts"]) for r in runs), Counter())
        m = sum((Counter(r["measures"]) for r in runs), Counter())
        k = len(runs)
        x = dict(
            width=w,
            reference=reference,
            rate=rate,
            per_run={name: v / k for name, v in (counts | Counter()).items()},
        )
        x["per_run"].update(
            {name: v / k for name, v in m.items() if "error" not in name}
        )
        x["active_repos"] = len({repo for r in runs for repo in r["per_repo"]})
        x["switch_repos"] = len(
            {repo for r in runs for repo, v in r["per_repo"].items() if v["switch"]}
        )
        if m["observations"]:
            x["mae_rows"] = {
                a: m[a + "_abs_error"] / m["observations"]
                for a in ("metadata", "history", "carry")
            }
        summary.append(x)
    key100 = (4, PRIMARY, 100)
    runs = groups[key100]
    clans = sorted({r["repo"] for r in d["tracks"]})
    pairs = []
    for repo in clans:
        sub = sum((Counter(r["per_repo"].get(repo, {})) for r in runs), Counter())
        pairs.append(
            [
                sub["metadata_abs_error"] - sub["history_abs_error"],
                sub["observations"],
                sub["history_correct"] - sub["metadata_correct"],
                sub["actual_high"],
            ]
        )
    x = np.asarray(pairs)
    s = x.sum(axis=0)
    # Average over order seeds implicitly as each family appears in all eight runs.
    rng = np.random.default_rng(8513)
    b = x[rng.integers(len(x), size=(10000, len(x)))].sum(axis=1)
    diff = dict(
        per_opportunity_mae_reduction_rows=s[0] / s[1],
        resampled_repository_95=np.quantile(b[:, 0] / b[:, 1], [0.025, 0.975]).tolist(),
        leave_one_family_out_range=[
            float(min((s[0] - x[:, 0]) / (s[1] - x[:, 1]))),
            float(max((s[0] - x[:, 0]) / (s[1] - x[:, 1]))),
        ],
        families_any_true_high=int((x[:, 3] > 0).sum()),
        families_any_prior=int((x[:, 1] > 0).sum()),
    )
    states = set()
    high = set()
    yes = set()
    possible = set()
    exposures = Counter()
    directions = defaultdict(set)
    family_possible = set()
    for c in paths():
        if (c["width"], c["reference"], c["rate"]) != key100:
            continue
        for obs in c["opportunities"]:
            k = key(obs)
            r = frozen["rows"][k]
            target = (r["origin"], r["target"])
            actual = score["rows"][k] >= 0.2 * N
            if r["length"] >= 0.2 * N:
                possible.add(target)
                family_possible.add(r["repo"])
                exposures["size"] += 1
            states.add(k)
            if actual:
                high.add(target)
            action = r["choices"]
            if action["metadata"] != action["history"]:
                yes.add(target)
                directions[
                    "history_correct"
                    if actual == action["history"]
                    else "metadata_correct"
                ].add(k)
    hardware_pairs = {(r["origin"], r["target"]) for r in roster["rows"]}
    old_pairs = set()
    from analysis.kv_overnight_screen import OUT as OLD

    for name in (
        "natural-executor-calibration",
        "natural-high-reuse",
        "natural-anchor-service",
        "natural-recurring-mode-target",
        "natural-calibrated-mode",
    ):
        for r in read(OLD / (name + "-design.json"))["rows"]:
            if "origin" in r and "target" in r:
                old_pairs.add((r["origin"], r["target"]))
    assert not old_pairs.intersection(hardware_pairs)
    primary = dict(
        unique_states=len(states),
        unique_threshold_high_pairs=len(high),
        unique_switch_pairs=len(yes),
        families_broad_enough=len(family_possible),
        unique_broad_enough_pairs=len(possible),
        size_possible_per_run=exposures["size"] / len(SEEDS),
        distinct_switch_states_correct={k: len(v) for k, v in directions.items()},
        hardware_pairs_with_previous_timings=len(old_pairs & hardware_pairs),
        **diff,
    )
    out = dict(scored=digest(OUT / "scored.json.gz"), cells=summary, primary=primary)
    atomic_json(OUT / "summary.json", out)
    for x in summary:
        if x["width"] == 4 and x["reference"] == PRIMARY:
            print(
                x["rate"],
                {
                    k: round(x["per_run"].get(k, 0), 2)
                    for k in (
                        "changed",
                        "prior",
                        "ordinary_4064",
                        "switch",
                        "history_only",
                        "metadata_only",
                        "actual_high",
                        "history_correct",
                        "metadata_correct",
                        "all_bootstrap",
                    )
                },
                x.get("mae_rows"),
            )
    print(primary)


if __name__ == "__main__":
    main()
