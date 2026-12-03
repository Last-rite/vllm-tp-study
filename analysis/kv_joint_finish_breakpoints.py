"""Price natural wait interventions and identify the interval of history-induced placement changes."""

from collections import Counter, defaultdict
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import OUT, GRID, LOCK, ROSTER_TIME
from analysis.kv_joint_finish_grid import GRIDLOCK, TARGET, TIME
from analysis.kv_joint_finish_lock import STAGE
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint


def breakpoint(xs):
    e = [max(0.0, x) if x is not None else 0.0 for x in xs]
    return e[1] - e[0]


def banks():
    bank = {}
    for design, stage in [(ROSTER_TIME, STAGE), (TARGET, TIME)]:
        seal = read(design)
        if not seal["rows"]:
            continue
        raw = read(OUT / (stage + "-raw.json"))
        assert raw["design"] == digest(design)
        for r, v in zip(seal["rows"], raw["rows"], strict=True):
            assert r["id"] == v["id"] and r["length"] == v["n"] and v["N"] == 4096
            assert all(
                len(y) == 8 and all(np.isfinite(y)) and min(y) > 0
                for y in v["timing"].values()
            )
            assert r["id"] not in bank
            bank[r["id"]] = v
    return bank


def observed(r, bank, *, paired_dense=False):
    pairs = [
        bank.get(fingerprint(d["origin"], r["target"])) if d else None for d in r["ds"]
    ]
    measured = [p for p in pairs if p]
    if not measured:
        return [None, None]
    dense = np.median([v["timing"]["dense"] for v in measured], axis=0)
    return [
        (np.asarray(p["timing"]["dense"]) if paired_dense else dense)
        - np.asarray(p["timing"]["anchor"])
        if p
        else None
        for p in pairs
    ]


def cost_difference(a, b, g, gains):
    # Positive means that the second action completes earlier.
    if a == b:
        return np.zeros(8)
    waits = (max(0.0, -g), max(0.0, g))
    x = gains[a // 2] if a % 2 else np.zeros(8)
    y = gains[b // 2] if b % 2 else np.zeros(8)
    if x is None or y is None:
        return None
    return waits[a // 2] - waits[b // 2] + y - x


def summarize(rows, bank, *, paired_dense=False):
    points = ["observed", *GRID]
    table = {}
    for i, g in enumerate(points):
        cs = Counter()
        comparisons = defaultdict(list)
        families = set()
        res = []
        for r in rows:
            gap = r["waits"][1] - r["waits"][0] if i == 0 else g
            a, b, f = r["actual"] if i == 0 else r["grid"][i - 1]
            if a != b:
                cs["different_actions"] += 1
            if a // 2 != b // 2:
                cs["worker_changes"] += 1
                families.add(r["repo"])
            gains = (
                observed(r, bank, paired_dense=paired_dense)
                if a != b or b != f or a != f
                else [None, None]
            )
            for key, l, h in [
                ("history_over_metadata", a, b),
                ("history_over_fresh", f, b),
                ("metadata_over_fresh", f, a),
            ]:
                v = cost_difference(l, h, gap, gains)
                if v is None:
                    cs[key + "_missing"] += 1
                    continue
                if l != h:
                    ms = float(np.median(v))
                    comparisons[key].append(ms)
                    if key == "history_over_metadata":
                        res.append(
                            dict(
                                id=r["id"],
                                repo=r["repo"],
                                scope=r["topology"],
                                actions=[a, b],
                                ms=ms,
                                min_repeat=float(min(v)),
                                max_repeat=float(max(v)),
                                target=r["target"],
                            )
                        )
        table[str(g)] = dict(
            counts=dict(cs),
            families=sorted(families),
            decision_changes=res,
            measured_sum_ms={
                k: float(sum(comparisons[k]))
                for k in (
                    "history_over_metadata",
                    "history_over_fresh",
                    "metadata_over_fresh",
                )
            },
        )
    return table


def main():
    bank = banks()
    nat = private_rows(GRIDLOCK)["rows"]
    controlled = [r for r in private_rows(LOCK)["rows"] if r["panel"] == "controlled"]
    select = []
    gaps = {}
    for name, rs in [("natural", nat), ("controlled", controlled)]:
        gaps[name] = summarize(rs, bank)
        for r in rs:
            if r["h"] is None:
                continue
            observed_arrays = observed(r, bank)
            if any(
                d and x is None for d, x in zip(r["ds"], observed_arrays, strict=True)
            ):
                continue
            m = breakpoint(r["m"])
            h = breakpoint(r["h"])
            thresholds = np.array(
                [
                    breakpoint(
                        [x[i] if x is not None else None for x in observed_arrays]
                    )
                    for i in range(8)
                ]
            )
            select.append(
                dict(
                    panel=name,
                    id=r["id"],
                    repo=r["repo"],
                    target=r["target"],
                    origins=[d["origin"] if d else None for d in r["ds"]],
                    metadata_ms=m,
                    history_ms=h,
                    observed_median_ms=float(np.median(thresholds)),
                    repeat_range=np.quantile(thresholds, [0, 1]).tolist(),
                    actual_wait_gap_ms=r["waits"][1] - r["waits"][0],
                )
            )
    atomic_json(
        OUT / "breakpoints.json",
        dict(
            full_grid=digest(GRIDLOCK),
            timing_design=digest(TARGET),
            sign="positive savings mean history or metadata beats the named comparator",
            panels=gaps,
            within_pair_dense_sensitivity={
                panel: {
                    g: v["measured_sum_ms"]
                    for g, v in summarize(rows, bank, paired_dense=True).items()
                }
                for panel, rows in [("natural", nat), ("controlled", controlled)]
            },
            breakpoints=select,
        ),
    )
    for p, tab in gaps.items():
        print(
            p,
            [
                (
                    g,
                    v["counts"].get("worker_changes", 0),
                    round(v["measured_sum_ms"]["history_over_metadata"], 2),
                    v["counts"].get("history_over_metadata_missing", 0),
                )
                for g, v in tab.items()
            ],
        )


if __name__ == "__main__":
    main()
