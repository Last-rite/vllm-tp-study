"""Bound what any physically possible historical count could change on natural arrivals."""

import numpy as np
from analysis.kv_cache_residency import Event, digest, read
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_recurrence_inputs import OUT, WORK, exclusions
from analysis.kv_recurrence_natural import ROSTER
from analysis.kv_recurrence_replay import Cluster, PRIMARY
from analysis.kv_recurrence_score import CAL, FIT, predictions


def main():
    ban, old = exclusions()
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    assert all(
        np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0) for x, y in cal.values()
    )
    rows = []
    for job in read(ROSTER)["rows"]:
        tag = job["tag"]
        d = private_rows(WORK / "natural" / (tag + ".json.gz"))
        order = d["orders"]["8"]
        rng = np.random.default_rng(10219 + job["shard"])
        gaps = rng.exponential(size=len(order) - 1)
        clock = np.r_[0, np.cumsum(gaps * (100 * (len(order) - 1) / gaps.sum()))]
        cluster = Cluster(PRIMARY)
        cache = {}
        for i, (j, arr) in enumerate(zip(order, clock, strict=True)):
            task, n, blocks, target, unit, size = d["records"][j]
            repo = task.rsplit("-", 1)[0]
            event = Event(task, "natural", n, tuple(blocks), target, unit, size, False)
            res = cluster.dispatch(event, i, arr)
            if n != 4096 or not res["prior"] or size - 32 < 0.2 * n or repo in ban:
                continue
            o, p, _, _ = res["prior"]
            if old.intersection((o, p, target)):
                continue
            key = (o, p, target)
            count = size - 32
            if key not in cache:
                vals = [
                    predictions(
                        {"size": size}, o, p, target, s, d["views"], models, cal
                    )
                    for s in (0, count // 2, count)
                ]
                assert vals[0]["metadata"] == vals[1]["metadata"] == vals[2]["metadata"]
                bounds = sorted([vals[0]["history"], vals[-1]["history"]])
                assert bounds[0] - 1e-12 <= vals[1]["history"] <= bounds[1] + 1e-12
                cache[key] = (vals[0]["metadata"], bounds)
            m, (lo, hi) = cache[key]
            metadata = m >= 0.2
            rows.append(
                dict(
                    tag=tag,
                    repo=repo,
                    ordinal=i,
                    target=target,
                    origin=o,
                    previous=p,
                    size=size,
                    metadata=m,
                    lower=lo,
                    upper=hi,
                    ordinary=res["best_prefix"],
                    history_can_change_mode=lo < 0.2 <= hi,
                    possible_disagreement=(metadata and lo < 0.2)
                    or (not metadata and hi >= 0.2),
                )
            )
    natural = read(OUT / "natural.json")
    assert len(rows) == natural["counts"]["heldout_and_possible_20pct"]
    eligible = [r for r in rows if not r["ordinary"]]

    def stats(rs):
        a = [r for r in rs if r["history_can_change_mode"]]
        b = [r for r in rs if r["possible_disagreement"]]
        return dict(
            appearances=len(rs),
            history_can_change_mode=len(a),
            possible_disagreement=len(b),
            families_history_can_change=len({r["repo"] for r in a}),
            families_possible_disagreement=len({r["repo"] for r in b}),
            metadata_reuse=sum(r["metadata"] >= 0.2 for r in rs),
            possible_disagreement_pairs=len({(r["origin"], r["target"]) for r in b}),
        )

    out = dict(
        source=digest(OUT / "natural.json"),
        models=digest(FIT),
        calibration=digest(CAL),
        all=stats(rows),
        no_ordinary=stats(eligible),
    )
    atomic_json(OUT / "natural-bound-rows.json.gz", rows)
    out["rows_sha256"] = digest(OUT / "natural-bound-rows.json.gz")
    atomic_json(OUT / "natural-bounds.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
