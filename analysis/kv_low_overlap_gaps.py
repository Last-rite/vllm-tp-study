"""Separate the effects of the queue gap and the local service choice on measured states."""

from collections import Counter
import numpy as np
from analysis.kv_cache_residency import digest
from analysis.kv_joint_finish import choose
from analysis.kv_joint_finish_breakpoints import breakpoint
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_low_overlap_screen import DECISIONS, OUT, LOADS


def examine(r):
    history = [d["hist"] if d else None for d in r["ds"]]
    gate = [(d["hist"] if d["trust"] else d["meta"]) if d else None for d in r["ds"]]
    gaps = [breakpoint(a) for a in (history, gate)]
    a, b = sorted(gaps)
    parity = r["ordinal"] % 2

    def acts(q):
        return [choose(q, v, parity) for v in (history, gate)]

    assert acts(r["gap"]) == [r["actions"]["history"], r["actions"]["gate"]]
    equal = acts(0.0)
    open_probes = [a - 1, b + 1] if a == b else [a - 1, (a + b) / 2, b + 1]
    edge_probes = [a, b]
    any_mode = any(acts(q)[0] % 2 != acts(q)[1] % 2 for q in open_probes)
    any_worker = b > a
    tie_only_worker = not any_worker and any(
        acts(q)[0] // 2 != acts(q)[1] // 2 for q in edge_probes
    )
    any_action = any(acts(q)[0] != acts(q)[1] for q in open_probes)
    assert any_action == (any_worker or any_mode)
    return dict(
        id=r["id"],
        load=r["load"],
        repo=r["repo"],
        target=r["target"],
        ordinal=r["ordinal"],
        tag=r["tag"],
        any_open_interval_change=any_action,
        any_worker_interval=any_worker,
        tie_only_worker=tie_only_worker,
        mode_can_differ=any_mode,
        equal_wait_actions=equal,
        either_predicts_benefit=any(
            d is not None and d > 0 for v in (history, gate) for d in v
        ),
        gap_ms=r["gap"],
        worker_breakpoints_ms=gaps,
        distance_from_gap_to_worker_interval_ms=max(0.0, a - r["gap"], r["gap"] - b)
        if any_worker
        else None,
    )


def main():
    rows = private_rows(DECISIONS)["rows"]
    measured = [r for r in rows if all(not d or "hist" in d for d in r["ds"])]
    rs = [examine(r) for r in measured]
    stats = {}
    for load in LOADS:
        sel = [x for x in rs if x["load"] == load]
        worker = [x for x in sel if x["any_worker_interval"]]
        ds = [x["distance_from_gap_to_worker_interval_ms"] for x in worker]
        c = Counter(
            k
            for x in sel
            for k in (
                "any_open_interval_change",
                "any_worker_interval",
                "tie_only_worker",
                "mode_can_differ",
                "either_predicts_benefit",
            )
            if x[k]
        )
        stats[str(load)] = dict(
            counts=dict(c),
            covered=len(sel),
            equal_wait_changed=sum(
                x["equal_wait_actions"][0] != x["equal_wait_actions"][1] for x in sel
            ),
            min_median_max_distance_to_worker_interval_ms=np.quantile(
                ds, [0, 0.5, 1]
            ).tolist()
            if ds
            else None,
            families_with_worker_interval=sorted({x["repo"] for x in worker}),
        )
    atomic_json(
        OUT / "gap-diagnostic.json",
        dict(
            locked=digest(DECISIONS),
            measured=len(rs),
            unmeasured=len(rows) - len(rs),
            loads=stats,
            rows=rs,
        ),
    )
    print(stats)


if __name__ == "__main__":
    main()
