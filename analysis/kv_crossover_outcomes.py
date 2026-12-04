"""Compare two distinct verified routes and fresh on exactly the same focal request."""

from collections import Counter
import numpy as np
from analysis.kv_joint_finish import choose, LOCK as JOINT_LOCK
from analysis.kv_joint_finish_breakpoints import observed, cost_difference, banks
from analysis.kv_joint_finish_grid import GRIDLOCK
from analysis.kv_crossover_sources import OUT, PROTO
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint
from analysis.kv_cache_residency import digest


def cost_panel(r, bank, actions, gap, paired=True):
    assert len(r["ds"]) == 2 and r["ds"][0]["origin"] != r["ds"][1]["origin"]
    gains = observed(r, bank, paired_dense=paired)
    assert all(x is not None for x in gains)
    margins = [float(np.median(x)) for x in gains]
    best = choose(gap, margins, r["ordinal"] % 2)
    stats = {}
    for l, h in [
        ("metadata", "history"),
        ("fresh", "history"),
        ("fresh", "metadata"),
        ("fresh", "best"),
    ]:
        a = actions[l]
        b = best if h == "best" else actions[h]
        arr = cost_difference(a, b, gap, gains)
        stats[h + "_over_" + l] = float(np.median(arr))
    if "gate" in actions:
        stats["gate_over_history"] = float(
            np.median(cost_difference(actions["history"], actions["gate"], gap, gains))
        )
    cross = min(margins) < 0 < max(margins)
    winners = [i for i, x in enumerate(margins) if x > 0]
    return dict(
        gap_ms=gap,
        margins_ms=margins,
        range_ms=[[float(min(x)), float(max(x))] for x in gains],
        crossover=cross,
        consistent_crossover=cross and all(min(x) > 0 or max(x) < 0 for x in gains),
        actual_accepted=[
            bank[fingerprint(d["origin"], r["target"])]["n"]
            - bank[fingerprint(d["origin"], r["target"])]["failed"]["anchor"]
            for d in r["ds"]
        ],
        next_token_equal=[
            bank[fingerprint(d["origin"], r["target"])]["quality"]["anchor"]["same_top"]
            for d in r["ds"]
        ],
        actions=actions,
        hindsight=best,
        switched_worker=actions["history"] // 2 != actions["metadata"] // 2,
        verified_by={
            arm: (a // 2 in winners and a % 2 == 1) for arm, a in actions.items()
        },
        savings_ms=stats,
    )


def summarize(rows):
    c = Counter()
    s = Counter()
    families = {}
    for r in rows:
        v = r["comparison"]
        for k in ("crossover", "consistent_crossover", "switched_worker"):
            c[k] += int(v[k])
        a = v["actions"]
        c["changed_action"] += int(a["history"] != a["metadata"])
        c["any_faster_donor"] += int(max(v["margins_ms"]) > 0)
        if v["crossover"]:
            for arm, x in v["verified_by"].items():
                c[arm + "_picked_faster_verified"] += int(x)
        s.update(v["savings_ms"])
        fam = families.setdefault(r["repo"], Counter())
        fam.update(v["savings_ms"])
    return dict(
        targets=len(rows),
        families=len(families),
        counts=dict(c),
        sum_ms=dict(s),
        by_family={k: dict(v) for k, v in families.items()},
    )


def retrospective():
    bank = banks()
    data = private_rows(GRIDLOCK)["rows"] + [
        r for r in private_rows(JOINT_LOCK)["rows"] if r["panel"] == "controlled"
    ]
    result = []
    for r in data:
        if r["topology"] != "distinct" or any(
            fingerprint(d["origin"], r["target"]) not in bank for d in r["ds"]
        ):
            continue
        assert len(r["actual"]) == 3 and None not in r["actual"]
        a = dict(zip(("metadata", "history", "fresh"), r["actual"], strict=True))
        gap = r["waits"][1] - r["waits"][0]
        result.append(
            dict(
                id=r["id"],
                panel=r["panel"],
                repo=r["repo"],
                target=r["target"],
                comparison=cost_panel(r, bank, a, gap),
                common_fresh=cost_panel(r, bank, a, gap, False),
            )
        )
    parts = {
        k: summarize([x for x in result if x["panel"] == k])
        for k in ("natural", "controlled")
    }
    atomic_json(
        OUT / "retrospective.json",
        dict(
            protocol=digest(PROTO),
            old_choices=[digest(GRIDLOCK), digest(JOINT_LOCK)],
            groups=parts,
            rows=result,
        ),
    )
    for k, v in parts.items():
        print(k, v["targets"], v["counts"], v["sum_ms"])


if __name__ == "__main__":
    retrospective()
