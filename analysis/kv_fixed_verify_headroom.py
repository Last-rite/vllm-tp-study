"""Retrospective comparison with the fastest fixed-verifier placement across both cards."""

from collections import Counter
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_history_ablation import interval
from analysis.kv_prior_crossover import SEAL, OUT, STAGE
from analysis.kv_prior_crossover_report import arr


def main():
    parent = OUT / (STAGE + "-results.json")
    primary = read(parent)
    assert primary["design"] == digest(SEAL)
    raw = read(OUT / (STAGE + "-raw.json"))
    rows = []
    for i, policy in enumerate(read(SEAL)["policies"]):
        route = raw["rows"][2 * i : 2 * i + 2]
        cost = [
            [
                policy["waits"][a // 2]
                + float(
                    np.mean([np.median(arr(route, a, rank)[h::2]) for rank in range(2)])
                )
                for a in range(4)
            ]
            for h in range(2)
        ]
        joint = policy["actions"]["joint"]
        text = policy["actions"]["context"]
        splits = []
        for fit, test in ((0, 1), (1, 0)):
            best_fixed = min((1, 3), key=lambda a: cost[fit][a])
            best_joint = min(range(4), key=lambda a: cost[fit][a])
            splits.append(
                dict(
                    fixed=best_fixed,
                    joint=best_joint,
                    deployed_over_best_fixed=cost[test][best_fixed] - cost[test][joint],
                    best_joint_over_text=cost[test][text] - cost[test][best_joint],
                    best_joint_over_deployed=cost[test][joint] - cost[test][best_joint],
                )
            )
        rows.append(dict(issue=policy["issue"], repo=policy["repo"], splits=splits))
    stats = {
        k: interval([float(np.mean([s[k] for s in r["splits"]])) for r in rows])
        for k in (
            "deployed_over_best_fixed",
            "best_joint_over_text",
            "best_joint_over_deployed",
        )
    }
    stable = Counter(
        k
        for r in rows
        for k in ("fixed", "joint")
        if r["splits"][0][k] == r["splits"][1][k]
    )
    keep(
        OUT / "fixed-verify-headroom.json",
        dict(
            parent=digest(parent), stats=stats, stable_winners=dict(stable), rows=rows
        ),
    )


if __name__ == "__main__":
    main()
