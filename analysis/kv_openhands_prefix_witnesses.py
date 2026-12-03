"""Find completed prompt witnesses for replayed exact-prefix hits on cumulative agent tasks."""

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_cumulative_prefix import SEAL, OUT, STAGE
from analysis.kv_openhands_inputs import load, SOURCE
from analysis.kv_openhands_replay import make_turns, simulate
from analysis.kv_recurrence_inputs import token_hash


def main():
    seal = read(SEAL)
    eligible = {
        (x["source_row"], x["turn"]): x for x in seal["roster"] if x["eligible"]
    }
    issues = {r["issue"] for r in eligible.values()}
    full = read(OUT / "full-source.json")["issues"]
    screen = read(SOURCE)["issues"]
    assert full[: len(screen)] == screen and len(screen) % 4 == 0
    witnesses = []
    for j in range(0, len(full), 4):
        tags = full[j : j + 4]
        if not issues.intersection(tags):
            continue
        index, raw, group = {}, {}, []
        for issue in tags:
            runs = []
            for m, ids in load(issue):
                src = m["record"]
                raw[src] = ids
                runs.append((src, make_turns(issue, m, ids, "append", index)))
            group.append((issue, runs))
        past = [[], []]

        def observe(run, t, pre, rank, free, now, arms, ix):
            turn = t.e.prompt[1]
            case = eligible.get((run, turn))
            if case:
                assert case["issue"] == t.e.task and case["target_length"] == t.e.length
                assert max(0, free[1] - now) - max(0, free[0] - now) == case["gap_ms"]
                assert pre == [w["prefix"] for w in case["workers"]]
                for w, p in enumerate(pre):
                    target = raw[run][:p]
                    possible = [
                        z
                        for z in past[w]
                        if z[0] <= now
                        and z[3] >= p
                        and np.array_equal(raw[z[1]][:p], target)
                    ]
                    assert possible
                    finish, source, old_turn, _, old_issue = max(possible)
                    witnesses.append(
                        dict(
                            id=case["id"],
                            issue=case["issue"],
                            worker=w,
                            prefix=p,
                            origin_witnesses=len(possible),
                            same_rollout_possible=any(z[1] == run for z in possible),
                            other_rollout_possible=any(z[1] != run for z in possible),
                            latest=dict(
                                issue=old_issue,
                                source_row=source,
                                turn=old_turn,
                                finished_before_arrival_ms=now - finish,
                            ),
                            prefix_sha256=token_hash(target),
                        )
                    )
            past[rank].append(
                (max(free[rank], now) + 140, run, turn, t.completion.length, t.e.task)
            )

        simulate(group, 2, observe=observe)
    assert len(witnesses) == len(eligible) * 2 and len(
        {(w["id"], w["worker"]) for w in witnesses}
    ) == len(witnesses)
    keep(
        OUT / (STAGE + "-witnesses.json"),
        dict(design=digest(SEAL), witnesses=witnesses),
    )


if __name__ == "__main__":
    main()
