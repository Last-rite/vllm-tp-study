"""Replay actual prefix/sidecar residency and query the pinned upstream selector on idle snapshots."""

import asyncio
from collections import Counter
from pathlib import Path

from analysis.kv_cache_residency import read, digest
from analysis.kv_four_arm_dynamo import choose
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_inputs import load
from analysis.kv_openhands_replay import simulate, make_turns
from analysis.kv_sibling_opportunities import FULL, SPEC, least_requests

PUB = Path("results/kv/four_arm")


async def main():
    src = PUB / "context-census.json"
    targets = {(r["source_row"], r["turn"]): r for r in read(src)["native_rows"]}
    rows = []
    tags = read(FULL)["issues"]
    issues = {r["issue"] for r in targets.values()}
    for i in range(0, len(tags), 4):
        group = tags[i : i + 4]
        if issues.isdisjoint(group):
            continue
        index, streams, records = {}, [], {}
        for issue in group:
            seq = []
            for m, ids in load(issue):
                record = m["record"]
                seq.append(
                    (record, make_turns(issue, m, ids, "append", index, specs=SPEC))
                )
                records[record] = ids
            streams.append((issue, seq))
        snapshots = []

        def observe(record, t, pre, w, free, now, arms, ix):
            key = record, t.e.prompt[1]
            if key not in targets:
                return
            r = targets[key]
            unit, ctx, start = t.units[0]
            workers = []
            for j, bank in enumerate(arms[0].workers):
                e = bank.get(unit)
                eligible = bool(e and e[0] != ctx and pre[j] <= start)
                history = bool(
                    eligible and e[1] is not None and len({ctx, e[0], e[1]}) == 3
                )
                workers.append(
                    dict(prefix=int(pre[j]), donor=eligible, history=history)
                )
            assert t.e.task == r["issue"] and workers[w]["history"]
            snapshots.append(
                dict(
                    source_row=record,
                    turn=key[1],
                    issue=r["issue"],
                    tool=r["tool"],
                    length=t.e.length,
                    workers=workers,
                    reference_worker=w,
                )
            )

        simulate(streams, 2, observe=observe, specs=SPEC, placement=least_requests)
        for s in snapshots:
            pre = [w["prefix"] for w in s["workers"]]
            native = await choose(records[s["source_row"]][: s["length"]].tolist(), pre)
            assert native["observed"] == pre and pre[native["worker"]] == max(pre)
            # At equal idle load and equal overlap upstream breaks ties stochastically.
            # Persist the exact best set and analyze its bounds rather than one random draw.
            s["dynamo_best"] = [j for j in (0, 1) if pre[j] == max(pre)]
            rows.append(s)
    assert len(rows) == len(targets)
    rows.sort(key=lambda r: (r["source_row"], r["turn"]))

    def stats(group):
        c = Counter()
        for r in group:
            c["arrivals"] += 1
            c["prefix_ties"] += len(r["dynamo_best"]) == 2
            for key in ("donor", "history"):
                avail = [w[key] for w in r["workers"]]
                options = [avail[j] for j in r["dynamo_best"]]
                c[key + "_both_workers"] += all(avail)
                c[key + "_miss_all_ties"] += not any(options)
                c[key + "_miss_some_ties"] += not all(options)
            c["issues"] = len({r["issue"] for r in group})
        return dict(c)

    totals = {
        t: stats([r for r in rows if r["tool"] == t])
        for t in sorted({r["tool"] for r in rows})
    }
    keep(
        PUB / "idle-placement-coverage.json",
        dict(
            census=digest(src),
            selector=read(PUB / "decisions.json")["wheel"],
            all=stats(rows),
            by_tool=totals,
            rows=rows,
        ),
    )
    print(stats(rows), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
