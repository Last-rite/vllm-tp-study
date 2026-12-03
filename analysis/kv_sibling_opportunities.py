"""Count conditional and all-arrival opportunities as sibling concurrency and placement change."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import math

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_inputs import OUT, SOURCE, load
from analysis.kv_openhands_replay import make_turns, simulate

SPEC = ((2048, "first"),)
PROTO = OUT / "sibling-opportunities-protocol.md"
FULL = OUT / "full-source.json"
OLD = OUT / "full-census.json"
RESULT = OUT / "sibling-opportunities.json"


def least_requests(free, now):
    counts = [math.ceil(max(0, end - now) / 140) for end in free]
    return counts.index(min(counts))


def run_group(job):
    cohort, tags = job
    group, tools, index = [], {}, {}
    for tag in tags:
        runs = []
        for record, ids in load(tag):
            runs.append(
                (
                    record["record"],
                    make_turns(tag, record, ids, "append", index, specs=SPEC),
                )
            )
            tools[record["record"]] = record["tools"]
        group.append((tag, runs))

    results = []
    for placement, name in (
        (None, "prefix_wait"),
        (least_requests, "sglang_total_requests"),
    ):
        for fan in (1, 2, 4):
            counts = defaultdict(Counter)
            involved = defaultdict(set)

            def observe(run, t, prefix, rank, free, now, arms, ix):
                tool = tools[run][t.e.prompt[1]]
                c = counts[tool]
                c["calls"] += 1
                span = t.units[0]
                if span is None:
                    return
                unit, context, start = span
                if max(prefix) > start:
                    return
                donors = []
                for store in arms[0].workers:
                    e = store.get(unit)
                    if e and e[1] is not None and len({context, e[0], e[1]}) == 3:
                        donors.append(e[0])
                if donors:
                    c["ready"] += 1
                    involved["ready"].add(t.e.task)
                if len(set(donors)) != 2:
                    return
                c["dual"] += 1
                involved["dual"].add(t.e.task)
                waits = [max(0, f - now) for f in free]
                if abs(waits[1] - waits[0]) <= 20 and abs(prefix[1] - prefix[0]) <= 512:
                    c["close_dual"] += 1
                    involved["close_dual"].add(t.e.task)

            original, _, summary = simulate(
                group, fan, observe=observe, specs=SPEC, placement=placement
            )
            total = sum(counts.values(), Counter())
            assert total["calls"] == original["arrivals"]
            assert all(total[k] == summary[0][0][k] for k in ("ready", "dual"))
            results.append((cohort, name, fan, dict(counts), dict(involved)))
    return results


def census(jobs=3):
    tags = read(FULL)["issues"]
    boundary = len(read(SOURCE)["issues"])
    groups = [
        (key, group[i : i + 4])
        for key, group in (("screen", tags[:boundary]), ("extension", tags[boundary:]))
        for i in range(0, len(group), 4)
    ]
    tables, seen = (
        defaultdict(partial(defaultdict, Counter)),
        defaultdict(partial(defaultdict, set)),
    )
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for group in pool.map(run_group, groups, chunksize=2):
            for cohort, name, fan, tools, sets in group:
                for part in (cohort, "all"):
                    cell = part, name, fan
                    for t, c in tools.items():
                        tables[cell][t].update(c)
                    for k, ids in sets.items():
                        seen[cell][k].update(ids)
    rows = []
    for (cohort, name, fan), tools in sorted(tables.items()):
        cell = cohort, name, fan
        total = sum(tools.values(), Counter())
        if cohort == "all":
            assert total["calls"] == read(FULL)["all_assistant_calls"]
        if name == "prefix_wait" and fan == 2 and cohort != "all":
            ref = next(
                r
                for r in read(OLD)["rows"]
                if r["cohort"] == cohort and r["layout"] == "append"
            )
            assert total["calls"] == ref["counts"]["arrivals"]
            for k in ("ready", "dual"):
                assert total[k] == ref["candidates"]["2048-first"]["counts"][k]
            for tool, c in tools.items():
                assert all(
                    c[k] == ref["tool_classes"][tool].get(k, 0)
                    for k in ("calls", "ready", "dual")
                )
        rows.append(
            dict(
                cohort=cohort,
                placement=name,
                sibling_slots=fan,
                total=dict(total),
                tools={t: dict(c) for t, c in tools.items()},
                issues={k: len(v) for k, v in seen[cell].items()},
                repositories={
                    k: len({tag.rsplit("-", 1)[0] for tag in v})
                    for k, v in seen[cell].items()
                },
            )
        )
    keep(
        RESULT,
        dict(protocol=digest(PROTO), source=digest(FULL), old=digest(OLD), rows=rows),
    )


if __name__ == "__main__":
    census()
