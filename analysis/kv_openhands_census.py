"""Enumerate two-worker opportunities on the full trace, including prefix work and tool type."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_openhands_inputs import OUT, load, SOURCE
from analysis.kv_openhands_replay import SPECS, make_turns, simulate
from analysis.kv_overnight_screen import atomic_json


def summarize_group(job):
    issues, layout = job
    index = {}
    group = []
    labels = {}
    for issue in issues:
        runs = []
        for m, ids in load(issue):
            runs.append((m["record"], make_turns(issue, m, ids, layout, index)))
            labels[m["record"]] = m["tools"]
        group.append((issue, runs))
    arm = SPECS.index((2048, "first"))
    past = {}
    dual = []
    counts = defaultdict(Counter)
    ready = set()

    def observe(run, t, pre, rank, free, now, arms, ix):
        j = t.e.prompt[1]
        tool = labels[run][j]
        ct = counts[tool]
        ct["calls"] += 1
        finish = max(free[rank], now) + 140
        past[ix] = (run, j, rank, finish)
        span = t.units[arm]
        if span is None:
            return
        ct["candidate"] += 1
        u, ctx, start = span
        if max(pre) > start:
            return
        viable = []
        for w in arms[arm].workers:
            e = w.get(u)
            if e and e[1] is not None and len({ctx, e[0], e[1]}) == 3:
                a, b = e[2], e[3]
                assert a < b < ix and past[a][3] <= now and past[b][3] <= now
                viable.append((e[0], a, b))
        if viable:
            ct["ready"] += 1
            ready.add(t.e.task)
        if len(viable) == 2 and viable[0][0] != viable[1][0]:
            ct["dual"] += 1
            dual.append(
                dict(
                    issue=t.e.task,
                    tool=tool,
                    source_row=run,
                    turn=j,
                    N=t.e.length,
                    candidate_start=start,
                    unit=u[1].hex(),
                    worker_prefix=pre,
                    gap_ms=max(0, free[1] - now) - max(0, free[0] - now),
                    origin_and_prior_by_worker=[
                        [past[a][:2], past[b][:2]] for h, a, b in viable
                    ],
                )
            )

    main, fracs, ss = simulate(group, 2, observe=observe)
    assert (
        len(dual) == ss[arm][0]["dual"]
        and sum(c["ready"] for c in counts.values()) == ss[arm][0]["ready"]
    )
    return (
        main,
        fracs,
        counts,
        dual,
        sorted(ready),
        [(ct, sorted(p), sorted(d)) for ct, p, d in ss],
    )


def main():
    src = read(OUT / "full-source.json")
    sample = read(SOURCE)
    assert src["issues"][:128] == sample["issues"]
    cohorts = {"screen": sample["issues"], "extension": src["issues"][128:]}
    table = []
    for layout in ("append", "tail4k"):
        for name, tags in cohorts.items():
            main = Counter()
            fracs = []
            types = defaultdict(Counter)
            rows = []
            any_issues = set()
            size = [(Counter(), set(), set()) for _ in SPECS]
            groups = [(tags[i : i + 4], layout) for i in range(0, len(tags), 4)]
            with ProcessPoolExecutor(max_workers=3) as pool:
                for c, f, cs, ds, iss, rs in pool.map(summarize_group, groups):
                    main.update(c)
                    fracs.extend(f)
                    rows.extend(ds)
                    any_issues.update(iss)
                    for t, v in cs.items():
                        types[t].update(v)
                    for (a, p, d), (b, q, e) in zip(size, rs):
                        a.update(b)
                        p.update(q)
                        d.update(e)
            assert len(fracs) == main["arrivals"]
            if name == "screen":
                previous = next(
                    r
                    for r in read(OUT / "replay.json")["rows"]
                    if r["layout"] == layout
                    and r["issues_in_flight"] == 4
                    and r["attempt_slots_per_issue"] == 2
                    and not r["ignore_ordinary_for_sidecar"]
                )
                assert previous["counts"] == dict(main)
            table.append(
                dict(
                    cohort=name,
                    issues=len(tags),
                    layout=layout,
                    counts=dict(main),
                    median_prefix_fraction=float(np.median(fracs)),
                    tool_classes=types,
                    dual_rows=rows,
                    ready_issues=sorted(any_issues),
                    candidates={
                        f"{n}-{pos}": dict(
                            counts=dict(ct), ready_issues=len(p), dual_issues=len(d)
                        )
                        for (n, pos), (ct, p, d) in zip(SPECS, size)
                    },
                )
            )
            print(layout, name, main["arrivals"], len(rows), flush=True)
    for layout in ("append", "tail4k"):
        assert (
            sum(r["counts"]["arrivals"] for r in table if r["layout"] == layout)
            == src["selected_calls"]
        )
    atomic_json(
        OUT / "full-census.json",
        dict(
            source=digest(OUT / "full-source.json"),
            protocol=digest(OUT / "full-census-protocol.md"),
            rows=table,
        ),
    )


if __name__ == "__main__":
    main()
