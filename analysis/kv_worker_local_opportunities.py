"""Reconstruct completed donor observations on the actual prior-policy worker."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_inputs import OUT, load
from analysis.kv_openhands_replay import make_turns, simulate
from analysis.kv_overnight_screen import fingerprint
from analysis.kv_sibling_opportunities import FULL, RESULT, SPEC, least_requests

PROTO = OUT / "worker-local-opportunity-protocol.md"
DEST = OUT / "worker-local-opportunities.json"
LIMIT = 12288
PANELS = (
    "rereads.json",
    "natural-ordered-frame.json",
    "openhands-matched-prefix-service-design.json",
    "openhands-cumulative-prefix-design.json",
    "openhands-stock-decode-repeat-design.json",
    "openhands-full-prefix-precision-design.json",
)


def run_group(group):
    streams, ixmap, tools = [], {}, {}
    for issue in group:
        runs = []
        for m, ids in load(issue):
            tools[m["record"]] = m["tools"]
            runs.append(
                (m["record"], make_turns(issue, m, ids, "append", ixmap, specs=SPEC))
            )
        streams.append((issue, runs))
    states, rows, totals = {}, [], defaultdict(Counter)

    def observe(run, t, pre, w, free, now, arms, ix):
        turn = t.e.prompt[1]
        tool = tools[run][turn]
        counts = totals[tool]
        counts["calls"] += 1
        span = t.units[0]
        if span is None:
            return
        unit, ctx, start = span
        states[ix] = dict(
            record=run,
            turn=turn,
            start=start,
            tokens=t.e.length,
            prefix=pre[w],
            worker=w,
            completed=max(free[w], now) + 140,
            unit=unit[1].hex(),
        )
        if max(pre) > start:
            return
        resident = []
        for bank in arms[0].workers:
            e = bank.get(unit)
            resident.append(
                e if e and e[1] is not None and len({ctx, e[0], e[1]}) == 3 else None
            )
        if any(resident):
            counts["any_ready"] += 1
        entry = resident[w]
        if not entry:
            return
        counts["chosen_ready"] += 1
        origin, last = states[entry[2]], states[entry[3]]
        assert (
            entry[2] < entry[3] < ix
            and 0 <= origin["completed"] <= last["completed"] <= now
        )
        assert (
            w == origin["worker"] == last["worker"]
            and origin["unit"] == last["unit"] == unit[1].hex()
        )
        assert 0 <= last["prefix"] <= last["start"] and start + 2048 <= t.e.length - 32
        eligible = (
            min(pre[w], last["prefix"]) > 0
            and max(origin["start"] + 2048, last["tokens"], t.e.length) <= LIMIT
        )
        if eligible:
            counts["fits_receiver"] += 1
        rows.append(
            dict(
                issue=t.e.task,
                repo=t.e.task.rsplit("-", 1)[0],
                tool=tool,
                rank=w,
                arrival=now,
                source_row=run,
                turn=turn,
                length=t.e.length,
                start=start,
                unit=unit[1].hex(),
                prefix=pre[w],
                both_prefixes=pre,
                gap_ms=max(0, free[1] - now) - max(0, free[0] - now),
                origin=origin,
                previous=last,
                receiver_eligible=eligible,
            )
        )

    simulate(streams, 2, observe=observe, specs=SPEC, placement=least_requests)
    return rows, dict(totals)


def main():
    full = read(FULL)
    banned = {
        r.get("tag", r.get("issue")) for f in PANELS for r in read(OUT / f)["rows"]
    }
    assert None not in banned
    tags = full["issues"]
    allrows = []
    counts = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rows, ct in pool.map(
            run_group, [tags[k : k + 4] for k in range(0, len(tags), 4)], chunksize=3
        ):
            allrows.extend(rows)
            for t, values in ct.items():
                counts[t].update(values)
    ref = next(
        r
        for r in read(RESULT)["rows"]
        if r["placement"] == "sglang_total_requests"
        and r["sibling_slots"] == 2
        and r["cohort"] == "all"
    )
    for t, c in counts.items():
        assert (c["calls"], c["any_ready"]) == (
            ref["tools"][t]["calls"],
            ref["tools"][t].get("ready", 0),
        )
    assert len(allrows) == sum(c["chosen_ready"] for c in counts.values())
    eligible = [
        r for r in allrows if r["receiver_eligible"] and r["issue"] not in banned
    ]
    allrepos = sorted(
        {r["repo"] for r in eligible},
        key=lambda r: fingerprint("worker-local-repo-part-v1", r),
    )
    split = {
        repo: ("development" if i % 2 == 0 else "confirmation")
        for i, repo in enumerate(allrepos)
    }
    for r in eligible:
        counts[r["tool"]]["eligible_new_arrivals"] += 1
    selected = []
    used = set()
    for tool in sorted(
        ("editor.undo_edit", "editor.view", "execute_bash"),
        key=lambda t: (counts[t]["eligible_new_arrivals"], t),
    ):
        groups = defaultdict(list)
        for r in sorted(
            eligible,
            key=lambda r: fingerprint(
                "worker-local-next-v1", r["issue"], r["source_row"], r["turn"]
            ),
        ):
            if r["tool"] == tool:
                groups[r["repo"]].append(r)
        n = 0
        for tier in zip_longest(*(groups[k] for k in allrepos)):
            for r in tier:
                if r is None or n >= 16 or r["issue"] in used:
                    continue
                used.add(r["issue"])
                selected.append(dict(**r, panel=split[r["repo"]]))
                n += 1
    assert len(selected) == len(used) and not (used & banned)
    keep(
        DEST,
        dict(
            protocol=digest(PROTO),
            source=digest(FULL),
            parent=digest(RESULT),
            excluded_panels={f: digest(OUT / f) for f in PANELS},
            counts={t: dict(c) for t, c in counts.items()},
            eligible_new_issues=len({r["issue"] for r in eligible}),
            eligible_repositories=allrepos,
            repository_split=split,
            eligible=eligible,
            selected=selected,
        ),
    )


def context_limits():
    """Explain which limits exclude prospective undo, read and shell requests."""
    tags = read(FULL)["issues"]
    banned = {
        r.get("tag", r.get("issue")) for f in PANELS for r in read(OUT / f)["rows"]
    }
    cells = defaultdict(Counter)
    issues = defaultdict(set)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rows, _ in pool.map(
            run_group, [tags[i : i + 4] for i in range(0, len(tags), 4)], chunksize=3
        ):
            for r in rows:
                c = cells[r["tool"]]
                c["chosen_ready"] += 1
                positive = min(r["prefix"], r["previous"]["prefix"]) > 0
                c["positive_prefix_both_requests"] += int(positive)
                if not positive or r["issue"] in banned:
                    continue
                needed = max(
                    r["length"], r["previous"]["tokens"], r["origin"]["start"] + 2048
                )
                for cap in (12288, 16384, 24576, 32768, 65536, 131072):
                    if needed <= cap:
                        c[str(cap)] += 1
                        issues[(r["tool"], cap)].add(r["issue"])
    previous = read(DEST)
    for tool, c in cells.items():
        assert c["12288"] == previous["counts"][tool].get("eligible_new_arrivals", 0)
    keep(
        OUT / "worker-local-context-limits.json",
        dict(
            source=digest(DEST),
            counts={tool: dict(c) for tool, c in cells.items()},
            unique_issues={
                tool: {
                    str(cap): len(issues[tool, cap])
                    for cap in (12288, 16384, 24576, 32768, 65536, 131072)
                }
                for tool in cells
            },
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-limits", action="store_true")
    if parser.parse_args().context_limits:
        context_limits()
    else:
        main()
