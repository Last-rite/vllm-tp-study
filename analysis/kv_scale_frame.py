"""Freeze a one-per-issue frame and reconstruct the neutral arrival clock, independent of GPU results."""

from pathlib import Path
from collections import defaultdict
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_inputs import load
from analysis.kv_openhands_replay import make_turns, simulate
from analysis.kv_overnight_screen import fingerprint, atomic_json
from analysis.kv_sibling_opportunities import SPEC, least_requests, FULL
from analysis.kv_local_mode_transfer import DEST

PUB = Path("results/kv/four_arm_scale")
WORK = Path("../kv-four-arm-work/scale")
PILOT = Path("results/kv/four_arm")


def main():
    src = PILOT / "context-census.json"
    grouped = defaultdict(list)
    for r in read(src)["native_rows"]:
        if r["decode_needed"] <= 12288:
            grouped[r["issue"]].append(r)
    chosen = [
        min(
            g,
            key=lambda r: fingerprint(
                "native-scale-issue-v1", r["source_row"], r["turn"]
            ),
        )
        for _, g in sorted(grouped.items())
    ]
    assert len(chosen) == 36 and not (
        {r["issue"] for r in chosen} & {r["issue"] for r in read(DEST)["selected"]}
    )
    seal = PUB / "frame.json"
    keep(
        seal,
        dict(
            previous=digest(src),
            selection="one issue, minimum native-scale-issue-v1 hash",
            parent_arrivals=sum(map(len, grouped.values())),
            rows=chosen,
        ),
    )
    targets = {(r["source_row"], r["turn"]) for r in chosen}
    assert len(targets) == len(chosen)
    tags = read(FULL)["issues"]
    frames = []
    for i in range(0, len(tags), 4):
        group = tags[i : i + 4]
        if not set(group) & grouped.keys():
            continue
        streams = []
        index = {}
        for issue in group:
            streams.append(
                (
                    issue,
                    [
                        (
                            m["record"],
                            make_turns(issue, m, ids, "append", index, specs=SPEC),
                        )
                        for m, ids in load(issue)
                    ],
                )
            )
        events = []

        def observe(run, t, pre, w, free, now, arms, ix):
            events.append(
                dict(
                    record=run,
                    turn=t.e.prompt[1],
                    issue=t.e.task,
                    w=w,
                    t=now,
                    done=max(free[w], now) + 140,
                )
            )

        simulate(streams, 2, observe=observe, specs=SPEC, placement=least_requests)
        last = max(
            j for j, e in enumerate(events) if (e["record"], e["turn"]) in targets
        )
        frames.append(events[: last + 1])
    atomic_json(WORK / "clock.json.gz", frames)
    print(
        len(frames),
        sum(map(len, frames)),
        len({e["record"] for g in frames for e in g}),
        flush=True,
    )


if __name__ == "__main__":
    main()
