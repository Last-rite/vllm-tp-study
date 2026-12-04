"""Count prefix-qualified arrivals whose origin, prior and target fit the actual checkpoint."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_worker_local_opportunities import DEST, FULL, OUT, PANELS, run_group


def main():
    tags = read(FULL)["issues"]
    banned = {
        r.get("tag", r.get("issue")) for f in PANELS for r in read(OUT / f)["rows"]
    }
    banned.update(r["issue"] for r in read(DEST)["selected"])
    rows = []
    n_seen = 0
    calls = Counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        groups = [tags[i : i + 4] for i in range(0, len(tags), 4)]
        for candidates, counts in pool.map(run_group, groups, chunksize=2):
            for tool, c in counts.items():
                calls[tool] += c["calls"]
            n_seen += len(candidates)
            for r in candidates:
                if (
                    r["issue"] in banned
                    or min(r["prefix"], r["previous"]["prefix"]) <= 0
                ):
                    continue
                rows.append(
                    dict(
                        issue=r["issue"],
                        repo=r["repo"],
                        tool=r["tool"],
                        turn=r["turn"],
                        source_row=r["source_row"],
                        needed=max(
                            r["length"],
                            r["previous"]["tokens"],
                            r["origin"]["start"] + 2048,
                        ),
                        decode_needed=max(
                            r["length"] + 3,
                            r["previous"]["tokens"] + 3,
                            r["origin"]["start"] + 2048,
                        ),
                    )
                )

    def summary(pool):
        return dict(
            arrivals=len(pool),
            issues=len({r["issue"] for r in pool}),
            repos=len({r["repo"] for r in pool}),
        )

    stats = {}
    for name, subset in (
        ("previous_65536", [r for r in rows if r["needed"] <= 65536]),
        ("native_40960", [r for r in rows if r["decode_needed"] <= 40960]),
        ("qualified_length_12288", [r for r in rows if r["decode_needed"] <= 12288]),
    ):
        stats[name] = {
            "all": summary(subset),
            **{
                tool: summary([r for r in subset if r["tool"] == tool])
                for tool in sorted({r["tool"] for r in rows})
            },
        }
    assert (
        stats["previous_65536"]["all"]["arrivals"] == 244
        and sum(calls.values()) == 114461
    )
    keep(
        Path("results/kv/four_arm/context-census.json"),
        dict(
            source=digest(FULL),
            earlier_panels={f: digest(OUT / f) for f in PANELS},
            earlier_transfer=digest(DEST),
            excluded_issues=len(banned),
            calls=sum(calls.values()),
            candidate_rows=n_seen,
            counts=stats,
            native_rows=[r for r in rows if r["decode_needed"] <= 40960],
        ),
    )
    print(stats, flush=True)


if __name__ == "__main__":
    main()
