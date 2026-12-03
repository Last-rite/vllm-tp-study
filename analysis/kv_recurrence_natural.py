"""Screen independent chronological traffic using the same service clock and worker-local rules."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from analysis.kv_cache_residency import Event, digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_tool_stream_inputs import parse
from analysis.kv_overnight_screen import (
    DIRS,
    OUT as OLD,
    atomic_json,
    fingerprint,
    private_rows,
)
from analysis.kv_recurrence_inputs import OUT, WORK, exclusions
from analysis.kv_recurrence_replay import Cluster, PRIMARY

ROSTER = OUT / "natural-roster.json"


def choose():
    if ROSTER.exists():
        return read(ROSTER)["rows"]
    parsed = {
        p.stem.removeprefix("natural-tool-segment-")
        for p in OLD.glob("natural-tool-segment-*.json")
    }
    geometry = {
        p.stem
        for folder in ["long-agent-replication", "long-agent"]
        for p in (OLD / folder).glob("*.json")
    }
    specs = read(OLD.parent / "chronological_history/shards.json")
    jobs = []
    for shard in range(12):
        path = Path("..") / DIRS[shard] / f"shard{shard}.parquet"
        count = pq.ParquetFile(path).metadata.num_rows // 256
        tags = [
            f"{shard:02}-{c:02}"
            for c in range(count)
            if f"{shard:02}-{c:02}" not in parsed
        ]
        tag = min(
            tags,
            key=lambda t: (
                t in geometry,
                fingerprint("recurrence-natural-confirm-v1", t),
            ),
        )
        jobs.append(
            dict(
                tag=tag,
                shard=shard,
                path=str(path),
                source=specs[shard]["sha256"],
                prior_geometry=tag in geometry,
            )
        )
    keep(ROSTER, dict(rows=jobs))
    return jobs


def run(args):
    job, banned, old_prompts = args
    s, tag = job["shard"], job["tag"]
    src = Path(job["path"])
    info = parse(
        s, int(tag[3:]), src, storage=WORK / "natural", reports=OUT / "natural-inputs"
    )
    assert info["source"] == job["source"]
    d = private_rows(WORK / "natural" / (tag + ".json.gz"))
    ix = d["orders"]["8"]
    rng = np.random.default_rng(10219 + s)
    gaps = rng.exponential(size=len(ix) - 1)
    clock = np.r_[0, np.cumsum(gaps * (100 * (len(ix) - 1) / gaps.sum()))]
    c = Cluster(PRIMARY)
    seen = defaultdict(set)
    counts = Counter()
    repos = set()
    units = set()
    for i, (row, arr) in enumerate(zip(ix, clock, strict=True)):
        name, n, blocks, h, unit, size = d["records"][row]
        repo = name.rsplit("-", 1)[0]
        e = Event(name, "natural", n, tuple(blocks), h, unit, size, False)
        v = c.dispatch(e, i, arr)
        counts["arrivals"] += 1
        counts["4096"] += n == 4096
        counts["excluded_repo"] += repo in banned
        counts["ordinary_prefix"] += v["prefix"] > 0
        counts["exact_4064_at_4096"] += n == 4096 and v["prefix"] >= 4064
        if unit is None:
            continue
        counts["tool_in_size_range"] += 1
        prev = seen[unit]
        changed = bool(prev and (h not in prev or len(prev) > 1))
        counts["seen_changed_tool"] += changed
        prev.add(h)
        counts["resident"] += v["resident"]
        counts["all_bootstrap"] += v["bootstrap"]
        if not v["prior"]:
            continue
        assert changed
        counts["causal_priors_all_lengths"] += 1
        o, p, _, k = v["prior"]
        if n != 4096:
            continue
        counts["causal_at_4096"] += 1
        if repo in banned or any(x in old_prompts for x in (o, p, h)):
            continue
        counts["heldout_causal_at_4096"] += 1
        if size - 32 < 0.2 * n:
            continue
        counts["heldout_and_possible_20pct"] += 1
        if v["best_prefix"] == 0:
            counts["no_ordinary_alternative"] += 1
        repos.add(repo)
        units.add(unit)
    out = dict(
        tag=tag,
        packet=info["private"],
        counts=dict(counts),
        repos=sorted(repos),
        units=sorted(units),
    )
    atomic_json(OUT / "natural" / f"{tag}.json", out)
    return out


def main():
    jobs = choose()
    print(
        "frozen natural segments",
        [(j["tag"], j["prior_geometry"]) for j in jobs],
        flush=True,
    )
    ban, old = exclusions()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, [(j, ban, old) for j in jobs]))
    total = sum((Counter(r["counts"]) for r in rows), Counter())
    output = dict(
        roster=digest(ROSTER),
        counts=dict(total),
        families=len(set().union(*(set(r["repos"]) for r in rows))),
        units=len(set().union(*(set(r["units"]) for r in rows))),
        segments=len(rows),
    )
    atomic_json(OUT / "natural.json", output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
