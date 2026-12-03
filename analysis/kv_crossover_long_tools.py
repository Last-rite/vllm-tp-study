"""Size the natural two-donor opportunity when admitting tools beyond the original 2,048 limit."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from analysis.kv_cache_residency import Event, digest, rank, read
from analysis.kv_chronological_history import TOKENIZER, ROLES
from analysis.kv_crossover_measure import PROBE
from analysis.kv_crossover_screen import settings
from analysis.kv_crossover_sources import OUT, SOURCE, STREAM
from analysis.kv_joint_finish import options
from analysis.kv_long_agent_replication import get_chunks
from analysis.kv_low_overlap_screen import observed_clock
from analysis.kv_overnight_screen import private_rows, atomic_json
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_recurrence_replay import Cluster, PRIMARY


def extended_units(job, records):
    shard = job["shard"]
    chunk = int(job["tag"][3:])
    idx, raw = next(get_chunks(pq.ParquetFile(job["path"]), [chunk]))
    assert idx == chunk
    tokenizer = Tokenizer.from_file(str(TOKENIZER))

    @lru_cache(maxsize=128)
    def identity(text):
        ids = tokenizer.encode(
            "\n\n[" + ROLES.get("user", "user") + "]\n" + text, add_special_tokens=False
        ).ids
        return len(ids), token_hash(ids)

    i = 0
    for _, row in sorted(enumerate(raw), key=lambda t: rank(shard, chunk * 256 + t[0])):
        tr = row["trajectory"]
        if isinstance(tr, str):
            tr = json.loads(tr)
        for mi, m in enumerate(tr[1:], 1):
            text = (m["text"] or "").strip()
            if mi < 2 or m["role"] != "user" or not text:
                continue
            rec = records[i]
            i += 1
            assert rec[0] == row["instance_id"]
            if 2048 < rec[5] and rec[5] + 32 <= rec[1]:
                assert rec[4] is None
                n, h = identity(text)
                assert n == rec[5]
                rec[4] = h
    assert i == len(records)


def scan(job):
    tag = job["tag"]
    path = STREAM / (tag + ".json.gz")
    manifest = read(OUT / "segments" / ("natural-tool-segment-" + tag + ".json"))
    assert digest(path) == manifest["private"] and manifest["source"] == job["sha"]
    data = private_rows(path)
    order = data["orders"]["8"]
    rs = data["records"]
    extended_units(job, rs)
    recurring = defaultdict(set)
    for task, n, _, z, unit, size in rs:
        if unit and size > 2048 and n == 4096:
            recurring[task.rsplit("-", 1)[0], unit].add(z)
    banned, hashes, units, *_ = settings()
    gaps = np.random.default_rng(10219 + job["shard"]).exponential(size=len(order) - 1)
    clock = observed_clock(gaps / gaps.mean(), 70)
    cl = Cluster(PRIMARY)
    f = defaultdict(Counter)
    out = []
    for i, (j, arr) in enumerate(zip(order, clock, strict=True)):
        task, N, bs, z, u, size = rs[j]
        repo = task.rsplit("-", 1)[0]
        event = Event(task, "natural", N, tuple(bs), z, u, size, False)
        examine = N == 4096 and u and size - 32 >= 820
        if examine:
            ds, wait, pref, _ = options(cl, event, i, arr)
            origins = [w.generation.get(u) for w in cl.workers]
        cl.dispatch(event, i, arr)
        if not examine:
            continue
        name = (
            "original" if size <= 2048 else "2049-3072" if size <= 3072 else "3073-4064"
        )
        count = f[name]
        count["arrivals"] += 1
        if size > 2048 and len(recurring[repo, u]) > 1:
            count["same_tool_multiple_prompts_within_repo_segment"] += 1
        if max(pref):
            continue
        count["no_prefix"] += 1
        count["any_completed"] += int(any(ds))
        if not all(ds) or ds[0]["origin"] == ds[1]["origin"]:
            continue
        count["distinct_completed"] += 1
        if repo in banned:
            count["excluded_repo"] += 1
            continue
        if (
            u in units
            or z in hashes
            or any(h in hashes for d in ds for h in (d["last"], d["origin"]))
        ):
            continue
        valid = True
        for d, ix in zip(ds, origins, strict=True):
            assert ix < d["prior_ix"] < i
            for k, h in [(ix, d["origin"]), (d["prior_ix"], d["last"])]:
                rec = rs[order[k]]
                assert rec[3] == h and rec[4] == u
                valid &= rec[0].rsplit("-", 1)[0] == repo
        if valid:
            count["heldout"] += 1
            out.append(
                dict(
                    tag=tag,
                    ordinal=i,
                    repo=repo,
                    unit=u,
                    size=size,
                    bin=name,
                    target=z,
                    wait=wait,
                    donors=ds,
                )
            )
    return dict(tag=tag, counts=dict(f), n=len(order), rows=out)


def main():
    jobs = read(SOURCE)["rows"]
    with ProcessPoolExecutor(max_workers=3) as p:
        parts = list(p.map(scan, jobs))
    cohort = {r["repo"] for r in read(PROBE)["cases"]}
    rows = [r for s in parts for r in s.pop("rows")]
    stats = {}
    for name in ("original", "2049-3072", "3073-4064", "long_total"):
        bins = ("2049-3072", "3073-4064") if name == "long_total" else (name,)
        counts = sum(
            (Counter(s["counts"].get(b, {})) for s in parts for b in bins), Counter()
        )
        chosen = [r for r in rows if r["bin"] in bins]
        repos = {r["repo"] for r in chosen}
        for k in (
            "arrivals",
            "no_prefix",
            "any_completed",
            "distinct_completed",
            "heldout",
        ):
            counts.setdefault(k, 0)
        stats[name] = dict(
            counts,
            unique_targets=len({r["target"] for r in chosen}),
            families=len(repos),
            families_outside_current_panels=len(repos - cohort),
            arrivals_outside_current_panels=sum(
                r["repo"] not in cohort for r in chosen
            ),
        )
    atomic_json(
        OUT / "long-tool-feasibility.json",
        dict(
            source=digest(SOURCE),
            prior_design=digest(PROBE),
            arrivals=sum(s["n"] for s in parts),
            bins=stats,
            segments=parts,
            rows=rows,
        ),
    )
    print(stats)


if __name__ == "__main__":
    main()
