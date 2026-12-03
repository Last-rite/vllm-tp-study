"""Freeze new trajectory sources and fit a single context-based trust gate on earlier outcomes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import (
    PRIVATE,
    OUT as OLD,
    DIRS,
    private_rows,
    fingerprint,
)
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_tool_stream_inputs import parse
from analysis.kv_recurrence_inputs import DESIGN, PACKET, exclusions
from analysis.kv_recurrence_score import LOCK as DEV, OUT as PREVIOUS
from analysis.kv_joint_finish import LOCK as PREV_JOINT, FIT_MS, TRAIN

OUT = Path("results/kv/context_trust")
ROOT = PRIVATE / "context-trust"
STREAM = ROOT / "segments"
PROTO = OUT / "protocol.md"
SOURCES = OUT / "sources.json"
GATE = OUT / "gate.json"


def sources():
    if SOURCES.exists():
        return read(SOURCES)["rows"]
    used = {
        p.stem.removeprefix("natural-tool-segment-")
        for p in OLD.glob("natural-tool-segment-*.json")
    }
    used.update(j["tag"] for j in read(PREVIOUS / "natural-roster.json")["rows"])
    specs = read(OLD.parent / "chronological_history/shards.json")
    jobs = []
    for s in range(12):
        path = Path("..") / DIRS[s] / f"shard{s}.parquet"
        count = pq.ParquetFile(path).metadata.num_rows // 256
        tags = [f"{s:02}-{i:02}" for i in range(count)]
        selected = sorted(
            (t for t in tags if t not in used),
            key=lambda t: fingerprint("context-trust-source-v1", t),
        )[:2]
        assert len(selected) == 2
        jobs.extend(
            dict(tag=t, shard=s, path=str(path), sha=specs[s]["sha256"])
            for t in selected
        )
    keep(SOURCES, dict(protocol=digest(PROTO), rows=jobs))
    return jobs


def extract(job):
    info = parse(
        job["shard"],
        int(job["tag"][3:]),
        Path(job["path"]),
        storage=STREAM,
        reports=OUT / "segments",
    )
    assert info["source"] == job["sha"]
    return info["arrivals"]


def prepare():
    jobs = sources()
    with ProcessPoolExecutor(max_workers=3) as pool:
        total = sum(pool.map(extract, jobs))
    print("new natural segments", len(jobs), "arrivals", total, flush=True)


@lru_cache(maxsize=2048)
def grams(tokens):
    return frozenset(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))


def similarity(a, b):
    def preceding(v):
        return tuple(v["tokens"][max(0, v["start"] - 512) : v["start"]])

    x = grams(preceding(a))
    y = grams(preceding(b))
    return len(x & y) / len(x | y) if x and y else 0.0


def exclusions_full():
    repos, hashes = exclusions()
    units = set()
    current = read(OLD / "long-agent-cohort.json")
    ids = set(current["development"])
    units.update(r["unit"] for r in current["rows"] if r["id"] in ids)
    for t in read(DESIGN)["tracks"]:
        repos.add(t["repo"])
        hashes.update(t["ids"])
    for r in private_rows(PREV_JOINT)["rows"]:
        repos.add(r["repo"])
        hashes.add(r["target"])
        for d in r["ds"]:
            if d:
                hashes.update([d["origin"], d["last"]])
    for stem in [
        "natural-high-reuse-population",
        "natural-executor-calibration-design",
        "natural-high-reuse-design",
        *(n + "-design" for n in TRAIN),
    ]:
        for r in read(OLD / (stem + ".json"))["rows"]:
            repos.add(r["repo"])
            units.add(r["unit"])
            hashes.update([r["origin"], r["target"]])
    return repos, hashes, units


def fit():
    src = private_rows(DEV)["rows"]
    scored = PREVIOUS / "scored.json.gz"
    truth = private_rows(scored)["rows"]
    views = private_rows(PACKET)["views"]
    data = []
    for k, r in src.items():
        n = r["length"]
        if n < 820:
            continue
        s = similarity(views[r["last"]], views[r["target"]])
        errors = {
            a: abs(min(n, 4096 * r["predicted"][a]) - truth[k])
            for a in ("metadata", "history")
        }
        data.append((r["repo"], s, errors["metadata"], errors["history"]))
    counts = Counter(r[0] for r in data)
    w = np.array([1 / counts[r[0]] for r in data])
    w /= w.sum()
    vals = np.array([r[1:] for r in data])
    sim, m, h = vals.T
    indices = np.argsort(sim)
    quant = sim[indices[np.searchsorted(w[indices].cumsum(), [0.25, 0.5, 0.75])]]
    trials = [(float(np.dot(w, np.where(sim >= t, h, m))), float(t)) for t in quant]
    error, t = min(trials, key=lambda x: (x[0], -x[1]))
    keep(
        GATE,
        dict(
            protocol=digest(PROTO),
            examples=len(data),
            repositories=sorted(counts),
            development_choices=digest(DEV),
            development_targets=digest(scored),
            timing_fit=digest(FIT_MS),
            threshold=t,
            gate_mae=error,
            metadata_mae=float(w @ m),
            history_mae=float(w @ h),
            trials=[list(v) for v in trials],
        ),
    )
    print(
        "development",
        len(data),
        len(counts),
        "threshold",
        t,
        "errors",
        w @ m,
        w @ h,
        error,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("sources", "fit"))
    {"sources": prepare, "fit": fit}[p.parse_args().action]()
