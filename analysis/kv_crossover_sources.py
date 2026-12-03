"""Freeze fresh SWE sources and prepare private local trace packets."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_sources import SOURCE as PREVIOUS
from analysis.kv_natural_tool_stream_inputs import parse
from analysis.kv_overnight_screen import fingerprint, PRIVATE

OUT = Path("results/kv/two_donor_crossover")
PROTO = OUT / "protocol.md"
SOURCE = OUT / "sources.json"
ROOT = PRIVATE / "two-donor-crossover"
STREAM = ROOT / "segments"


def sources():
    if SOURCE.exists():
        assert read(SOURCE)["protocol"] == digest(PROTO)
        return read(SOURCE)["rows"]
    prev = read(PREVIOUS)
    used = set(prev["excluded_segments"]) | {r["tag"] for r in prev["rows"]}
    rows = []
    for s in range(12):
        ref = next(r for r in prev["rows"] if r["shard"] == s)
        count = pq.ParquetFile(ref["path"]).metadata.num_rows // 256
        available = {f"{s:02}-{n:02}" for n in range(count)} - used
        chosen = sorted(
            available, key=lambda k: fingerprint("two-donor-crossover-source-v1", k)
        )[:2]
        assert len(chosen) == 2
        rows.extend(dict(ref, tag=t) for t in chosen)
    keep(
        SOURCE, dict(protocol=digest(PROTO), excluded_segments=sorted(used), rows=rows)
    )
    return rows


def extract(r):
    v = parse(
        r["shard"],
        int(r["tag"][3:]),
        Path(r["path"]),
        storage=STREAM,
        reports=OUT / "segments",
    )
    assert v["source"] == r["sha"]
    return v["arrivals"]


if __name__ == "__main__":
    jobs = sources()
    with ProcessPoolExecutor(max_workers=3) as pool:
        print("arrivals", sum(pool.map(extract, jobs)), flush=True)
