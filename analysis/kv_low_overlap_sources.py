"""Select fresh trajectory segments and reproduce the original packet format locally."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq
from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_tool_stream_inputs import parse
from analysis.kv_overnight_screen import DIRS, OUT as OLD, PRIVATE, fingerprint
from analysis.kv_trust_inputs import SOURCES as EARLIER, PREVIOUS

OUT = Path("results/kv/low_overlap_opportunity")
STREAM = PRIVATE / "low-overlap-opportunity" / "segments"
SOURCE = OUT / "sources.json"
PROTOCOL = OUT / "protocol.md"


def roster():
    if SOURCE.exists():
        return read(SOURCE)["rows"]
    used = {
        p.stem.removeprefix("natural-tool-segment-")
        for p in OLD.glob("natural-tool-segment-*.json")
    }
    for manifest in [PREVIOUS / "natural-roster.json", EARLIER]:
        used.update(r["tag"] for r in read(manifest)["rows"])
    specs = read(OLD.parent / "chronological_history/shards.json")
    jobs = []
    for s in range(12):
        path = Path("..") / DIRS[s] / f"shard{s}.parquet"
        count = pq.ParquetFile(path).metadata.num_rows // 256
        opts = {f"{s:02}-{i:02}" for i in range(count)} - used
        chosen = sorted(
            opts, key=lambda t: fingerprint("low-overlap-new-stream-v1", t)
        )[:4]
        assert len(chosen) == 4
        jobs.extend(
            dict(shard=s, tag=t, path=str(path), sha=specs[s]["sha256"]) for t in chosen
        )
    keep(
        SOURCE,
        dict(protocol=digest(PROTOCOL), rows=jobs, excluded_segments=sorted(used)),
    )
    return jobs


def extract(job):
    s = job["shard"]
    tag = job["tag"]
    info = parse(
        s, int(tag[3:]), Path(job["path"]), storage=STREAM, reports=OUT / "segments"
    )
    assert info["source"] == job["sha"]
    return info["arrivals"]


if __name__ == "__main__":
    jobs = roster()
    with ProcessPoolExecutor(max_workers=3) as pool:
        n = sum(pool.map(extract, jobs))
    print("source segments", len(jobs), "arrivals", n, flush=True)
