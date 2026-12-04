"""Work item 2 of docs/KV_CROSS_DOMAIN_BENCHMARK.md: long OpenHands coding loops, CPU stages.

The 12,288-token replication reuses the frozen fresh-cohort decisions
(results/kv/openhands_fresh_cpu/donor-decisions.json.gz, rebuilt byte for byte by
analysis/kv_openhands_packet_rebuild.py). The 24,576-token extension changes one thing: the
admission limit of the renderer. The arrival clock, cache budgets (32,768 exact-prefix tokens,
16 x 2,048 interior entries per worker), donor index, Dynamo 1.6.0 native placement, frozen
A*/A+/B/C scorers and history labels are the 12,288 ones. Protocol:
docs/KV_OPENHANDS_LONG_PROTOCOL.md.

  python3 -m analysis.kv_openhands_long render     # all 6,055 trajectories at 24,576 (hours)
  python3 -m analysis.kv_openhands_long check      # 24,576 views equal the 12,288 views where both admit
  python3 -m analysis.kv_openhands_long screen     # donor replay at 24,576 (hours)
"""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
import asyncio
import json
from pathlib import Path
import sys

import numpy as np

from analysis.kv_cache_residency import digest
from analysis.kv_overnight_screen import atomic_json, private_rows

LIMIT = 24576
WORK = Path("../kv-four-arm-work/openhands-long")
VIEWS = WORK / "views"
PUB = Path("results/kv/openhands_long")
WINDOW = 2080


def render_file(job):
    """analysis.kv_scale_render.one_file with the admission limit as the only change."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from analysis.kv_scale_render import normalize
    from analysis.kv_scale_frame import WORK as SCALE
    from analysis.kv_openhands_inputs import TOKENIZER

    path, base = job
    tok = AutoTokenizer.from_pretrained(SCALE.parent / "tokenizer", local_files_only=True)
    enc = Tokenizer.from_file(str(TOKENIZER))
    table = pq.ParquetFile(path)
    for g in range(table.metadata.num_row_groups):
        size = table.metadata.row_group(g).num_rows
        todo = [i for i in range(base, base + size) if not (VIEWS / f"{i}.npz").exists()]
        if todo:
            chunk = table.read_row_group(g, columns=["instance_id", "tools", "messages"])
            for ix in todo:
                row = chunk.slice(ix - base, 1).to_pylist()[0]
                msgs, schemas = normalize(row)
                steps = [j for j, m in enumerate(msgs) if m["role"] == "assistant"]
                arrays, meta, certificate = {}, {}, None
                for turn, stop in enumerate(steps):
                    past = msgs[:stop]
                    text = tok.apply_chat_template(past, tools=schemas, tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
                    item = dict(issue=row["instance_id"], oversize=True)
                    meta[str(turn)] = item
                    if certificate and text.startswith(certificate):
                        continue
                    encoded = enc.encode(text, add_special_tokens=False)
                    ids = encoded.ids
                    if len(ids) > LIMIT:
                        end = text.find("<|im_end|>", encoded.offsets[LIMIT][1])
                        if end >= 0:
                            certificate = text[: end + len("<|im_end|>")]
                        continue
                    pos = None
                    if past and past[-1]["role"] == "tool":
                        content = past[-1]["content"]
                        marker = "\n<tool_response>\n"
                        lo = text.rfind(marker + content + "\n</tool_response>")
                        if lo >= 0:
                            lo += len(marker)
                            offsets = encoded.offsets
                            start = bisect_left([o[0] for o in offsets], lo)
                            if start + WINDOW <= len(ids) and offsets[start + WINDOW - 1][1] <= lo + len(content):
                                pos = start
                    item.update(oversize=False, start=pos)
                    arrays[str(turn)] = np.asarray(ids, dtype="<u4")
                dest = VIEWS / f"{ix}.npz"
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, meta=np.asarray(json.dumps(meta)), **arrays)
                tmp.replace(dest)
        base += size
    return str(path)


def render():
    import pyarrow.parquet as pq
    from analysis.kv_openhands_inputs import HASHES, WORK as INPUT

    VIEWS.mkdir(parents=True, exist_ok=True)
    paths = sorted(INPUT.glob("*.parquet"))
    assert tuple(map(digest, paths)) == HASHES
    jobs, base = [], 0
    for p in paths:
        jobs.append((p, base))
        base += pq.ParquetFile(p).metadata.num_rows
    assert base == 6055
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in pool.map(render_file, jobs):
            print(name, flush=True)
    assert len(list(VIEWS.glob("*.npz"))) == 6055


def check():
    """Where the 12,288 renderer admits a turn, the 24,576 one must produce identical tokens and start."""
    from analysis.kv_openhands_fresh_cpu import VIEWS as SHORT

    same = new = 0
    for i in range(6055):
        with np.load(SHORT / f"{i}.npz") as a, np.load(VIEWS / f"{i}.npz") as b:
            ma, mb = json.loads(str(a["meta"])), json.loads(str(b["meta"]))
            assert ma.keys() == mb.keys(), i
            for t, m in ma.items():
                if not m["oversize"]:
                    assert not mb[t]["oversize"] and mb[t]["start"] == m["start"], (i, t)
                    assert np.array_equal(a[t], b[t]), (i, t)
                    same += 1
                elif not mb[t]["oversize"]:
                    assert len(b[t]) > 12288, (i, t)
                    new += 1
    print(f"identical admitted turns {same}; newly admitted at 24,576: {new}")
    return same, new


def replay_group(job):
    """kv_openhands_fresh_cpu.replay on the 24,576 views. The 36 original focal controls were
    recorded at 12,288 (their cache states differ here), so they are not asserted; every native
    worker comes from the Dynamo 1.6.0 selector because no 24,576 draw was ever sealed."""
    import analysis.kv_openhands_fresh_cpu as cpu

    cpu.VIEWS = VIEWS
    real = cpu.read

    def read(path):
        data = real(path)
        if Path(path) == cpu.OLD / "snapshots.json":
            data = dict(data, rows=[])
        return data

    cpu.read = read
    return asyncio.run(cpu.replay(job))


def screen():
    import analysis.kv_openhands_fresh_cpu as cpu

    assert len(list(VIEWS.glob("*.npz"))) == 6055
    groups = private_rows(cpu.WORK / "clock.json.gz")
    totals, rows = {}, []
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [(i, g, {}) for i, g in enumerate(groups)]
        for i, result in enumerate(pool.map(replay_group, jobs, chunksize=2)):
            assert result["group"] == i and totals.keys().isdisjoint(result["totals"])
            totals.update(result["totals"])
            rows.extend(result["rows"])
            if (i + 1) % 50 == 0:
                print("completed groups", i + 1, flush=True)
    assert sum(v["arrivals"] for v in totals.values()) == 114461 and len(totals) == 2438
    PUB.mkdir(parents=True, exist_ok=True)
    atomic_json(PUB / "issue-denominators-24576.json", totals)
    atomic_json(PUB / "donor-decisions-24576.json.gz", rows)
    print("screened", len(rows), "donor-eligible arrivals at 24,576")


if __name__ == "__main__":
    {"render": render, "check": check, "screen": screen}[sys.argv[1]]()
