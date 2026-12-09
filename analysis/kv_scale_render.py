"""Render native Qwen requests up to the receiver limit. Keep raw tokens outside Git."""

import json
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from analysis.kv_scale_frame import PUB, WORK
from analysis.kv_openhands_inputs import WORK as INPUT, HASHES, nonnull, TOKENIZER
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import private_rows
from harness.kv_four_arm_quality import identity


def normalize(row):
    msgs = nonnull(row["messages"])
    schemas = nonnull(row["tools"])
    for f in (t["function"] for t in schemas):
        if isinstance(f.get("parameters"), str):
            f["parameters"] = json.loads(f["parameters"])
    for m in msgs:
        if m.get("content") is None:
            m["content"] = ""
        for c in m.get("tool_calls", []):
            f = c["function"]
            if isinstance(f["arguments"], str):
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except ValueError:
                    pass  # retain the actual malformed prior call
    return msgs, schemas


def one_file(job, views=None, *, tokenizer_dir=None):
    path, base, wanted, targets = job
    views = WORK / "views" if views is None else views
    directory = WORK.parent / "tokenizer" if tokenizer_dir is None else tokenizer_dir
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    enc = Tokenizer.from_file(str(TOKENIZER if tokenizer_dir is None else directory / "tokenizer.json"))
    table = pq.ParquetFile(path)
    for g in range(table.metadata.num_row_groups):
        size = table.metadata.row_group(g).num_rows
        selected = [
            i
            for i in (range(base, base + size) if wanted is None else wanted)
            if base <= i < base + size and not (views / f"{i}.npz").exists()
        ]
        if selected:
            chunk = table.read_row_group(
                g, columns=["instance_id", "tools", "messages"]
            )
            for ix in selected:
                row = chunk.slice(ix - base, 1).to_pylist()[0]
                msgs, schemas = normalize(row)
                steps = [j for j, m in enumerate(msgs) if m["role"] == "assistant"]
                arrays = {}
                meta = {}
                certificate = None
                for turn in range(len(steps)) if wanted is None else sorted(wanted[ix]):
                    stop = steps[turn]
                    past = msgs[:stop]
                    text = tok.apply_chat_template(
                        past,
                        tools=schemas,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    item = dict(issue=row["instance_id"], oversize=True)
                    meta[str(turn)] = item
                    if certificate and text.startswith(certificate):
                        continue
                    encoded = enc.encode(text, add_special_tokens=False)
                    ids = encoded.ids
                    if len(ids) > 12288:
                        # The special end-of-message delimiter seals the BPE boundary.
                        end = text.find("<|im_end|>", encoded.offsets[12288][1])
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
                            if start + 2080 <= len(ids) and offsets[start + 2080 - 1][
                                1
                            ] <= lo + len(content):
                                pos = start
                    if (ix, turn) in targets:
                        gold = msgs[stop].get("tool_calls", [])
                        acts = [
                            [a["function"]["name"], a["function"]["arguments"]]
                            for a in gold
                        ]
                        item["gold"] = identity(acts) if acts else None
                        assert ids == tok.encode(text, add_special_tokens=False)
                    item.update(oversize=False, start=pos)
                    arrays[str(turn)] = np.asarray(ids, dtype="<u4")
                dest = views / f"{ix}.npz"
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, meta=np.asarray(json.dumps(meta)), **arrays)
                tmp.replace(dest)
        base += size
    return str(path)


def main():
    (WORK / "views").mkdir(exist_ok=True)
    clocks = private_rows(WORK / "clock.json.gz")
    wanted = defaultdict(set)
    for g in clocks:
        for e in g:
            wanted[e["record"]].add(e["turn"])
    targets = {(r["source_row"], r["turn"]) for r in read(PUB / "frame.json")["rows"]}
    files = sorted(INPUT.glob("*.parquet"))
    assert tuple(map(digest, files)) == HASHES
    jobs = []
    off = 0
    for p in files:
        end = off + pq.ParquetFile(p).metadata.num_rows
        jobs.append(
            (p, off, {r: v for r, v in wanted.items() if off <= r < end}, targets)
        )
        off = end
    with ProcessPoolExecutor(max_workers=3) as pool:
        for done in pool.map(one_file, jobs):
            print(done, flush=True)


if __name__ == "__main__":
    main()
