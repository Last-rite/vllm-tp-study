"""Build the sealed 24,576-token device, memory, correctness and rate calibration panel (work item 1
of docs/KV_CROSS_DOMAIN_BENCHMARK.md) from development-split OpenHands issues only.

Population. SWE-Gym OpenHands trajectories (the three pinned shards), rendered exactly like
analysis/kv_scale_render.one_file (same normalize(), Qwen3 chat template with the recorded tool
schemas, thinking off, the same tool-output start rule) but with the limit raised from 12,288 to
24,576 tokens. Only issues in the development split are read: the lowest 20% of SHA-256 ranks of
`cross-domain-v1/openhands/<issue>` over the 2,438 issues of results/kv/openhands_loops/full-source.json.

Donors. A request is donor-eligible when its last tool output holds a 2,080-token window and another
prompt of the same issue, from a different recorded attempt, holds the identical 2,048 tokens at its
own tool-output start (a genuine sibling reread; nothing is manufactured). Worker 0 holds the exact
prefix shared with the previous turn of the same attempt; worker 1 holds the exact prefix shared with
the donor prompt (at most the span start) plus the donor.

Selection, fixed before any device result:
  * `longest`: the longest eligible request (ties: lowest calibration hash), the capacity check;
  * `band-k`: in each 4,096-token band up to 24,576, the eligible request with the lowest
    fingerprint("cross-domain-v1/calibration-24k", id), to fit wall seconds against length.

  python3 -m analysis.kv_calibration_24k build      # CPU; writes the panel and the private packet
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from bisect import bisect_left
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import atomic_json, fingerprint
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_long_agent_external import keep

LIMIT = 24576
SPAN, WINDOW, TAIL = 2048, 2080, 32
SHARDS = Path("../kv-openhands-work")
TOKENIZER_DIR = Path("../kv-four-arm-work/tokenizer")
WORK = Path("../kv-exec-work/calibration-24k")
OUT = Path("results/kv/cross_domain_calibration")
FULL = Path("results/kv/openhands_loops/full-source.json")
PLAN = Path("docs/KV_CROSS_DOMAIN_BENCHMARK.md")
SALT = "cross-domain-v1/calibration-24k"
HASHES = ("29d038b0c34eb0e50a19730f3cf3daa5a156c2d7e9c871c01b568acbab6aae07",
          "64a5d435b777a47e2544de1cc3bf61e5452bab1237fc43e70220e13f2f901516",
          "1e388384f0dbf65421b53ef37d4f92c10e1e458f597bf61326fa047b8e21b597")
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def development():
    issues = read(FULL)["issues"]
    assert len(issues) == 2438
    ranked = sorted(issues, key=lambda i: sha256(f"cross-domain-v1/openhands/{i}".encode()).digest())
    return set(ranked[: len(ranked) // 5])


def render_shard(job):
    """Every turn <= LIMIT of the development trajectories in one shard (same rules as kv_scale_render)."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from analysis.kv_scale_render import normalize

    path, base, dev = job
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    enc = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    table = pq.ParquetFile(path)
    rows = []
    for g in range(table.metadata.num_row_groups):
        chunk = table.read_row_group(g, columns=["instance_id", "tools", "messages"])
        for k in range(chunk.num_rows):
            record = base + k
            row = chunk.slice(k, 1).to_pylist()[0]
            if row["instance_id"] not in dev:
                continue
            msgs, schemas = normalize(row)
            steps = [j for j, m in enumerate(msgs) if m["role"] == "assistant"]
            certificate = None
            for turn, stop in enumerate(steps):
                past = msgs[:stop]
                text = tok.apply_chat_template(past, tools=schemas, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                if certificate and text.startswith(certificate):
                    break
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
                rows.append((row["instance_id"], record, turn, pos, np.asarray(ids, dtype="<u4")))
        base += chunk.num_rows
    return rows


def lcp(a, b):
    n = min(len(a), len(b))
    diff = np.flatnonzero(a[:n] != b[:n])
    return int(diff[0]) if diff.size else n


def build():
    import pyarrow.parquet as pq

    shards = sorted(SHARDS.glob("*.parquet"))
    assert tuple(map(digest, shards)) == HASHES
    assert digest(TOKENIZER_DIR / "tokenizer.json") == TOKENIZER_SHA
    dev = development()
    jobs, base = [], 0
    for p in shards:
        jobs.append((p, base, dev))
        base += pq.ParquetFile(p).metadata.num_rows
    assert base == 6055
    prompts = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rows in pool.map(render_shard, jobs):
            prompts.extend(rows)
    by_turn = {(rec, turn): ids for _, rec, turn, _, ids in prompts}
    spans = defaultdict(list)                                  # (issue, span hash) -> prompts
    for issue, rec, turn, pos, ids in prompts:
        if pos is not None:
            spans[issue, token_hash(ids[pos: pos + SPAN].tolist())].append((rec, turn, pos))
    eligible = []
    for issue, rec, turn, pos, ids in prompts:
        if pos is None:
            continue
        donors = [d for d in spans[issue, token_hash(ids[pos: pos + SPAN].tolist())] if d[0] != rec]
        if not donors:
            continue
        rid = f"{rec}/{turn}"
        drec, dturn, dpos = min(donors, key=lambda d: fingerprint(SALT, rid, d[0], d[1]))
        origin = by_turn[drec, dturn]
        prev = by_turn.get((rec, turn - 1))
        p0 = (lcp(ids, prev) if prev is not None else 0) // 16 * 16
        p1 = min(lcp(ids, origin), pos) // 16 * 16
        if p1 == 0 or p0 >= len(ids):
            continue
        eligible.append(dict(id=rid, issue=issue, record=rec, turn=turn, length=len(ids), start=pos,
                             prefixes=[p0, p1], donor=f"{drec}/{dturn}", donor_start=dpos,
                             key=fingerprint(SALT, rid)))
    assert eligible, "no donor-eligible development request"
    chosen = {}
    longest = min(eligible, key=lambda r: (-r["length"], r["key"]))
    chosen[longest["id"]] = "longest"
    for b in range(LIMIT // 4096):
        band = [r for r in eligible if b * 4096 < r["length"] <= (b + 1) * 4096 and r["id"] not in chosen]
        if band:
            chosen[min(band, key=lambda r: r["key"])["id"]] = f"band-{b + 1}"
    rows, cases = [], []
    for r in sorted(eligible, key=lambda r: (chosen.get(r["id"]) != "longest", r["length"])):
        if r["id"] not in chosen:
            continue
        ids = by_turn[r["record"], r["turn"]].tolist()
        drec, dturn = map(int, r["donor"].split("/"))
        origin = by_turn[drec, dturn].tolist()
        assert origin[r["donor_start"]: r["donor_start"] + SPAN] == ids[r["start"]: r["start"] + SPAN]
        rows.append(dict(id=r["id"], role=chosen[r["id"]], issue=r["issue"], length=r["length"],
                         start=r["start"], prefixes=r["prefixes"], donor=r["donor"],
                         target_hash=token_hash(ids), origin_hash=token_hash(origin)))
        cases.append(dict(id=r["id"], role=chosen[r["id"]], tokens=ids, start=r["start"], length=SPAN,
                          workers=[dict(prefix=r["prefixes"][0], origin=None),
                                   dict(prefix=r["prefixes"][1],
                                        origin=dict(tokens=origin, start=r["donor_start"]))]))
    OUT.mkdir(parents=True, exist_ok=True)
    panel = OUT / "panel.json"
    keep(panel, dict(protocol=digest(PLAN), limit=LIMIT, span=SPAN, salt=SALT,
                     development_issues=len(dev), rendered_prompts=len(prompts),
                     donor_eligible=len(eligible),
                     eligible_by_band={f"band-{b + 1}": sum(b * 4096 < r["length"] <= (b + 1) * 4096
                                                            for r in eligible) for b in range(6)},
                     rows=rows))
    from analysis.kv_selective_work import TAU
    atomic_json(WORK / "calibration.json.gz", dict(cases=cases, design=digest(panel), tau=TAU))
    print(f"{len(prompts)} development prompts, {len(eligible)} donor-eligible; sealed {len(rows)} cases:",
          ", ".join(f"{r['role']}={r['length']}" for r in rows))


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
