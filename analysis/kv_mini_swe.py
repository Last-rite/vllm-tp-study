"""Work item 4: mini-SWE-agent (SWE-bench Verified, 500 official GPT-4.1 trajectories) as an
independent single-attempt coding population, CPU stages. Protocol: docs/KV_MINI_SWE_PROTOCOL.md.

Requests: the recorded conversation before each assistant message (system prompt, task, earlier
commands and their original shell observations), Qwen3 template, thinking off, no tool schemas (the
agent issues bash blocks in text). A request is a 2,048-token candidate when its newest message is a
shell observation holding a 2,080-token window, located exactly as in the OpenHands renderer; the
512-token count is a separately labeled discovery statistic. With one attempt per issue, a donor
can only be an earlier observation of the same attempt that reappears later (a file reread or a
repeated command output) outside the exact prefix.

The replay is analysis.kv_openhands_fresh_cpu.replay unchanged, fed with these views and a neutral
request-count clock built like the OpenHands one (groups of four issues in instance-id order,
least-requests placement, 140-unit service), 32,768 exact-prefix tokens and 16 x 2,048 interior
entries per worker, Dynamo 1.6.0 native placement, frozen A*/A+/B/C scorers. History labels come
from OpenHands, so C stays unresolved wherever it would need a mini-SWE observation.

  python3 -m analysis.kv_mini_swe render            # views at 24,576 (12,288 view derived by flag)
  python3 -m analysis.kv_mini_swe clock
  python3 -m analysis.kv_mini_swe screen 12288|24576
"""
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import asyncio
import json
from pathlib import Path
import sys

import numpy as np

from analysis.kv_cache_residency import digest
from analysis.kv_overnight_screen import atomic_json, private_rows

SOURCE = Path("../cross-domain-inputs")
WORK = Path("../kv-four-arm-work/mini-swe")
PUB = Path("results/kv/mini_swe")
TOKENIZER_DIR = Path("../cross-domain-tokenizer")
LIMITS = (12288, 24576)
WINDOW, SHORT = 2080, 544


def files():
    from analysis.kv_cross_domain_frame import verified_mini
    return verified_mini(SOURCE)            # the pinned 500-file manifest


def render_one(job):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    record, path = job
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    enc = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    row = json.loads(Path(path).read_bytes())
    ms = [dict(role=m["role"], content=m["content"]) for m in row["messages"]]
    steps = [i for i, m in enumerate(ms) if m["role"] == "assistant"]
    arrays, meta, certificate = {}, {}, None
    stats = Counter()
    for turn, stop in enumerate(steps):
        past = ms[:stop]
        item = dict(issue=row["instance_id"], oversize=True, start=None, start512=None)
        meta[str(turn)] = item
        text = tok.apply_chat_template(past, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if certificate and text.startswith(certificate):
            continue
        encoded = enc.encode(text, add_special_tokens=False)
        ids = encoded.ids
        limit = LIMITS[-1]
        if len(ids) > limit:
            end = text.find("<|im_end|>", encoded.offsets[limit][1])
            if end >= 0:
                certificate = text[: end + len("<|im_end|>")]
            continue
        if turn > 0 and past[-1]["role"] == "user":
            content = past[-1]["content"]
            lo = text.rfind("<|im_start|>user\n" + content + "<|im_end|>")
            assert lo >= 0, (record, turn)
            lo += len("<|im_start|>user\n")
            offs = encoded.offsets
            start = bisect_left([o[0] for o in offs], lo)
            for name, width in (("start", WINDOW), ("start512", SHORT)):
                if start + width <= len(ids) and offs[start + width - 1][1] <= lo + len(content):
                    item[name] = start
        item["oversize"] = False
        item["tokens"] = len(ids)
        arrays[str(turn)] = np.asarray(ids, dtype="<u4")
    for limit in LIMITS:
        d = WORK / f"views-{limit}"
        sub = {t: dict(m, oversize=m["oversize"] or m["tokens"] > limit) for t, m in meta.items()}
        tmp = d / f"{record}.tmp"
        with tmp.open("wb") as f:
            np.savez_compressed(f, meta=np.asarray(json.dumps(sub)),
                                **{t: a for t, a in arrays.items() if not sub[t]["oversize"]})
        tmp.replace(d / f"{record}.npz")
    return record, row["instance_id"], meta


def render():
    paths = files()
    for limit in LIMITS:
        (WORK / f"views-{limit}").mkdir(parents=True, exist_ok=True)
    index = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for record, issue, meta in pool.map(render_one, list(enumerate(map(str, paths))), chunksize=4):
            index.append(dict(record=record, issue=issue, turns=len(meta),
                              tokens=[m.get("tokens") for m in meta.values()],
                              start=[m["start"] for m in meta.values()],
                              start512=[m["start512"] for m in meta.values()]))
    index.sort(key=lambda r: r["record"])
    atomic_json(WORK / "index.json", index)
    summary = dict(trajectories=len(index), assistant_turns=sum(r["turns"] for r in index))
    for limit in LIMITS:
        adm = [(r, t) for r in index for t, n in enumerate(r["tokens"]) if n is not None and n <= limit]
        summary[str(limit)] = dict(admitted=len(adm),
                                   candidates_2048=sum(index[r["record"]]["start"][t] is not None for r, t in adm),
                                   candidates_512_discovery=sum(index[r["record"]]["start512"][t] is not None
                                                                for r, t in adm))
    PUB.mkdir(parents=True, exist_ok=True)
    atomic_json(PUB / "inputs.json", dict(summary, index=digest(WORK / "index.json")))
    print(json.dumps(summary, indent=1))


def clock():
    from analysis.kv_cache_residency import Event
    from analysis.kv_openhands_replay import Turn, simulate
    from analysis.kv_sibling_opportunities import least_requests

    index = json.loads((WORK / "index.json").read_text())
    groups = []
    for g in range(0, len(index), 4):
        part = index[g: g + 4]
        streams = []
        for r in part:
            turns = []
            for j in range(r["turns"]):
                ev = Event(r["issue"], "clock", 1, (), (r["record"], j), None, 0, True)
                turns.append(Turn(ev, ev, (), 0, 0))
            streams.append((r["issue"], [(r["record"], turns)]))
        events = []

        def capture(record, t, pre, w, free, now, arms, ix):
            events.append(dict(record=record, turn=t.e.prompt[1], issue=t.e.task, w=w, t=now,
                               done=max(free[w], now) + 140, tool="shell"))

        simulate(streams, 2, observe=capture, specs=(), placement=least_requests)
        groups.append(events)
    assert sum(map(len, groups)) == sum(r["turns"] for r in index)
    atomic_json(WORK / "clock.json.gz", groups)
    print(len(groups), "groups,", sum(map(len, groups)), "arrivals")


def replay_group(job):
    import analysis.kv_openhands_fresh_cpu as cpu

    limit, job = job
    cpu.VIEWS = WORK / f"views-{limit}"
    real = cpu.read

    def read(path):
        data = real(path)
        return dict(data, rows=[]) if Path(path) == cpu.OLD / "snapshots.json" else data

    cpu.read = read
    return asyncio.run(cpu.replay(job))


def screen(limit):
    groups = private_rows(WORK / "clock.json.gz")
    totals, rows = {}, []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, res in enumerate(pool.map(replay_group, [(limit, (i, g, {})) for i, g in enumerate(groups)])):
            assert res["group"] == i and totals.keys().isdisjoint(res["totals"])
            totals.update(res["totals"])
            rows.extend(res["rows"])
    atomic_json(PUB / f"issue-denominators-{limit}.json", totals)
    atomic_json(PUB / f"donor-decisions-{limit}.json.gz", rows)
    from analysis.kv_openhands_fresh_cpu import chosen
    ch = [chosen(r) for r in rows]
    print(json.dumps(dict(limit=limit, arrivals=sum(v["arrivals"] for v in totals.values()),
                          admitted=sum(v.get("admitted", 0) for v in totals.values()),
                          donor_eligible=len(rows), issues_with_donor=len({r["issue"] for r in rows}),
                          A_plus_ne_B=sum(c["A_plus"] != c["B"] for c in ch),
                          B_ne_fallback=sum(c["B"] != c["fallback"] for c in ch),
                          C_unresolved=sum(c["C"] is None for c in ch)), indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"render": render, "clock": clock}.get(cmd, lambda: screen(int(sys.argv[2])))()
