"""Freeze real user inputs and replay two neutral worker caches before any timing."""

from array import array
import asyncio
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path
import json
import sys
import zipfile

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from analysis.kv_cache_residency import Event, PrefixCache, digest, read
from analysis.kv_four_arm_dynamo import choose
from analysis.kv_openhands_replay import blocks, key, Sidecar
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows
from analysis.kv_long_agent_external import keep

WORK = Path("../kv-four-arm-work/docqa")
PUB = Path("results/kv/docqa_scale")
SIZES = (2048, 512)
QA = "Answer the user's most recent message using the supplied document. If it does not contain enough information, say so. Keep the answer concise."


def sources():
    assert (
        digest(WORK / "doc2dial.zip")
        == "94499fa5259f69018d2458cb948552e7a05f424711a95a562bb9e816a515dc23"
    )
    assert (
        digest(WORK / "msmarco.parquet")
        == "28721adaa7767035faa26c647052db537ecc0675ccd85c6d3a559a157bb14f82"
    )
    with zipfile.ZipFile(WORK / "doc2dial.zip") as z:
        docs = json.loads(z.read("doc2dial_doc.json"))["doc_data"]
        ds = json.loads(z.read("doc2dial_dial_test.json"))["dial_data"]
    sessions = []
    for domain, guides in ds.items():
        for guide, conversations in guides.items():
            doc = docs[domain][guide]["doc_text"]
            for c in conversations:
                past, rows = [], []
                for turn in c["turns"]:
                    past.append(turn["role"].capitalize() + ": " + turn["utterance"])
                    if turn["role"] == "user":
                        rows.append(
                            (
                                c["dial_id"],
                                fingerprint(domain, guide),
                                turn["turn_id"],
                                "\n".join(past),
                                doc,
                            )
                        )
                sessions.append((fingerprint("docqa-session-v1", c["dial_id"]), rows))
    sessions.sort()
    docrows = []
    for i in range(0, len(sessions), 8):
        for group in zip_longest(*(a[1] for a in sessions[i : i + 8])):
            docrows.extend(a for a in group if a is not None)
    assert len(docrows) == 4219 and len(sessions) == 661
    data = pq.read_table(
        WORK / "msmarco.parquet", columns=["query_id", "query", "passages"]
    )
    candidates = {}
    for ix, row in enumerate(data.to_pylist()):
        texts = row["passages"]["passage_text"]
        if texts and texts[0].strip():
            qid = row["query_id"]
            candidates.setdefault(
                qid, (ix, (str(qid), fingerprint(texts[0]), 0, row["query"], texts[0]))
            )
    selected = sorted(candidates, key=lambda q: fingerprint("docqa-bing-v1", q))[:2048]
    assert len(selected) == 2048
    return [
        ("Doc2Dial", docrows),
        ("MSMARCO", [r for _, r in sorted(candidates[q] for q in selected)]),
    ]


def prepare(document_first=False):
    loc = WORK.parent / "tokenizer"
    tok = AutoTokenizer.from_pretrained(loc, local_files_only=True)
    enc = Tokenizer.from_file(str(loc / "tokenizer.json"))
    rows, neutral, counts = [], [], {}
    for name, data in sources():
        caches = [PrefixCache(32768), PrefixCache(32768)]
        banks = {n: Sidecar(n) for n in SIZES}
        index, placed = {}, [0, 0]
        for session, doc, turn, conversation, text in data:
            body = conversation + "\n\nReference document\n" + text
            if document_first:
                body = "Reference document\n" + text + "\n\n" + conversation
            quoted = tok.apply_chat_template(
                [dict(role="system", content=QA), dict(role="user", content=body)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            lo = quoted.index(body) + len(body) - len(text)
            if document_first:
                lo = quoted.index(body) + len("Reference document\n")
            item = enc.encode(quoted, add_special_tokens=False)
            ids = item.ids
            assert len(ids) <= 12288
            start = bisect_left([o[0] for o in item.offsets], lo)
            ix = len(rows)
            prompt = array("I", ids).tobytes()
            ev = Event(
                session, name, len(ids), blocks(prompt, index), ix, None, 0, True
            )
            pre = [16 * c.match(ev) for c in caches]
            rnd = int(fingerprint("docqa-neutral-v1", name, session, turn)[:8], 16) % 2
            w = rnd if placed[0] == placed[1] else int(placed[1] < placed[0])
            placed[w] += 1
            row = dict(
                i=ix,
                source=name,
                session=session,
                doc=doc,
                turn=turn,
                start=start,
                hash=key(prompt).hex(),
                length=len(ids),
                pre=pre,
                placement=w,
                sizes={},
            )
            for n, bank in banks.items():
                full = start + n + 32 <= len(ids) and item.offsets[start + n - 1][
                    1
                ] <= lo + len(text)
                span = (
                    (
                        (doc, key(prompt[start * 4 : (start + n) * 4])),
                        key(prompt[: start * 4]),
                        start,
                    )
                    if full
                    else None
                )
                options = []
                for worker in range(2):
                    held = bank.workers[worker].get(span[0]) if full else None
                    origin = prior = None
                    if held and held[0] != span[1] and pre[worker] <= start:
                        origin = held[2]
                        assert origin < ix and rows[origin]["placement"] == worker
                        if (
                            held[3] is not None
                            and len({held[0], held[1], span[1]}) == 3
                        ):
                            prior = held[3]
                            assert (
                                origin < prior < ix
                                and rows[prior]["placement"] == worker
                            )
                            assert (
                                rows[prior]["sizes"][str(n)]["workers"][worker][0]
                                == origin
                            )
                    options.append([origin, prior])
                row["sizes"][str(n)] = dict(eligible=bool(full), workers=options)
                ob = bank.inspect(span, pre, w, ix, session)
                bank.finish(ob, w)
            caches[w].dense_completion(ev)
            rows.append(row)
            neutral.append(ids)
        counts[name] = len(data)
    if document_first:
        original = read(PUB / "frame.json")["rows"]
        assert all(
            (r["doc"], r["session"], r["turn"], r["placement"])
            == (o["doc"], o["session"], o["turn"], o["placement"])
            for r, o in zip(rows, original, strict=True)
        )
        out = {}
        for label, records in [("document_first", rows), ("question_first", original)]:
            out[label] = {}
            for name, _ in counts.items():
                for n in SIZES:
                    subset = [
                        r
                        for r in records
                        if r["source"] == name and r["sizes"][str(n)]["eligible"]
                    ]
                    out[label][f"{name}/{n}"] = dict(
                        eligible=len(subset),
                        covered=sum(max(r["pre"]) >= r["start"] + n for r in subset),
                        available=sum(
                            any(o is not None for o, _ in r["sizes"][str(n)]["workers"])
                            for r in subset
                        ),
                    )
        keep(PUB / "layout.json", out)
        return
    atomic_json(WORK / "tokens.json.gz", neutral)
    keep(
        PUB / "frame.json",
        dict(rows=rows, counts=counts, tokens=digest(WORK / "tokens.json.gz")),
    )
    for name, count in counts.items():
        rs = [r for r in rows if r["source"] == name]
        print(name, count, "median", np.median([r["length"] for r in rs]), flush=True)
        for n in SIZES:
            v = [r["sizes"][str(n)] for r in rs]
            print(
                n,
                "eligible",
                sum(x["eligible"] for x in v),
                "prior observations needed",
                sum(x["workers"][r["placement"]][0] is not None for x, r in zip(v, rs)),
                "two histories",
                sum(all(p is not None for _, p in x["workers"]) for x in v),
                flush=True,
            )


def router_batch(batch):
    async def worker():
        out = []
        for i, ids, pre in batch:
            r = await choose(ids, pre)
            assert r["observed"] == pre and pre[r["worker"]] == max(pre)
            out.append((i, r["worker"]))
        return out

    return asyncio.run(worker())


def upstream():
    f = read(PUB / "frame.json")
    assert digest(WORK / "tokens.json.gz") == f["tokens"]
    if (PUB / "upstream.json").exists():
        assert read(PUB / "upstream.json")["frame"] == digest(PUB / "frame.json")
        return
    tokens = private_rows(WORK / "tokens.json.gz")
    jobs = [(r["i"], v, r["pre"]) for r, v in zip(f["rows"], tokens, strict=True)]
    batches = [jobs[i : i + 48] for i in range(0, len(jobs), 48)]
    draws = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for out in pool.map(router_batch, batches):
            draws.update(out)
    assert len(draws) == len(jobs)
    keep(
        PUB / "upstream.json",
        dict(
            frame=digest(PUB / "frame.json"),
            workers=[draws[i] for i in range(len(jobs))],
        ),
    )


if __name__ == "__main__":
    {"prepare": prepare, "dynamo": upstream, "layout": lambda: prepare(True)}[
        sys.argv[1]
    ]()
