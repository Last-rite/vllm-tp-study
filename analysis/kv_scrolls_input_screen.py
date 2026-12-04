"""Discover shorter document workloads while replaying the unchanged research router."""

from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
from statistics import median
import sys
import zipfile

import requests
import numpy as np
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from analysis.kv_cache_residency import digest, read, PrefixCache, Event
from analysis.kv_ide_policy_screen import screen_session
from analysis.kv_four_arm_pilot import ordinary_features
from analysis.kv_openhands_history_ablation import inputs
from analysis.kv_ide_screen import TOKENIZER
from analysis.kv_local_mode_transfer import LOCK, predict
from analysis.kv_openhands_replay import blocks, key
from analysis.kv_scale_frame import PILOT
from analysis.kv_trust_inputs import GATE

WORK = Path("../kv-four-arm-work/scrolls-screen")
OUT = Path("results/kv/scrolls_input_screen")
REV = "927b875150ac8f02262ddd3b078d33a9debc935b"
HASHES = {
    "quality": "3bb71203206d60db4da2af517ed29f433798a0fb34dbdeb95088cd61527c2cce",
    "contract_nli": "590e9b4698a51d14899d1a5b72b12ba10b37f0492fadd8b4c2159818c78f28c1",
}


def split_source(name, rec):
    text = rec["input"]
    if name == "quality":
        d = re.search(r"\n \(D\) ", text)
        assert d is not None
        separator = text.index("\n\n", d.end())
        doc_id = rec["id"].rsplit("_", 2)[0]
    else:
        separator = text.index("\n\n")
        doc_id = rec["id"].rsplit("_", 1)[0]
    start = separator + 2
    start += len(text[start:]) - len(text[start:].lstrip())
    return doc_id, start


def prepare(name, split="train"):
    assert split in ("train", "validation")
    WORK.mkdir(exist_ok=True)
    path = WORK / (name + ".zip")
    if not path.exists():
        url = f"https://huggingface.co/datasets/tau/scrolls/resolve/{REV}/{name}.zip"
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        path.write_bytes(r.content)
    assert digest(path) == HASHES[name]
    tpl = AutoTokenizer.from_pretrained(TOKENIZER.parent, local_files_only=True)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    marker = "INPUT_GOES_HERE"
    before, after = tpl.apply_chat_template(
        [dict(role="user", content=marker)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split(marker)
    rows = []
    docs = {}
    exclusions = []
    # A choice can contain a blank line. Use the common full-document suffix
    # for the same source article and verify it against every input verbatim.
    bodies = {}
    if name == "quality":
        with zipfile.ZipFile(path) as z, z.open(f"{name}/{split}.jsonl") as f:
            for line in f:
                src = json.loads(line)
                doc, s = split_source(name, src)
                candidate = src["input"][s:]
                if doc not in bodies or len(candidate) < len(bodies[doc]):
                    bodies[doc] = candidate
    with zipfile.ZipFile(path) as z, z.open(f"{name}/{split}.jsonl") as f:
        for line in f:
            src = json.loads(line)
            doc, s = split_source(name, src)
            txt = src["input"]
            if name == "quality":
                assert txt.endswith(bodies[doc])
                s = len(txt) - len(bodies[doc])
            sig = hashlib.sha256(txt[s:].encode()).hexdigest()
            assert docs.setdefault(doc, sig) == sig, doc
            variants = [
                (txt, s, len(txt)),
                (txt[s:] + "\n\n" + txt[:s].rstrip(), 0, len(txt[s:])),
            ]
            rendered = []
            for content, begin, end in variants:
                enc = tokenizer.encode(
                    before + content + after, add_special_tokens=False
                )
                off = enc.offsets
                pos = bisect_left(off, (len(before) + begin, -1))
                ids = array("I", enc.ids)
                for n in (512, 2048):
                    if begin and pos + n + 32 <= len(ids):
                        assert off[pos + n - 1][1] <= len(before) + end
                rendered.append((ids, pos, len(before) + end))
            if len(rendered[0][0]) > 12288:
                exclusions.append(src["id"])
            else:
                rows.append(
                    dict(
                        id=src["id"],
                        doc=doc,
                        original=rendered[0][:2],
                        reversed=rendered[1][:2],
                    )
                )
    return rows, exclusions, len(docs)


def order_rows(rows, interleave):
    if not interleave:
        return rows
    groups = defaultdict(list)
    for r in rows:
        groups[r["doc"]].append(r)
    streams = list(groups.values())
    return [
        r
        for i in range(0, len(streams), 8)
        for group in zip_longest(*streams[i : i + 8])
        for r in group
        if r is not None
    ]


def doc_first_control(rows, tag):
    caches = [PrefixCache(32768), PrefixCache(32768)]
    held = [0, 0]
    idx = {}
    counts = {n: Counter() for n in (512, 2048)}
    for seq, r in enumerate(rows):
        ids, start = r["reversed"]
        ev = Event(
            tag, "layout", len(ids), blocks(ids.tobytes(), idx), seq, None, 0, True
        )
        pre = [16 * c.match(ev) for c in caches]
        tie = key(f"ide-neutral/{tag}/{seq}".encode())[0] % 2
        w = (
            int(pre[1] > pre[0])
            if pre[0] != pre[1]
            else (tie if held[0] == held[1] else int(held[0] > held[1]))
        )
        for n in counts:
            # Use only rows whose unmodified source document actually contains the span.
            forward, fstart = r["original"]
            if fstart + n + 32 <= len(forward) and start + n + 32 <= len(ids):
                counts[n]["eligible"] += 1
                counts[n]["prefix_covers_block"] += max(pre) >= start + n
        caches[w].dense_completion(ev)
        held[w] += 1
    return counts


def history_bounds(rows, models, base):
    """For marginal decisions, test endpoints of the frozen linear feedback model.

    Endpoint values describe possible observations. They never enter the dispatch
    replay, and no endpoint is interpreted as the actual failed fraction.
    """
    splits = {}
    eligible = []
    margin = base["margin_ms"]

    def score(i, pre, local, joint, records):
        splits[i] = pre
        w = joint // 2
        if not joint % 2 or records[w] is None or records[w][1] is None:
            return
        origin, previous = records[w]
        assert origin < previous < i
        tokens, start = rows[i]["original"]
        orig, begin = rows[origin]["original"]
        old, prev_start = rows[previous]["original"]
        prev_p = splits[previous][w]
        x = inputs(
            512,
            dict(start=begin, tokens=orig[: begin + 512]),
            dict(start=prev_start, tokens=old, prefix=prev_p),
            dict(start=start, tokens=tokens),
            0.0,
        )["previous"]
        feat = np.r_[x, pre[w], len(tokens) - pre[w], prev_p, len(old) - prev_p]
        gap = np.dot(
            base["ordinary_beta"],
            np.subtract(
                ordinary_features(len(tokens), pre[1]),
                ordinary_features(len(tokens), pre[0]),
            ),
        )
        debt = max((-gap, gap)[w], 0.0)
        if not 0 < predict(models["text"], feat) - debt <= margin:
            return
        ends = [predict(models["feedback"], np.r_[feat, f]) - debt for f in (0.0, 1.0)]
        eligible.append(
            (rows[i]["doc"], bool(min(ends) <= -margin), bool(max(ends) <= -margin))
        )

    return score, eligible


def run(name):
    rows, excluded, doc_count = prepare(name)
    assert len(set(r["id"] for r in rows)) == len(rows)
    base = read(PILOT / "decisions.json")
    assert base["fits"] == digest(LOCK)
    models = read(LOCK)["models"]
    thresh = read(GATE)["threshold"]
    sizes = sorted(len(r["original"][0]) for r in rows)
    result = dict(
        dataset=name,
        source_revision=REV,
        source_sha256=HASHES[name],
        tokenizer=digest(TOKENIZER),
        fit_sha256=digest(LOCK),
        reference_sha256=digest(PILOT / "decisions.json"),
        margin_ms=base["margin_ms"],
        source_requests=len(rows) + len(excluded),
        excluded_ids=excluded,
        source_documents=doc_count,
        admitted_documents=len({r["doc"] for r in rows}),
        admitted_requests=len(rows),
        median_tokens=median(sizes),
        p90_tokens=sizes[(len(sizes) * 9 - 1) // 10],
        max_tokens=max(sizes),
        orders={},
    )
    for interleave in (False, True):
        mode = "eight_documents" if interleave else "release"
        ordered = order_rows(rows, interleave)
        seqs = [
            dict(
                sequence=i,
                tokens=r["original"][0],
                right_start=r["original"][1],
                file_key=r["doc"],
            )
            for i, r in enumerate(ordered)
        ]
        tag = "scrolls/" + name
        switches = []
        observe, bounds = history_bounds(ordered, models, base)
        counters = screen_session(
            seqs, tag, models["text"], base, thresh, True, switches, observe
        )
        assert len(bounds) == counters[512]["marginal_with_prior"]
        counts = doc_first_control(ordered, tag)
        parts = {}
        for n in (512, 2048):
            sw = [e for e in switches if e["span"] == n]
            ndocs = Counter(ordered[e["sequence"]]["doc"] for e in sw)
            lens = [len(seqs[e["sequence"]]["tokens"]) for e in sw]
            fits = [r for r in seqs if r["right_start"] + n + 32 <= len(r["tokens"])]
            changes = [
                dict(
                    request=ordered[e["sequence"]]["id"],
                    local=e["local"],
                    joint=e["joint"],
                    pre=e["pre"],
                    origins=[ordered[o[0]]["id"] if o else None for o in e["donors"]],
                )
                for e in sw
            ]
            parts[n] = dict(
                counts={k: int(v) for k, v in counters[n].items()},
                fits=len(fits),
                changed=len(sw),
                switch_documents=len(ndocs),
                largest_document_switches=max(ndocs.values(), default=0),
                ordinary_to_verify=sum(
                    not e["local"] % 2 and e["joint"] % 2 for e in sw
                ),
                verify_to_verify=sum(e["local"] % 2 and e["joint"] % 2 for e in sw),
                prefix_given_up=sum(
                    e["pre"][e["local"] // 2] > e["pre"][e["joint"] // 2] for e in sw
                ),
                median_prompt_changed=median(lens) if lens else None,
                median_block_fraction_changed=median(n / t for t in lens)
                if lens
                else None,
                doc_first=dict(counts[n]),
            )
            if n == 512:
                parts[n]["history_endpoint_diagnostic"] = dict(
                    docs_with_marginal_prior=len({doc for doc, _, _ in bounds}),
                    veto_possible=sum(possible for _, possible, _ in bounds),
                    varies_with_failed_fraction=sum(
                        possible and not always for _, possible, always in bounds
                    ),
                    veto_regardless_of_fraction=sum(always for _, _, always in bounds),
                )
            (OUT / f"{name}-{mode}-{n}-switches.json").write_text(
                json.dumps(changes, separators=(",", ":")) + "\n"
            )
        result["orders"][mode] = parts
        print(
            name,
            mode,
            [
                (
                    n,
                    parts[n]["changed"],
                    parts[n]["counts"].get("marginal_with_prior", 0),
                )
                for n in (512, 2048)
            ],
            flush=True,
        )
    (OUT / f"{name}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    run(sys.argv[1])
