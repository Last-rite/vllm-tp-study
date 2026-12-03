"""Build source-audited, inert model inputs from recorded OpenHands messages."""

from array import array
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import re
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from analysis.kv_cache_residency import digest
from analysis.kv_chronological_history import TOKENIZER
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import fingerprint

WORK = Path("../kv-openhands-work")
OUT = Path("results/kv/openhands_loops")
PROTO = OUT / "protocol.md"
SOURCE = OUT / "source.json"
HASHES = (
    "29d038b0c34eb0e50a19730f3cf3daa5a156c2d7e9c871c01b568acbab6aae07",
    "64a5d435b777a47e2544de1cc3bf61e5452bab1237fc43e70220e13f2f901516",
    "1e388384f0dbf65421b53ef37d4f92c10e1e458f597bf61326fa047b8e21b597",
)


def compact(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def nonnull(x):
    if isinstance(x, list):
        return [nonnull(v) for v in x]
    if isinstance(x, dict):
        return {k: nonnull(v) for k, v in x.items() if v is not None}
    return x


def tool_labels(messages):
    calls = {}
    latest = "no-tool"
    labels = []
    for m in messages:
        if m["role"] == "assistant":
            labels.append(latest)
            latest = "no-tool"
            for call in m.get("tool_calls") or []:
                f = call.get("function") or {}
                name = f.get("name") or "unknown"
                if name == "str_replace_editor":
                    try:
                        args = json.loads(f["arguments"])
                        op = args.get("command") if isinstance(args, dict) else None
                    except (KeyError, ValueError, TypeError):
                        op = None
                    name = "editor." + (
                        op
                        if op
                        in ("view", "str_replace", "create", "insert", "undo_edit")
                        else "other"
                    )
                calls[call.get("id")] = name
        elif m["role"] == "tool":
            latest = calls.get(m.get("tool_call_id"), m.get("name") or "unknown")
    return labels


def build(row, encode):
    tokens = array("I", encode("[tools]\n" + compact(nonnull(row["tools"])) + "\n"))
    turns = []
    recent = None
    system = len(tokens)
    for m in row["messages"]:
        role = m["role"]
        fields = {
            k: nonnull(v)
            for k, v in m.items()
            if v is not None and k not in ("content", "role")
        }
        # Stop exactly before generating assistant content or its tool call arguments.
        if role == "assistant":
            tokens.extend(encode("\n[assistant]\n"))
            start = len(tokens)
            tokens.extend(encode(m["content"] or ""))
            if fields:
                tokens.extend(encode("\n" + compact(fields)))
            turns.append((start, len(tokens), *(recent or (-1, -1))))
            recent = None
        else:
            header = "\n[" + role + "]" + (compact(fields) if fields else "") + "\n"
            tokens.extend(encode(header))
            start = len(tokens)
            tokens.extend(encode(m["content"] or ""))
            if role == "tool":
                recent = (start, len(tokens))
            if role == "system":
                system = len(tokens)
    return np.asarray(tokens, dtype="<u4"), turns, system


def load(issue):
    with np.load(WORK / "issues" / (issue + ".npz"), allow_pickle=False) as z:
        return [(m, z["r" + str(i)]) for i, m in enumerate(json.loads(str(z["meta"])))]


def prepare(full=False):
    paths = sorted(WORK.glob("*.parquet"))
    assert tuple(digest(p) for p in paths) == HASHES
    assert (
        digest(TOKENIZER)
        == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    )
    all_ids = [
        i
        for path in paths
        for i in pq.read_table(path, columns=["instance_id"]).column(0).to_pylist()
    ]
    selected = sorted(
        set(all_ids), key=lambda s: fingerprint("openhands-loop-issue-v1", s)
    )
    if not full:
        selected = selected[:128]
    assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", i) for i in selected)
    chosen = set(selected)
    tok = Tokenizer.from_file(str(TOKENIZER))

    @lru_cache(maxsize=8192)
    def encode(s):
        return array("I", tok.encode(s, add_special_tokens=False).ids)

    groups = defaultdict(list)
    allcalls = raw = record = 0
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(
            batch_size=16, columns=["instance_id", "run_id", "tools", "messages"]
        ):
            roles = pc.struct_field(pc.list_flatten(batch.column(3)), "role")
            allcalls += int(
                pc.sum(pc.cast(pc.equal(roles, "assistant"), pa.int64())).as_py() or 0
            )
            indices = [
                i
                for i, issue in enumerate(batch.column(0).to_pylist())
                if issue in chosen
            ]
            first = record
            record += batch.num_rows
            if not indices:
                continue
            for ix, row in zip(
                indices, batch.take(pa.array(indices)).to_pylist(), strict=True
            ):
                raw += 1
                ids, turns, system = build(row, encode)
                tag = sha256(ids.tobytes()).hexdigest()
                groups[row["instance_id"]].append(
                    (
                        dict(
                            id=tag,
                            record=first + ix,
                            run=row["run_id"],
                            turns=turns,
                            tools=tool_labels(row["messages"]),
                            system=system,
                        ),
                        ids,
                    )
                )
    target = WORK / "issues"
    target.mkdir(exist_ok=True)
    calls = kept = 0
    duplicate = 0
    ids_by_issue = {}
    for issue in selected:
        unique = {}
        for m, ids in groups[issue]:
            duplicate += int(m["id"] in unique)
            unique.setdefault(m["id"], (m, ids))
        pairs = sorted(unique.values(), key=lambda pair: pair[0]["record"])
        payload = {"r" + str(i): v for i, (m, v) in enumerate(pairs)}
        np.savez_compressed(
            target / (issue + ".npz"), meta=compact([m for m, v in pairs]), **payload
        )
        ids_by_issue[issue] = sorted(m["id"] for m, v in pairs)
        kept += len(pairs)
        calls += sum(len(m["turns"]) for m, v in pairs)
    data = dict(
        protocol=digest(PROTO),
        revision="baf3a4e4bff514d48ddc08a93a2ade5c126212c7",
        sources=dict(zip([p.name for p in paths], HASHES)),
        tokenizer=digest(TOKENIZER),
        total_trajectories=len(all_ids),
        total_issues=len(set(all_ids)),
        all_assistant_calls=allcalls,
        selected_raw=raw,
        identical_transcripts_removed=duplicate,
        selected_rollouts=kept,
        selected_calls=calls,
        selected_repositories=len({i.rsplit("-", 1)[0] for i in selected}),
        issues=selected,
        transcripts=ids_by_issue,
    )
    keep(OUT / "full-source.json" if full else SOURCE, data)
    print(
        {
            k: v
            for k, v in data.items()
            if k not in ("issues", "transcripts", "sources")
        },
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    prepare(p.parse_args().full)
