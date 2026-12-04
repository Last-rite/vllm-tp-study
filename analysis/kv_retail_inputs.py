"""Work item 3 inputs: tau-bench Retail first-trial requests in native Qwen format, CPU only.

Source: sierra-research/tau-bench at 59a200c6d575d595120f1cb70fea53cef0632f6b (MIT license).
  * historical_trajectories/gpt-4o-retail.json (checked by kv_cross_domain_frame.FILES);
  * tool schemas from tau_bench/envs/retail/tools, read statically: each tool's get_info() returns
    a literal dict, parsed with ast.literal_eval in ALL_TOOLS order. No benchmark code is executed.

A request is the recorded conversation before one assistant message of the first trial of a task
(115 tasks, 1,598 requests), with the arriving assistant message and the reward withheld. A request
is a 512-token candidate when its newest message is a tool output whose rendered tokens hold the
512-token leading block plus a 32-token tail (544) inside the <tool_response> body, the same rule as
the OpenHands renderer with 512 in place of 2,048. Scope of a candidate block: `public` for catalog
tools (get_product_details, list_all_product_types), shareable across tasks; `task` for every other
tool (customer and order data), shareable only within its own task.

  python3 -m analysis.kv_retail_inputs schemas SRC_DIR   # SRC_DIR = extracted tau-bench archive
  python3 -m analysis.kv_retail_inputs render            # private token views + public census
"""
import ast
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from analysis.kv_cache_residency import digest
from analysis.kv_overnight_screen import atomic_json, fingerprint
from analysis.kv_recurrence_inputs import token_hash

SOURCE = Path("../cross-domain-inputs/gpt-4o-retail.json")
SOURCE_SHA = "df01707894836168ff0ec9616b0bf08f66c7e5afcf313e5fe4f7a2f5c2ec938b"
TOKENIZER_DIR = Path("../cross-domain-tokenizer")
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
PUB = Path("results/kv/retail")
SCHEMAS = PUB / "tool-schemas.json"
WORK = Path("../kv-four-arm-work/retail")
SPAN, TAIL = 512, 32
PUBLIC = {"get_product_details", "list_all_product_types"}
COMMIT = "59a200c6d575d595120f1cb70fea53cef0632f6b"


def schemas(src):
    tools = Path(src) / "tau_bench/envs/retail/tools"
    init = ast.parse((tools / "__init__.py").read_text())
    modules = {a.asname or a.name: n.module for n in init.body if isinstance(n, ast.ImportFrom) for a in n.names}
    order = next(n.value.elts for n in init.body if isinstance(n, ast.Assign) and n.targets[0].id == "ALL_TOOLS")
    out = []
    for cls in (e.id for e in order):
        tree = ast.parse((tools / f"{modules[cls]}.py").read_text())
        fn = next(f for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
                  for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "get_info")
        ret = next(s for s in fn.body if isinstance(s, ast.Return))
        out.append(ast.literal_eval(ret.value))
    PUB.mkdir(parents=True, exist_ok=True)
    atomic_json(SCHEMAS, dict(source=f"sierra-research/tau-bench@{COMMIT}", license="MIT", tools=out))
    print(len(out), "tool schemas:", ", ".join(t["function"]["name"] for t in out))


def normalize(traj):
    msgs = []
    for m in traj:
        m = {k: v for k, v in m.items() if v is not None}
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c["function"])
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except ValueError:
                    pass                                   # keep a malformed recorded call as text
                calls.append(dict(type="function", function=f))
            m["tool_calls"] = calls
        if m["role"] == "tool":
            m = dict(role="tool", content=m["content"])
        msgs.append(m)
    return msgs


def render():
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    assert digest(SOURCE) == SOURCE_SHA and digest(TOKENIZER_DIR / "tokenizer.json") == TOKENIZER_SHA
    tools = json.loads(SCHEMAS.read_text())["tools"]
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    enc = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    rows = [r for r in json.loads(SOURCE.read_text()) if r["trial"] == 0]
    assert len(rows) == len({r["task_id"] for r in rows}) == 115
    WORK.mkdir(parents=True, exist_ok=True)
    census, arrays = [], {}
    for r in sorted(rows, key=lambda r: r["task_id"]):           # release order
        task = r["task_id"]
        raw = r["traj"]
        msgs = normalize(raw)
        for stop, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            past = msgs[:stop]
            text = tok.apply_chat_template(past, tools=tools, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            encoded = enc.encode(text, add_special_tokens=False)
            ids = encoded.ids
            assert ids == tok.encode(text, add_special_tokens=False)
            rid = f"{task}/{stop}"
            row = dict(id=rid, task=task, message=stop, tokens=len(ids), start=None, tool=None,
                       scope=None, block=None)
            if past[-1]["role"] == "tool":
                name = raw[stop - 1]["name"]
                content = past[-1]["content"]
                marker = "\n<tool_response>\n"
                lo = text.rfind(marker + content + "\n</tool_response>")
                assert lo >= 0, rid
                lo += len(marker)
                offs = encoded.offsets
                start = bisect_left([o[0] for o in offs], lo)
                row.update(tool=name, scope="public" if name in PUBLIC else "task")
                if start + SPAN + TAIL <= len(ids) and offs[start + SPAN + TAIL - 1][1] <= lo + len(content):
                    row.update(start=start, block=token_hash(ids[start: start + SPAN]))
            census.append(row)
            arrays[rid] = np.asarray(ids, dtype="<u4")
    with (WORK / "views.npz").open("wb") as f:
        np.savez_compressed(f, **{k.replace("/", "_"): v for k, v in arrays.items()})
    assert len(census) == 1598
    # Input-only repeat count in release order: a candidate whose block appeared earlier in scope.
    seen = defaultdict(set)
    repeats = Counter()
    for c in census:
        if c["block"] is None:
            continue
        key = (c["block"],) if c["scope"] == "public" else (c["block"], c["task"])
        if seen[key] - {c["task"]} or (c["scope"] == "task" and seen[key]):
            repeats[c["tool"], "repeat"] += 1
        seen[key].add(c["task"])
        repeats[c["tool"], "candidate"] += 1
    atomic_json(WORK / "census.json", census)
    summary = dict(
        source=SOURCE_SHA, schemas=digest(SCHEMAS), tasks=115, requests=len(census),
        tool_outputs=sum(c["tool"] is not None for c in census),
        candidates=sum(c["block"] is not None for c in census),
        by_tool={t: dict(candidates=repeats[t, "candidate"], repeated_in_scope=repeats[t, "repeat"])
                 for t in sorted({t for t, _ in repeats})},
        tokens=dict(max=max(c["tokens"] for c in census),
                    median=float(np.median([c["tokens"] for c in census]))),
        census=digest(WORK / "census.json"),
    )
    atomic_json(PUB / "inputs.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"schemas": lambda: schemas(sys.argv[2]), "render": render}[sys.argv[1]]()
