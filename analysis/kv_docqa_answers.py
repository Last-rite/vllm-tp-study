"""Budgeted, paired next-answer check on frozen historical vetoes."""

import json
import re
import sys
import zipfile
from collections import Counter
from statistics import mean
from tokenizers import Tokenizer
from analysis.kv_docqa_inputs import PUB, WORK
from analysis.kv_cache_residency import read, digest
from analysis.kv_docqa_run import make
from analysis.kv_overnight_screen import fingerprint
from analysis.kv_long_agent_external import keep


def prepare():
    used = sum(read(PUB / (k + "-cost.json"))["su"] for k in ("past", "service"))
    minutes = min(3, int(((20 - used) * 36 - 2) // 60))
    if minutes < 2:
        print(
            "Insufficient remaining reservation for prespecified answer control",
            flush=True,
        )
        return
    pool = [
        t
        for t in read(PUB / "execution.json")["tasks"]
        if t["choices"]["B"] != t["choices"]["C"]
    ]
    take = 48 if minutes == 3 else 24
    seq = sorted(
        pool, key=lambda t: fingerprint("docqa-answer-check-v1", t["i"], t["n"])
    )[:take]
    tasks = [
        dict(
            **{k: t[k] for k in ("i", "n", "pre", "orig")},
            choices={a: t["choices"][a] for a in ("B", "C")},
        )
        for t in seq
    ]
    f = PUB / "answers-panel.json"
    keep(
        f,
        dict(
            pool=len(pool),
            seconds=minutes * 60,
            tasks=tasks,
            decisions=digest(PUB / "decisions.json"),
        ),
    )
    make("answer", tasks, f)
    print("answer samples", len(tasks), "seconds", minutes * 60, flush=True)


def f1(a, b):
    def terms(text):
        return re.findall(r"\w+", text.casefold())

    x, y = terms(a), terms(b)
    if not x or not y:
        return float(x == y)
    return 2 * sum((Counter(x) & Counter(y)).values()) / (len(x) + len(y))


def report():
    panel = read(PUB / "answers-panel.json")
    frame = read(PUB / "frame.json")["rows"]
    with zipfile.ZipFile(WORK / "doc2dial.zip") as f:
        raw = json.loads(f.read("doc2dial_dial_test.json"))["dial_data"]
    gold = {}
    for g in raw.values():
        for seq in g.values():
            for d in seq:
                for a, b in zip(d["turns"], d["turns"][1:]):
                    if a["role"] == "user" and b["role"] == "agent":
                        gold[d["dial_id"], a["turn_id"]] = b["utterance"]
    dst = WORK / "answer/result.json"
    assert digest(dst) == read(PUB / "answer-cost.json")["raw"]
    obs = {(r["i"], r["n"]): r for c in read(dst)["cards"] for r in c["rows"]}
    assert len(obs) == len(panel["tasks"])
    tok = Tokenizer.from_file(str(WORK.parent / "tokenizer/tokenizer.json"))
    rows = []
    for t in panel["tasks"]:
        i = t["i"]
        r = frame[i]
        outs = obs[i, t["n"]]["outputs"]
        paths = t["choices"]
        o = [outs[str(paths[k])] for k in ("B", "C")]
        ref = gold.get((r["session"], r["turn"]))
        rows.append(
            dict(
                i=i,
                same_ids=o[0]["ids"] == o[1]["ids"] and o[0]["ended"] == o[1]["ended"],
                eos=[q["ended"] for q in o],
                lengths=[len(q["ids"]) for q in o],
                text_f1=[f1(tok.decode(q["ids"]), ref) for q in o] if ref else None,
            )
        )
    paired = [r["text_f1"] for r in rows if r["text_f1"] is not None]
    keep(
        PUB / "answers.json",
        dict(
            rows=rows,
            raw=digest(dst),
            exact_same=sum(r["same_ids"] for r in rows),
            cases=len(rows),
            with_reference=len(paired),
            eos_counts=[sum(r["eos"][j] for r in rows) for j in (0, 1)],
            mean_reference_f1=[mean(p[j] for p in paired) for j in (0, 1)],
        ),
    )


if __name__ == "__main__":
    {"prepare": prepare, "report": report}[sys.argv[1]]()
