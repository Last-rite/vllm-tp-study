"""Apply the submitted OpenHands prefix-loss guard unchanged to two document workloads."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "results/kv"


def load(p):
    with gzip.open(p, "rt") if p.suffix == ".gz" else open(p) as f:
        return json.load(f)


def compare(name):
    base = DATA / (name + "_validation")
    frame = load(base / "request-index.json.gz")
    native = load(base / "dynamo.json")["workers"]
    choices = {r["i"]: r for r in load(base / "decisions.json.gz") if r["n"] == 2048}
    masks = load(ROOT / "inputs/document_donors.json")[name]
    changed, all_ids, ids_timed, values = Counter(), set(), set(), defaultdict(list)
    for identifier, mask in masks.items():
        i = int(identifier)
        assert i not in all_ids
        all_ids.add(i)
        pre = frame[i]["pre"]
        w = native[i]
        local, remote = bool(mask & (1 << w)), bool(mask & (1 << (1 - w)))
        a = 2 * w + int(local)
        if not local and remote and pre[w] - pre[1 - w] < 2048:
            a = 2 * (1 - w) + 1
        choices[i]["guard"] = a
        if a != choices[i]["choices"]["B"]:
            assert a == choices[i]["choices"]["A_plus"] and a % 2 == 1
            changed[choices[i]["group"]] += 1
    assert all_ids == set(range(len(frame)))
    for folder in [base, DATA / "contract_census"] if name == "contract" else [base]:
        panel = load(folder / "service-panel.json")["tasks"]
        left, right = load(folder / "service-raw.json")["cards"]
        assert left["uuid"] != right["uuid"]
        for r, c, d in zip(panel, left["rows"], right["rows"], strict=True):
            assert (r["i"], r["n"]) == (c["i"], c["n"]) == (d["i"], d["n"])
            if r["n"] != 2048:
                continue
            i = r["i"]
            a, b = choices[i]["guard"], choices[i]["choices"]["B"]
            if a == b:
                continue
            assert i not in ids_timed and r["choices"] == choices[i]["choices"]
            ids_timed.add(i)
            values[r["group"]].append(
                mean(
                    median(card["ms"][str(a)]) - median(card["ms"][str(b)])
                    for card in (c, d)
                )
            )
    assert set(changed) == set(values)
    return dict(
        admitted=len(frame),
        changed=sum(changed.values()),
        changed_timed=len(ids_timed),
        saved_by_joint_vs_guard_ms_per_arrival=sum(
            n * mean(values[k]) for k, n in changed.items()
        )
        / len(frame),
        strata={
            k: dict(changed=n, timed=len(values[k]), saving_ms=mean(values[k]))
            for k, n in changed.items()
        },
    )


out = {name: compare(name) for name in ("contract", "quality")}
(ROOT / "document_guard.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
