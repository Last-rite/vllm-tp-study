"""Complete the frozen 2,048-token ContractNLI timing panel on two H100s."""

from collections import Counter
from pathlib import Path
import sys

from analysis.kv_cache_residency import digest, read
from analysis.kv_contract_four_arm import PUB as OLD, WORK as SOURCE, SPLIT, load
from analysis.kv_contract_jobs import stage, collect
from analysis.kv_ide_pilot import BASE
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows

OUT = Path("results/kv/contract_census")
WORK = Path("../kv-four-arm-work/contract-census")
PLAN = Path("docs/KV_CONTRACT_CENSUS_PROTOCOL.md")
N = 2048


def fallback(row, worker):
    donors = row["banks"][str(N)]
    if donors[worker] is None and donors[1 - worker] is not None:
        worker = 1 - worker
    return 2 * worker + int(donors[worker] is not None)


def prepare():
    assert SPLIT == "validation"
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    rows, ids = load()
    old = read(OLD / "service-panel.json")
    oldjob = read(OLD / "service-job.json")
    assert old["decisions"] == digest(OLD / "decisions.json.gz")
    assert oldjob["seal"] == digest(OLD / "service-panel.json")
    assert oldjob["inputs"] == digest(OLD / "service-inputs.sha256")
    observed = {t["i"]: t for t in old["tasks"] if t["n"] == N}
    draw = read(OLD / "dynamo.json")
    assert draw["frame"] == old["frame"] == digest(OLD / "frame.json")
    decisions = [d for d in private_rows(OLD / "decisions.json.gz") if d["n"] == N]
    assert len(decisions) == len(rows) == 1037
    tasks = []
    counts = Counter()
    seen = set()
    for d, row, w in zip(decisions, rows, draw["workers"], strict=True):
        i, arms = d["i"], d["choices"]
        assert i == row["i"] and i not in seen
        seen.add(i)
        a, b = arms["A_plus"], arms["B"]
        assert a == arms["A_star"] and b == arms["C"] and a // 2 == w
        f = fallback(row, w)
        assert f == (b if a % 2 == 0 and b % 2 == 1 else a)
        group = d["group"]
        counts[group] += 1
        task = dict(
            **d,
            pre=row["pre"],
            orig=[v[0] if v else None for v in row["banks"][str(N)]],
        )
        if i in observed:
            assert task == observed[i]
        elif a != b:
            tasks.append(task)
    assert counts == {"000-same": 803, "010-0to1": 53, "010-1to1": 181}
    assert Counter(t["group"] for t in tasks) == {"010-0to1": 23, "010-1to1": 149}
    tasks.sort(
        key=lambda t: (t["group"], fingerprint("contract-census-1", rows[t["i"]]["id"]))
    )
    keep(
        OUT / "service-panel.json",
        dict(
            protocol=digest(PLAN),
            tasks=tasks,
            previous_panel=oldjob["seal"],
            previous_raw=digest(OLD / "service-raw.json"),
            decisions=old["decisions"],
            frame=old["frame"],
            counts=dict(counts),
        ),
    )
    manifest = dict(
        reversed(line.split("  "))
        for line in (OLD / "service-inputs.sha256").read_text().splitlines()
    )
    assert digest(SOURCE / "service.json.gz") == manifest["packet.json.gz"]
    for name, h in manifest.items():
        if name.endswith(".py"):
            src = (
                Path("harness") / name
                if name
                in {
                    "kv_docqa_device.py",
                    "kv_matched_prefix_service.py",
                    "kv_full_prefix_precision.py",
                }
                else BASE / name
            )
            assert digest(src) == h
    orig = private_rows(SOURCE / "service.json.gz")
    assert orig["tasks"] == old["tasks"] and orig["seal"] == oldjob["seal"]
    needed = {t["i"] for t in tasks}
    needed.update(i for t in tasks for i in t["orig"] if i is not None)
    packet = dict(
        views={i: dict(tokens=ids(i), start=rows[i]["start"]) for i in sorted(needed)},
        tasks=tasks,
        seal=digest(OUT / "service-panel.json"),
        **{k: orig[k] for k in ("tau", "label_readout", "check_empty_prefix")},
    )
    for i, view in packet["views"].items():
        if str(i) in orig["views"]:
            assert view == orig["views"][str(i)]
    atomic_json(WORK / "service.json.gz", packet)
    print(len(tasks), "additional requests", dict(counts))


def submit():
    prepare()
    limit = 600
    assert limit * 2 / 72 <= 18
    stage("service", WORK, OUT, 2, limit)


if __name__ == "__main__":
    assert SPLIT == "validation"
    {
        "prepare": prepare,
        "submit": submit,
        "collect": lambda: collect("service", WORK, OUT),
    }[sys.argv[1]]()
