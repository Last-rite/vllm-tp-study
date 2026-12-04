"""Apply the existing four-way policy and collect paired evidence on ContractNLI."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
import os

import numpy as np

from analysis.kv_cache_residency import Event, digest, read
from analysis.kv_docqa_inputs import router_batch
from analysis.kv_docqa_policy import ARMS
from analysis.kv_four_arm_pilot import ordinary_features
from analysis.kv_ide_screen import Replay
from analysis.kv_local_mode_transfer import LOCK, predict
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_history_ablation import inputs
from analysis.kv_openhands_replay import blocks, key
from analysis.kv_overnight_screen import atomic_json, fingerprint
from analysis.kv_scale_frame import PILOT
from analysis.kv_scrolls_input_screen import prepare, OUT as SCREEN
from analysis.kv_selective_work import TAU
from analysis.kv_shared_paper_confirm import ranking
from analysis.kv_shared_paper_hardware import actions
from analysis.kv_trust_inputs import GATE, similarity

PUB = Path("results/kv/contract_four_arm")
WORK = Path("../kv-four-arm-work/contract-four")
PROTOCOL = Path("docs/KV_CONTRACT_FOUR_ARM_PROTOCOL.md")
SIZES = (512, 2048)
TAG = "scrolls/contract_nli"

SPLIT = os.environ.get("KV_CONTRACT_SPLIT", "train")
QUALITY = SPLIT == "quality_validation"
if SPLIT not in ("train", "validation", "quality_validation"):
    raise ValueError("Unknown contract split")
if SPLIT == "validation":
    PUB = Path("results/kv/contract_validation")
    WORK = Path("../kv-four-arm-work/contract-validation")
    PROTOCOL = Path("docs/KV_CONTRACT_VALIDATION_PROTOCOL.md")
if QUALITY:
    PUB = Path("results/kv/quality_validation")
    WORK = Path("../kv-four-arm-work/quality-validation")
    PROTOCOL = Path("docs/KV_QUALITY_VALIDATION_PROTOCOL.md")
    SIZES = (2048,)
    TAG = "scrolls/quality"


def frame():
    WORK.mkdir(exist_ok=True)
    PUB.mkdir(exist_ok=True)
    dataset = TAG.split("/")[1]
    records, exclusions, ndocs = prepare(dataset, "validation" if QUALITY else SPLIT)
    if QUALITY:
        from analysis.kv_quality_articles import audit_split

        excluded_docs, audit = audit_split()
        assert ndocs == audit["validation_articles"]
        assert len(records) + len(exclusions) == audit["validation_requests"]
        records = [r for r in records if r["doc"] not in excluded_docs]
        ndocs = len({r["doc"] for r in records})
        keep(
            PUB / "document-overlap.json",
            dict(
                **audit,
                over_context_ids=exclusions,
                admitted_documents=ndocs,
                admitted_requests=len(records),
            ),
        )
    elif SPLIT == "validation":
        from analysis.kv_overnight_screen import private_rows

        discovery = private_rows(
            Path("results/kv/contract_four_arm/request-index.json.gz")
        )
        assert not {r["doc"] for r in records} & {r["doc"] for r in discovery}
        assert not {r["id"] for r in records} & {r["id"] for r in discovery}
        assert not exclusions and (len(records), ndocs) == (1037, 61)
    else:
        assert not exclusions and len(records) == 7191 and ndocs == 423
    rows, index, offset = [], {}, 0
    sim = Replay(True)
    with (WORK / "tokens.bin").open("wb") as f:
        for i, r in enumerate(records):
            ids, start = r["original"]
            raw = ids.tobytes()
            f.write(raw)
            ev = Event(TAG, "ide", len(ids), blocks(raw, index), i, None, 0, True)
            pre = [16 * c.match(ev) for c in sim.cache]
            tie = key(f"ide-neutral/{TAG}/{i}".encode())[0] % 2
            banks = {str(n): [None, None] for n in SIZES}

            def receive(n, hits, w, donors):
                assert hits == pre
                if n in SIZES:
                    banks[str(n)] = donors

            before = sim.placed[1]
            sim.record(
                ev,
                r["doc"],
                key(raw[: 4 * start]),
                raw[4 * start : -4],
                start,
                tie,
                receive,
            )
            w = int(before != sim.placed[1])
            rows.append(
                dict(
                    i=i,
                    id=r["id"],
                    doc=r["doc"],
                    start=start,
                    length=len(ids),
                    offset=offset,
                    pre=pre,
                    w=w,
                    banks=banks,
                )
            )
            offset += len(ids)
    index_file = PUB / "request-index.json.gz"
    atomic_json(
        index_file,
        [
            {k: r[k] for k in ("i", "id", "doc", "start", "length", "w", "pre")}
            for r in rows
        ],
    )
    census = read(SCREEN / (dataset + ".json"))["orders"]["release"]
    for n in SIZES if SPLIT == "train" else ():
        assert (
            sum(any(r["banks"][str(n)]) for r in rows)
            == census[str(n)]["counts"]["donor_opportunities"]
        )
    atomic_json(WORK / "frame.json", rows)
    keep(
        PUB / "frame.json",
        dict(
            count=len(rows),
            documents=ndocs,
            frame=digest(WORK / "frame.json"),
            tokens=digest(WORK / "tokens.bin"),
            protocol=digest(PROTOCOL),
            screen=digest(SCREEN / (dataset + ".json")),
            models=digest(LOCK),
        ),
    )
    print("frame", len(rows), flush=True)


def load():
    lock = read(PUB / "frame.json")
    assert lock["tokens"] == digest(WORK / "tokens.bin") and lock["frame"] == digest(
        WORK / "frame.json"
    )
    rows = read(WORK / "frame.json")
    flat = np.memmap(WORK / "tokens.bin", mode="r", dtype=np.uint32)

    @lru_cache(maxsize=128)
    def ids(i):
        r = rows[i]
        return flat[r["offset"] : r["offset"] + r["length"]].tolist()

    return rows, ids


def native():
    rows, ids = load()
    if (PUB / "dynamo.json").exists():
        return

    def batches():
        for start in range(0, len(rows), 40):
            yield [
                (i, ids(i), rows[i]["pre"])
                for i in range(start, min(start + 40, len(rows)))
            ]

    draws = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(router_batch, batches()):
            draws.update(batch)
    assert len(draws) == len(rows)
    keep(
        PUB / "dynamo.json",
        dict(
            frame=digest(PUB / "frame.json"),
            workers=[draws[i] for i in range(len(rows))],
        ),
    )
    print("Dynamo", len(draws), flush=True)


def features():
    rows, ids = load()
    models = read(LOCK)["models"]
    base = read(PILOT / "decisions.json")
    assert base["fits"] == digest(LOCK)
    scores = []
    for r in rows:
        i = r["i"]
        z = dict(start=r["start"], tokens=ids(i))
        pre = r["pre"]
        gap = float(
            np.dot(
                base["ordinary_beta"],
                np.subtract(
                    ordinary_features(r["length"], pre[1]),
                    ordinary_features(r["length"], pre[0]),
                ),
            )
        )
        for n in SIZES:
            donors = []
            for w, record in enumerate(r["banks"][str(n)]):
                if record is None:
                    donors.append(None)
                    continue
                o, prev = record
                lo = rows[o]["start"]
                orig = dict(start=lo, tokens=ids(o)[: lo + n])
                assert o < i and rows[o]["w"] == w and rows[o]["doc"] == r["doc"]
                assert orig["tokens"][lo:] == ids(i)[r["start"] : r["start"] + n]
                if prev is None:
                    last = dict(**orig, prefix=0)
                else:
                    assert (
                        o < prev < i
                        and rows[prev]["w"] == w
                        and rows[prev]["banks"][str(n)][w][0] == o
                    )
                    last = dict(
                        start=rows[prev]["start"],
                        tokens=ids(prev),
                        prefix=rows[prev]["pre"][w],
                    )
                x = inputs(n, orig, last, z, 0.0)["previous"]
                feat = np.r_[
                    x,
                    pre[w],
                    r["length"] - pre[w],
                    last["prefix"],
                    len(last["tokens"]) - last["prefix"],
                ]
                donors.append(
                    dict(
                        text=predict(models["text"], feat),
                        features=feat.tolist() if prev is not None else None,
                        orig_similarity=similarity(orig, z),
                        prev_similarity=similarity(last, z)
                        if prev is not None
                        else -1.0,
                    )
                )
            scores.append(dict(i=i, n=n, gap=gap, donors=donors))
    atomic_json(WORK / "features.json.gz", scores)
    print("features", len(scores), flush=True)


def score(s, r, worker, measured, model, margin, threshold):
    ds, similarities = [], []
    for w, d in enumerate(s["donors"]):
        if d is None:
            ds.append(None)
            similarities.append(0.0)
            continue
        prev = r["banks"][str(s["n"])][w][1]
        past = measured.get((prev, s["n"]))
        if past is not None:
            assert prev < r["i"] and past["w"] == w
        f = past["failed"] / s["n"] if past and past.get("control", True) else None
        h = predict(model, np.r_[d["features"], f]) if f is not None else d["text"]
        ds.append(
            dict(
                metadata=d["text"],
                history=h,
                gate=d["text"],
                carry=d["text"],
                past=1 - f if f is not None else 0.0,
                similarity=d["prev_similarity"] if f is not None else -1.0,
            )
        )
        similarities.append(d["orig_similarity"])
    gap = s["gap"]
    a = actions(gap, worker, ds, margin)
    ranked = ranking(a, ds, similarities, gap, threshold)
    d = ds[worker]
    choices = dict(
        A_star=2 * worker + int(d is not None),
        A_plus=2 * worker + int(d is not None and d["metadata"] > 0),
        B=ranked["context_only"],
        C=ranked["selective_history"],
    )
    # Identify precisely which earlier measurements the frozen veto or tie rule reads.
    raw = a["metadata"]
    nets = [v["metadata"] - max(g, 0.0) if v else None for v, g in zip(ds, [-gap, gap])]
    slots = set()
    if raw % 2 and 0 < nets[raw // 2] <= margin:
        slots.add(raw // 2)
    if (
        raw % 2
        and all(v is not None and v > 0 for v in nets)
        and abs(nets[0] - nets[1]) <= 1e-9
    ):
        slots.update((0, 1))
    priors = {r["banks"][str(s["n"])][w][1] for w in slots}
    return choices, priors - {None}


def packet(mode, tasks, seal, rows, ids):
    needed = {t["i"] for t in tasks}
    needed.update(o for t in tasks for o in t["orig"] if o is not None)
    views = {i: dict(tokens=ids(i), start=rows[i]["start"]) for i in sorted(needed)}
    readout = {}
    if (QUALITY or SPLIT == "validation") and mode == "service":
        from tokenizers import Tokenizer
        from analysis.kv_ide_screen import TOKENIZER

        tokenizer = Tokenizer.from_file(str(TOKENIZER))
        cue = "I will classify the statement at the beginning using the contract that follows it. A means the contract entails the statement, B means the contract contradicts it, and C means the contract does not mention it. The correct option is"
        alphabet = "ABC"
        if QUALITY:
            cue = "The letter of the correct answer to the multiple-choice question at the beginning of the prompt is"
            alphabet = "ABCD"
        letters = [
            tokenizer.encode(" " + letter, add_special_tokens=False).ids
            for letter in alphabet
        ]
        assert all(len(v) == 1 for v in letters) and len(
            {v[0] for v in letters}
        ) == len(alphabet)
        readout["label_readout"] = dict(
            cue=tokenizer.encode(cue, add_special_tokens=False).ids,
            letters=[v[0] for v in letters],
        )
    atomic_json(
        WORK / (mode + ".json.gz"),
        dict(
            views=views,
            tasks=tasks,
            tau=TAU,
            seal=digest(seal),
            check_empty_prefix=True,
            **readout,
        ),
    )


def quality_caps(strata):
    caps = {}
    for category, limit in (("0to1", 16), ("1to1", 24), ("other", 12)):

        def bucket(key):
            transition = key[1].split("-")[1]
            return transition if transition in ("0to1", "1to1") else "other"

        sizes = {k: len(v) for k, v in strata.items() if bucket(k) == category}
        slots = {k: min(2, h) for k, h in sizes.items()}
        assert sum(slots.values()) <= limit
        for _ in range(min(sum(sizes.values()), limit) - sum(slots.values())):
            k = min(
                (k for k in slots if slots[k] < sizes[k]),
                key=lambda k: (slots[k] / sizes[k], k),
            )
            slots[k] += 1
        caps.update(slots)
    return caps


def decisions(mode):
    from analysis.kv_overnight_screen import private_rows

    rows, ids = load()
    up = read(PUB / "dynamo.json")
    assert up["frame"] == digest(PUB / "frame.json")
    upstream = up["workers"]
    assert len(upstream) == len(rows)
    measured = {}
    if mode == "service":
        raw = read(PUB / "past-raw.json")
        required = read(PUB / "past-panel.json")["tasks"]
        for card in raw["cards"]:
            for r in card["rows"]:
                k = r["i"], r["n"]
                assert (
                    k not in measured
                    and r.get("control", True)
                    and 0 <= r["failed"] <= r["n"]
                )
                measured[k] = r
        assert {(r["i"], r["n"]) for r in required} == set(measured)
    model = read(LOCK)["models"]["feedback"]
    margin = read(PILOT / "decisions.json")["margin_ms"]
    threshold = read(GATE)["threshold"]
    required = set()
    all_choices = []
    strata = defaultdict(list)
    scores = private_rows(WORK / "features.json.gz")
    assert len(scores) == len(rows) * len(SIZES)
    for idx, s in enumerate(scores):
        i, n = s["i"], s["n"]
        assert i == idx // len(SIZES) and n == SIZES[idx % len(SIZES)]
        r = rows[i]
        assert r["pre"][upstream[i]] == max(r["pre"])
        choices, priors = score(s, r, upstream[i], measured, model, margin, threshold)
        required.update((p, n) for p in priors)
        if mode == "service":
            assert all((p, n) in measured and p < i for p in priors)
        group = "".join(
            str(int(choices[a] != choices[b])) for a, b in zip(ARMS, ARMS[1:])
        )
        if (QUALITY or SPLIT == "validation") and n == 2048:
            local, joint = choices["A_plus"], choices["B"]
            transition = "same" if local == joint else f"{local % 2}to{joint % 2}"
            group += "-" + transition
            if QUALITY:
                debt = r["pre"][local // 2] - r["pre"][joint // 2]
                assert debt >= 0
                group += "-sacrifice" if debt else "-equal"
        entry = dict(i=i, n=n, choices=choices, group=group)
        all_choices.append(entry)
        strata[n, group].append(entry)
    if mode == "past":
        tasks = []
        for i, n in sorted(required):
            r = rows[i]
            orig = [rec[0] if rec else None for rec in r["banks"][str(n)]]
            assert orig[r["w"]] is not None
            tasks.append(dict(i=i, n=n, w=r["w"], pre=r["pre"], orig=orig))
        seal = PUB / "past-panel.json"
        keep(
            seal,
            dict(
                frame=digest(PUB / "frame.json"),
                upstream=digest(PUB / "dynamo.json"),
                features=digest(WORK / "features.json.gz"),
                tasks=tasks,
            ),
        )
        if QUALITY and not tasks:
            keep(
                PUB / "past-raw.json",
                dict(
                    cards=[],
                    reason="No historical observation requested by the frozen rule",
                ),
            )
            keep(PUB / "past-cost.json", dict(su=0.0, job=None))
    else:
        assert required == set(measured)
        decision_file = PUB / "decisions.json.gz"
        atomic_json(decision_file, all_choices)
        seal = PUB / "service-panel.json"
        tasks = []
        counts = {}
        caps = quality_caps(strata) if QUALITY else {}
        for (n, group), population in sorted(strata.items()):
            cap = 24 if group == "000" else 20
            if SPLIT == "validation":
                if n == 2048:
                    cap = (
                        30
                        if group.endswith("0to1")
                        else 32
                        if group.endswith("1to1")
                        else 20
                    )
                else:
                    cap = 14 if group == "000" else 12 if group.endswith("1") else 8
            if QUALITY:
                cap = caps[n, group]
            sample = sorted(
                population,
                key=lambda t: fingerprint(
                    "contract-four-panel-1", n, rows[t["i"]]["id"]
                ),
            )[:cap]
            counts[f"{n}/{group}"] = [len(population), len(sample)]
            for t in sample:
                r = rows[t["i"]]
                tasks.append(
                    dict(
                        **t,
                        pre=r["pre"],
                        orig=[rec[0] if rec else None for rec in r["banks"][str(n)]],
                    )
                )
        tasks.sort(
            key=lambda t: fingerprint(
                "contract-four-timing-1", t["n"], rows[t["i"]]["id"]
            )
        )
        keep(
            seal,
            dict(
                decisions=digest(decision_file),
                frame=digest(PUB / "frame.json"),
                past=digest(PUB / "past-raw.json"),
                strata=counts,
                tasks=tasks,
            ),
        )
        print("strata", counts)
    packet(mode, tasks, seal, rows, ids)
    print(mode, "tasks", len(tasks), flush=True)


if __name__ == "__main__":
    if sys.argv[1] in ("past", "service"):
        decisions(sys.argv[1])
    else:
        {"frame": frame, "native": native, "features": features}[sys.argv[1]]()
