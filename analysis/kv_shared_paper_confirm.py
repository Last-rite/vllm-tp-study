"""Confirm a frozen historical donor tie-break on matched, previously unused papers."""

import argparse
import numpy as np
from analysis.kv_cache_residency import BLOCK, digest, read
from analysis.kv_joint_finish import FIT, FIT_MS, CAL
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_screen import collect_or_submit
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_shared_papers import OUT, WORK, corpus, view, FRAME
from analysis.kv_shared_paper_hardware import actions, bootstrap, predict_donors, GAPS
from analysis.kv_trust_inputs import GATE, similarity
from analysis.kv_trust_screen import read_measurements

PROTO = OUT / "confirmation-protocol.md"
CASES = OUT / "confirmation-cases.json"
LOCK = OUT / "confirmation-choices.json"
VIEWS = WORK / "confirmation-views"
STAGES = {
    k: (
        "qasper-confirm-" + k,
        OUT / ("confirm-" + k + "-design.json"),
        "prior.json" if k == "prior" else "anchor.json",
    )
    for k in ("prior", "batch0", "batch1", "batch2", "batch3")
}


def ranking(base, ds, origin_similarity, gap, thresh):
    """Historical and context-only policies agree unless the old scores tie or the veto fires."""
    out = dict(base, context_only=base["metadata"], selective_history=base["veto"])
    waits = (max(-gap, 0), max(gap, 0))
    if not all(ds) or not out["metadata"] % 2:
        return out
    net = [d["metadata"] - w for d, w in zip(ds, waits)]
    if min(net) <= 0 or abs(net[0] - net[1]) > 1e-9:
        return out
    if origin_similarity[0] != origin_similarity[1]:
        out["context_only"] = 1 if origin_similarity[0] > origin_similarity[1] else 3
    if not base["veto"] % 2:
        return out
    out["selective_history"] = out["context_only"]
    if min(d["similarity"] for d in ds) >= thresh and ds[0]["past"] != ds[1]["past"]:
        out["selective_history"] = 1 if ds[0]["past"] > ds[1]["past"] else 3
    return out


def prepare():
    headroom = read(OUT / "development-results.json")
    assert headroom["advance_headroom"]
    sources, _, sep, cue = corpus()
    pool = sorted(
        (
            p
            for p in sources["dev"]
            if len(p["questions"]) >= 5 and len(p["body"]) >= 4096
        ),
        key=lambda p: fingerprint("qasper-confirm-paper-v1", p["paper"]),
    )
    training = {p["unit"] for p in sources["train"]}
    rows, prior, origins, targets = [], [], set(), set()
    eligible = 0
    for p in pool:
        assert p["unit"] not in training
        tag = p["paper"]
        vs = [
            view(p, j, 4096, "question-first", sep, cue, note)
            for j, note in zip((0, 1, 2, 3, 4, 4), ("a", "b", "a", "a", "a", "b"))
        ]
        if any(
            len({tuple(v["tokens"][:BLOCK]) for v in vs[:4] + [vs[i]]}) != 5
            for i in (4, 5)
        ):
            continue
        eligible += 1
        if len(prior) >= 64:
            continue
        keys = [token_hash(v["tokens"]) for v in vs]
        assert len(set(keys)) == 6
        origins.update(keys[:4])
        targets.update(keys[4:])
        atomic_json(VIEWS / (tag + ".json.gz"), dict(views=dict(zip(keys, vs))))
        i = len(prior) // 2
        ds = []
        for w in range(2):
            orig = (w + i) % 2
            d = dict(
                origin=keys[orig],
                last=keys[2 + orig],
                length=3840,
                tag=tag,
                prior=fingerprint(keys[orig], keys[2 + orig], 3840),
            )
            ds.append(d)
            prior.append(d)
        for j, label in enumerate(("stable", "switched")):
            rows.append(
                dict(
                    tag=tag,
                    target=keys[4 + j],
                    label=label,
                    ordinal=i,
                    ds=ds,
                    batch=i // 8,
                    parity=(i // 2) % 2,
                    questions=[q[0] for q in p["questions"][:5]],
                )
            )
    assert len(rows) == 64 and len(prior) == 64 and origins.isdisjoint(targets)
    assert not {c["paper"] for c in read(FRAME)["rows"]} & {r["tag"] for r in rows}
    keep(
        CASES,
        dict(
            protocol=digest(PROTO),
            headroom=digest(OUT / "development-results.json"),
            eligible=eligible,
            pool=len(pool),
            rows=rows,
        ),
    )
    stage, seal, _ = STAGES["prior"]
    keep(seal, dict(cases=digest(CASES), rows=prior))
    save_packet(stage, seal, prior, True, stream=VIEWS, publication=OUT)


def lock():
    stage, seal, _ = STAGES["prior"]
    hs = read_measurements(seal, stage)
    fit, cal, model, threshold = (
        read(FIT_MS),
        read(CAL)["fits"],
        read(FIT)["models"],
        read(GATE)["threshold"],
    )
    rows = read(CASES)["rows"]
    for r in rows:
        vs = private_rows(VIEWS / (r["tag"] + ".json.gz"))["views"]
        ds = predict_donors(r, vs, hs, model, cal, fit, threshold)
        orig_sim = [similarity(vs[d["origin"]], vs[r["target"]]) for d in r["ds"]]
        r.update(
            estimates=ds,
            origin_similarity=orig_sim,
            choices={
                str(g): ranking(
                    actions(g, r["parity"], ds, fit["loo_mae_ms"]),
                    ds,
                    orig_sim,
                    g,
                    threshold,
                )
                for g in GAPS
            },
        )
    keep(
        LOCK,
        dict(
            cases=digest(CASES),
            past=digest(OUT / (stage + "-raw.json")),
            fits={p.name: digest(p) for p in (FIT, CAL, FIT_MS, GATE)},
            rows=rows,
        ),
    )
    for i in range(4):
        pairs = [
            dict(
                id=fingerprint(d["origin"], r["target"]),
                origin=d["origin"],
                target=r["target"],
                tag=r["tag"],
                length=3840,
            )
            for r in rows
            if r["batch"] == i
            for d in r["ds"]
        ]
        pairs.sort(key=lambda p: fingerprint("qasper-confirm-time-order", p["id"]))
        stage, seal, _ = STAGES[f"batch{i}"]
        keep(seal, dict(choices=digest(LOCK), rows=pairs))
        save_packet(stage, seal, pairs, False, stream=VIEWS, publication=OUT)


def report():
    bank = {}
    for i in range(4):
        stage, seal, _ = STAGES[f"batch{i}"]
        raw = OUT / (stage + "-raw.json")
        assert read(seal)["choices"] == digest(LOCK) and read(raw)["design"] == digest(
            seal
        )
        assert read(OUT / (stage + "-accounting.json"))["files"]["raw.json"] == digest(
            raw
        )
        for a, b in zip(read(seal)["rows"], read(raw)["rows"], strict=True):
            assert (
                b["id"] == a["id"]
                and b["n"] == 3840
                and b["N"] == 4096
                and b["id"] not in bank
            )
            assert all(
                len(v) == 8 and np.isfinite(v).all() and min(v) > 0
                for v in b["timing"].values()
            )
            bank[b["id"]] = b
    by_paper = {}
    for r in read(LOCK)["rows"]:
        pairs = [bank[fingerprint(d["origin"], r["target"])] for d in r["ds"]]
        gs = [np.subtract(b["timing"]["dense"], b["timing"]["anchor"]) for b in pairs]
        ok = [b["quality"]["anchor"]["same_top"] for b in pairs]
        cells = {}
        for g in GAPS:
            choices = r["choices"][str(g)]
            cells[str(g)] = dict(
                choices=choices,
                disagree={k: int(v % 2 and not ok[v // 2]) for k, v in choices.items()},
                savings={
                    ref: {
                        k: float(np.median(cost_difference(choices[ref], v, g, gs)))
                        for k, v in choices.items()
                    }
                    for ref in ("fresh", "metadata", "context_only")
                },
            )
        by_paper.setdefault(r["tag"], {})[r["label"]] = dict(
            same_top=ok, gains=[float(np.median(y)) for y in gs], gaps=cells
        )
    summary = {}
    for name, labels in [
        ("stable", ["stable"]),
        ("switched", ["switched"]),
        ("paired", ["stable", "switched"]),
    ]:
        panel = {}
        for g in map(str, GAPS):
            group = [
                [p[label]["gaps"][g] for label in labels] for p in by_paper.values()
            ]
            panel[g] = {
                k: dict(
                    changes_vs_context=sum(
                        x["choices"][k] != x["choices"]["context_only"]
                        for row in group
                        for x in row
                    ),
                    changes_vs_metadata=sum(
                        x["choices"][k] != x["choices"]["metadata"]
                        for row in group
                        for x in row
                    ),
                    top_mismatches=sum(x["disagree"][k] for row in group for x in row),
                    **{
                        ref: bootstrap(
                            [
                                np.mean([x["savings"][ref][k] for x in row])
                                for row in group
                            ]
                        )
                        for ref in ("fresh", "metadata", "context_only")
                    },
                )
                for k in group[0][0]["choices"]
            }
        summary[name] = panel
    primary = summary["paired"]["0"]["selective_history"]
    advance = (
        all(primary[k]["paper_bootstrap_95"][0] > 0 for k in ("fresh", "context_only"))
        and primary["top_mismatches"]
        <= summary["paired"]["0"]["context_only"]["top_mismatches"]
    )
    atomic_json(
        OUT / "confirmation-results.json",
        dict(
            choices=digest(LOCK),
            papers=by_paper,
            summary=summary,
            advance_to_live=advance,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "lock", "report", "submit", "collect"))
    p.add_argument("stage", choices=STAGES, nargs="?")
    args = p.parse_args()
    if args.mode in ("submit", "collect"):
        collect_or_submit(*STAGES[args.stage], args.mode)
    else:
        {"prepare": prepare, "lock": lock, "report": report}[args.mode]()
