"""Price actual recorded sibling-rollout alternatives from causal prior-only receiver packets."""

import argparse
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import FIT, FIT_MS, CAL, choose
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_screen import collect_or_submit
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_openhands_hardware import OUT, full_similarity, gain
from analysis.kv_openhands_natural import GATE, VIEWS
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint
from analysis.kv_shared_paper_hardware import actions, bootstrap, predict_donors
from analysis.kv_shared_paper_confirm import ranking
from analysis.kv_trust_inputs import GATE as SIM, similarity

LOCK = OUT / "natural-choices.json"
STAGES = {
    k: (
        "openhands-recorded-" + k,
        OUT / ("natural-" + k + "-packet.json"),
        "anchor.json",
    )
    for k in ("prior", "focal")
}


def packet(k, rows, parent):
    stage, seal, _ = STAGES[k]
    keep(seal, dict(selection=digest(parent), rows=rows))
    save_packet(stage, seal, rows, False, stream=VIEWS, publication=OUT)


def prepare():
    x = read(GATE)
    assert x["proceed"]
    rows = [
        dict(
            tag=r["tag"],
            id=d["prior"],
            origin=d["origin"],
            target=d["last"],
            length=2048,
        )
        for r in x["rows"]
        for d in r["ds"]
    ]
    assert len({r["id"] for r in rows}) == len(rows)
    assert not {r["target"] for r in x["rows"]} & {
        r[k] for r in rows for k in ("origin", "target")
    }
    packet("prior", rows, GATE)


def evidence(k):
    stage, seal, _ = STAGES[k]
    f = OUT / (stage + "-raw.json")
    x = read(f)
    assert read(OUT / (stage + "-accounting.json"))["files"]["raw.json"] == digest(
        f
    ) and x["design"] == digest(seal)
    out = {}
    for a, b in zip(read(seal)["rows"], x["rows"], strict=True):
        assert a["id"] == b["id"] and b["N"] == 4096 and b["n"] == 2048
        assert all(
            len(v) == 8 and min(v) > 0 and np.isfinite(v).all()
            for v in b["timing"].values()
        )
        out[a["id"]] = b
    return out


def make_choices(rows, past, offset=0):
    model, cal, fit, th = (
        read(FIT)["models"],
        read(CAL)["fits"],
        read(FIT_MS),
        read(SIM)["threshold"],
    )
    pairs = []
    for i, r in enumerate(rows, offset):
        vs = private_rows(VIEWS / (r["tag"] + ".json.gz"))["views"]
        z = vs[r["target"]]
        e = predict_donors(r, vs, past, model, cal, fit, th)
        short = [similarity(vs[d["origin"]], z) for d in r["ds"]]
        full = [full_similarity(vs[d["origin"]], z) for d in r["ds"]]
        choices = {}
        for name, gap in (("replay", r["gap"]), ("equal", 0)):
            base = actions(gap, i % 2, e, fit["loo_mae_ms"])
            a = ranking(base, e, short, gap, th)
            a["full_context"] = ranking(base, e, full, gap, th)["context_only"]
            if gap == 0 and all(v["metadata"] > 0 for v in e) and full[0] != full[1]:
                a["full_context"] = 1 if full[0] > full[1] else 3
            choices[name] = a
        r.update(choices=choices, estimates=e, full=full, short=short, parity=i % 2)
        pairs.extend(
            dict(
                tag=r["tag"],
                origin=d["origin"],
                target=r["target"],
                id=fingerprint(d["origin"], r["target"]),
                length=2048,
            )
            for d in r["ds"]
        )
    return pairs


def lock():
    past = {k: 2048 - y["failed"]["anchor"] for k, y in evidence("prior").items()}
    rows = read(GATE)["rows"]
    pairs = make_choices(rows, past)
    keep(
        LOCK,
        dict(
            selection=digest(GATE),
            raw=digest(OUT / (STAGES["prior"][0] + "-raw.json")),
            frozen_models={p.name: digest(p) for p in (FIT, CAL, FIT_MS, SIM)},
            rows=rows,
        ),
    )
    packet(
        "focal",
        sorted(pairs, key=lambda p: fingerprint("openhands-recorded-time", p["id"])),
        LOCK,
    )


def report():
    raw = evidence("focal")
    assert read(STAGES["focal"][1])["selection"] == digest(LOCK)
    rows = []
    for r in read(LOCK)["rows"]:
        ys = [raw[fingerprint(d["origin"], r["target"])] for d in r["ds"]]
        gs = [gain(y) for y in ys]
        med = [float(np.median(v)) for v in gs]
        quality = [y["quality"]["anchor"]["same_top"] for y in ys]
        cs = {}
        for name, gap in [("replay", r["gap"]), ("equal", 0)]:
            acts = dict(r["choices"][name], oracle=choose(gap, med, r["parity"]))
            cs[name] = dict(
                actions=acts,
                saving={
                    ref: {
                        a: float(np.median(cost_difference(acts[ref], v, gap, gs)))
                        for a, v in acts.items()
                    }
                    for ref in ("metadata", "full_context", "fresh")
                },
            )
        rows.append(
            dict(
                issue=r["tag"],
                repo=r["repo"],
                tool=r["tool"],
                gap=r["gap"],
                top=quality,
                gains=med,
                accepted=[2048 - y["failed"]["anchor"] for y in ys],
                prior=[d["past"] for d in r["estimates"]],
                outcomes=cs,
            )
        )
    summary = {}
    for name in ("replay", "equal"):
        summary[name] = {
            ref: {
                a: bootstrap([r["outcomes"][name]["saving"][ref][a] for r in rows])
                for a in rows[0]["outcomes"][name]["actions"]
            }
            for ref in ("metadata", "full_context", "fresh")
        }
    atomic_json(
        OUT / "natural-measured.json",
        dict(choices=digest(LOCK), rows=rows, summary=summary),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "lock", "report", "submit", "collect"))
    p.add_argument("stage", choices=STAGES, nargs="?")
    a = p.parse_args()
    if a.action in ("submit", "collect"):
        collect_or_submit(*STAGES[a.stage], a.action)
    else:
        {"prepare": prepare, "lock": lock, "report": report}[a.action]()
