"""Confirm the frozen policies on all other hardware-eligible recorded issues."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import copyfile
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_screen import collect_or_submit
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_openhands_hardware import gain, OUT
from analysis.kv_openhands_natural import VIEWS, GATE
from analysis.kv_openhands_natural_measure import STAGES as OLD, make_choices
from analysis.kv_overnight_screen import PRIVATE, atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_shared_paper_hardware import bootstrap

FRAME = OUT / "natural-ordered-frame.json"
LOCK = OUT / "replication-choices.json"
STAGES = {
    name: (
        "openhands-confirm-" + name,
        OUT / ("replication-" + name + "-packet.json"),
        "receiver-counts.json" if name == "prior" else "anchor.json",
    )
    for name in ("prior", "focal0", "focal1")
}
POLICIES = ("selective_history", "full_context", "fresh")


def prepare():
    rows = read(FRAME)["rows"]
    assert (
        rows[:8] == read(GATE)["rows"]
        and len(rows) == 34
        and len({r["tag"] for r in rows}) == 34
    )
    controls = sorted(
        read(OLD["prior"][1])["rows"],
        key=lambda r: fingerprint("openhands-mask-control", r["id"]),
    )[:4]
    pairs = controls + [
        dict(
            tag=r["tag"],
            origin=d["origin"],
            target=d["last"],
            id=d["prior"],
            length=2048,
        )
        for r in rows[8:]
        for d in r["ds"]
    ]
    assert not {r["target"] for r in rows[8:]} & {
        p[k] for p in pairs for k in ("origin", "target")
    }
    stage, seal, _ = STAGES["prior"]
    keep(
        seal,
        dict(frame=digest(FRAME), controls=[c["id"] for c in controls], rows=pairs),
    )
    save_packet(stage, seal, pairs, False, stream=VIEWS, publication=OUT)
    root = PRIVATE / stage
    name = "kv_receiver_history_count.py"
    copyfile(Path("harness") / name, root / name)
    script = root / "submit.sbatch"
    script.write_text(script.read_text().replace("kv_anchor_service.py", name))
    chk = root / "checksums"
    lines = chk.read_text().splitlines()
    lines = [
        (digest(script) + "  submit.sbatch")
        if line.endswith("  submit.sbatch")
        else line
        for line in lines
    ]
    chk.write_text("\n".join([*lines, digest(root / name) + "  " + name]) + "\n")
    copyfile(chk, OUT / (stage + "-inputs.sha256"))


def checked(name):
    stage, seal, _ = STAGES[name]
    return checked_packet(stage, seal, with_timings=name != "prior")


def checked_packet(stage, seal, *, with_timings):
    x = read(OUT / (stage + "-raw.json"))
    d = read(seal)
    receipt = read(OUT / (stage + "-accounting.json"))
    assert receipt["files"]["raw.json"] == digest(OUT / (stage + "-raw.json")) and x[
        "design"
    ] == digest(seal)
    assert (
        receipt["files"]["inputs.sha256"]
        == digest(PRIVATE / stage / "checksums")
        == digest(OUT / (stage + "-inputs.sha256"))
    )
    rows = {}
    packet = private_rows(PRIVATE / stage / "probe.json.gz")
    assert packet["design"] == x["design"] and receipt["job"] == x["job"]
    for s, r, v in zip(d["rows"], x["rows"], packet["cases"], strict=True):
        assert (
            s["id"] == r["id"] == v["id"]
            and r["n"] == s["length"] == 2048
            and r["N"] == 4096
        )
        assert s["origin"] == token_hash(v["origin"]["tokens"]) and s[
            "target"
        ] == token_hash(v["target"]["tokens"])
        if with_timings:
            assert all(
                len(t) == 8 and np.isfinite(t).all() and min(t) > 0
                for t in r["timing"].values()
            )
        rows[r["id"]] = r
    return rows


def lock():
    measured = checked("prior")
    old = {r["id"]: r for r in read(OUT / (OLD["prior"][0] + "-raw.json"))["rows"]}
    controls = read(STAGES["prior"][1])["controls"]
    for k in controls:
        assert (
            measured[k]["mask"] == old[k]["hash"]["anchor"]
            and measured[k]["failed"] == old[k]["failed"]["anchor"]
        )
    rows = read(FRAME)["rows"][8:]
    planned = make_choices(
        rows, {k: 2048 - v["failed"] for k, v in measured.items()}, offset=8
    )
    need = set()
    for r in rows:
        for c in r["choices"].values():
            for key in POLICIES:
                a = c[key]
                if a % 2:
                    need.add(fingerprint(r["ds"][a // 2]["origin"], r["target"]))
    used = sorted(
        [p for p in planned if p["id"] in need],
        key=lambda p: fingerprint("openhands-confirm-timing", p["id"]),
    )
    assert len(used) == len(need)
    keep(
        LOCK,
        dict(
            frame=digest(FRAME),
            matched_reference_masks=controls,
            priors=digest(OUT / (STAGES["prior"][0] + "-raw.json")),
            rows=rows,
        ),
    )
    for i in (0, 1):
        stage, seal, _ = STAGES["focal" + str(i)]
        pairs = used[i::2]
        keep(seal, dict(choices=digest(LOCK), rows=pairs))
        save_packet(stage, seal, pairs, False, stream=VIEWS, publication=OUT)
    print(len(rows), "held-out issues,", len(used), "selected donor pairs", flush=True)


def report():
    raw = {}
    for name in ("focal0", "focal1"):
        assert read(STAGES[name][1])["choices"] == digest(LOCK)
        if read(STAGES[name][1])["rows"]:
            raw.update(checked(name))
    ys = []
    for r in read(LOCK)["rows"]:
        gs = []
        qs = []
        for d in r["ds"]:
            b = raw.get(fingerprint(d["origin"], r["target"]))
            gs.append(None if b is None else gain(b))
            qs.append(None if b is None else b["quality"]["anchor"]["same_top"])
        both = {}
        for mode, gap in (("replay", r["gap"]), ("equal", 0)):
            acts = {k: r["choices"][mode][k] for k in POLICIES}
            assert all(qs[a // 2] is not None for a in acts.values() if a % 2)
            both[mode] = dict(
                actions=acts,
                disagreements={
                    k: int(bool(a % 2) and not qs[a // 2]) for k, a in acts.items()
                },
                vs_full=float(
                    np.median(
                        cost_difference(
                            acts["full_context"], acts["selective_history"], gap, gs
                        )
                    )
                ),
                vs_fresh=float(
                    np.median(
                        cost_difference(
                            acts["fresh"], acts["selective_history"], gap, gs
                        )
                    )
                ),
            )
        ys.append(
            dict(
                issue=r["tag"],
                repo=r["repo"],
                tool=r["tool"],
                gap=r["gap"],
                results=both,
            )
        )
    summary = {}
    for mode in ("replay", "equal"):
        out = {}
        for key in ("vs_full", "vs_fresh"):
            vals = [v["results"][mode][key] for v in ys]
            loo = [
                np.mean([s for v, s in zip(ys, vals) if v["repo"] != repo])
                for repo in {v["repo"] for v in ys}
            ]
            out[key] = dict(
                **bootstrap(vals), leave_one_repository_out=[min(loo), max(loo)]
            )
        dif = [
            r
            for r in ys
            if r["results"][mode]["actions"]["selective_history"]
            != r["results"][mode]["actions"]["full_context"]
        ]
        wins = [r for r in dif if r["results"][mode]["vs_full"] > 0]
        err = Counter()
        for r in ys:
            err.update(r["results"][mode]["disagreements"])
        out.update(
            changes=len(dif),
            wins=len(wins),
            losses=sum(r["results"][mode]["vs_full"] < 0 for r in dif),
            winning_repos=len({r["repo"] for r in wins}),
            top_disagreements=err,
        )
        summary[mode] = out
    s = summary["replay"]
    advance = (
        min(s[k]["paper_bootstrap_95"][0] for k in ("vs_fresh", "vs_full")) > 0
        and s["wins"] >= 3
        and s["winning_repos"] >= 2
        and s["top_disagreements"]["selective_history"]
        <= s["top_disagreements"]["full_context"]
    )
    atomic_json(
        OUT / "replication-results.json",
        dict(choices=digest(LOCK), rows=ys, summary=summary, advance_to_live=advance),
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
