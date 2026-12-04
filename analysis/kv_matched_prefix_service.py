"""Preselect separate qualification and held-out agent issues and audit matched-prefix timing."""

import argparse
import math
import subprocess
from shutil import copyfile
from statistics import mean, median

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_output_quality import collect, submit
from analysis.kv_openhands_cumulative_prefix import OUT, SEAL as PILOT, CENSUS
from analysis.kv_openhands_full_precision import (
    ROOT as PRIOR,
    MANIFEST as PRIOR_MANIFEST,
    STAGE as PRECISION,
)
from analysis.kv_openhands_inputs import load
from analysis.kv_overnight_screen import PRIVATE, atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash

STAGE = "openhands-matched-prefix-service"
ROOT = PRIVATE / STAGE
SEAL = OUT / (STAGE + "-design.json")
MANIFEST = OUT / (STAGE + "-inputs.sha256")
PROTOCOL = OUT / "matched-prefix-service-protocol.md"


def prepare():
    panel = read(PILOT)
    prior = OUT / (PRECISION + "-results.json")
    assert read(prior)["stock_precision_pattern"]
    exclude = {r["issue"] for r in panel["rows"]}
    one = {}
    for r in sorted(
        panel["roster"], key=lambda x: fingerprint("matched-prefix-within-v1", x["id"])
    ):
        if r["eligible"] and r["issue"] not in exclude:
            one.setdefault(r["issue"], r)
    ranked = sorted(
        one.values(), key=lambda x: fingerprint("matched-prefix-issue-v1", x["issue"])
    )
    calib = [x for x in ranked if x["repo"] == "getmoto__moto"][:3]
    hold = [x for x in ranked if x["repo"] != "getmoto__moto"]
    assert len(calib) == 3 and len(hold) == len({x["repo"] for x in hold}) == 4
    dual = {
        (r["issue"], r["source_row"], r["turn"]): r
        for g in read(CENSUS)["rows"]
        if g["layout"] == "append"
        for r in g["dual_rows"]
    }
    rows, cases = [], []
    for phase, group in (("qualification", calib), ("holdout", hold)):
        for r in group:
            raw = {m["record"]: (m, ids) for m, ids in load(r["issue"])}

            def extract(src, turn, origin):
                m, ids = raw[src]
                end, _, lo, hi = m["turns"][turn]
                assert hi - lo >= 2080
                return dict(
                    tokens=ids[: lo + 2048 if origin else end].tolist(), start=lo
                )

            view = extract(r["source_row"], r["turn"], False)
            assert (
                view["start"] == r["start"]
                and token_hash(view["tokens"]) == r["target"]
            )
            public = dual[(r["issue"], r["source_row"], r["turn"])]
            workers = []
            for origin, x in zip(
                public["origin_and_prior_by_worker"], r["workers"], strict=True
            ):
                donor = extract(*origin[0], True)
                assert (
                    token_hash(donor["tokens"]) == x["origin"]
                    and donor["start"] == x["donor_start"]
                )
                assert (
                    donor["tokens"][donor["start"] :]
                    == view["tokens"][r["start"] : r["start"] + 2048]
                )
                workers.append(dict(prefix=x["prefix"], origin=donor))
            rows.append(dict(**r, phase=phase))
            cases.append(
                dict(
                    id=r["id"],
                    phase=phase,
                    tokens=view["tokens"],
                    start=view["start"],
                    length=2048,
                    workers=workers,
                )
            )
    assert len({r["id"] for r in rows}) == len({r["issue"] for r in rows}) == 7
    keep(
        SEAL,
        dict(
            protocol=digest(PROTOCOL),
            prior=digest(prior),
            panel=digest(PILOT),
            tau=panel["tau"],
            rows=rows,
        ),
    )
    packet = dict(design=digest(SEAL), tau=panel["tau"], cases=cases)
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "attempt").exists():
        assert private_rows(ROOT / "probe.json.gz") == packet
        return
    atomic_json(ROOT / "probe.json.gz", packet)
    manifest = dict(
        x.split("  ")[::-1] for x in PRIOR_MANIFEST.read_text().splitlines()
    )
    names = [
        "probe.json.gz",
        "submit.sbatch",
        "kv_executor.py",
        "kv_anchor_attention.py",
        "kv_packed_prefill.py",
        "kv_cumulative_prefix.py",
        "kv_full_prefix_precision.py",
        "kv_matched_prefix_service.py",
    ]
    for n in names[2:-1]:
        assert digest(PRIOR / n) == manifest[n]
        copyfile(PRIOR / n, ROOT / n)
    (ROOT / names[-1]).write_bytes(
        subprocess.check_output(["git", "show", "051f6d5:harness/" + names[-1]])
    )
    template = (PRIOR / "submit.sbatch").read_text()
    assert template.count("-u kv_full_prefix_precision.py") == 1
    (ROOT / "submit.sbatch").write_text(
        template.replace("-u kv_full_prefix_precision.py", "-u " + names[-1]).replace(
            "kv-precision", "kv-service"
        )
    )
    sums = [f"{digest(ROOT / n)}  {n}" for n in names] + [
        f"{h}  {n}" for n, h in manifest.items() if n.startswith("model/")
    ]
    (ROOT / "checksums").write_text("\n".join(sums) + "\n")
    copyfile(ROOT / "checksums", MANIFEST)


def report(stage=STAGE, seal_path=SEAL, manifest=MANIFEST, protocol=PROTOCOL):
    path = OUT / (stage + "-raw.json")
    raw = read(path)
    seal = read(seal_path)
    receipt = read(OUT / (stage + "-accounting.json"))
    sub = read(OUT / (stage + "-submission.json"))
    assert (
        raw["job"] == receipt["job"] == sub["job"]
        and "gres/gpu=1" in receipt["tres"].split(",")
        and "H100" in raw["device"]
    )
    assert receipt["state"] == "COMPLETED" and receipt["exit"] == "0:0"
    assert receipt["files"]["raw.json"] == digest(path) and receipt["files"][
        "inputs.sha256"
    ] == sub["checksums"] == digest(manifest)
    assert raw["design"] == digest(seal_path) and seal["protocol"] == digest(protocol)
    timed, controls, stopped = [], [], False
    for row, design in zip(raw["rows"], seal["rows"], strict=True):
        assert (row["id"], row["phase"]) == (design["id"], design["phase"])
        if stopped:
            assert row["status"] == "unvisited" and not row["workers"]
            continue
        assert row["status"] in ("control_failed", "complete")
        if row["status"] == "complete":
            assert len(row["workers"]) == 2
        for i, w in enumerate(row["workers"]):
            assert (
                not stopped
                and w["worker"] == i
                and w["prefix"] == design["workers"][i]["prefix"]
            )
            c = w["control"]
            assert len(c["logit_max"]) == 4 and set(c["cache_max"]) == {
                "prefix_keys",
                "prefix_values",
                "suffix_keys",
                "suffix_values",
            }
            largest = max([*c["logit_max"], *c["cache_max"].values()])
            assert c["passed"] == (largest == 0.0)
            controls.append(
                dict(
                    issue=design["issue"],
                    phase=row["phase"],
                    worker=i,
                    passed=c["passed"],
                    max_error=largest,
                )
            )
            if not c["passed"]:
                assert row["status"] == "control_failed" and "measurement" not in w
                stopped = True
                continue
            if row["phase"] == "qualification":
                assert "measurement" not in w
                continue
            assert (
                sum(x["passed"] for x in controls if x["phase"] == "qualification") == 6
            )
            m = w["measurement"]
            rounds = m["rounds"]
            assert (
                len(rounds) == 6
                and len(m["quality"]) == 4
                and 0 <= m["accepted"] <= 2048
            )
            xs = []
            for j, b in enumerate(rounds):
                assert b["order"] == (
                    ["prefix", "verified"]
                    if (i + j) % 2 == 0
                    else ["verified", "prefix"]
                )
                assert all(math.isfinite(t) and t > 0 for t in b["ms"].values())
                xs.append(b["ms"]["prefix"] - b["ms"]["verified"])
            times = {
                k: median(b["ms"][k] for b in rounds) for k in ("prefix", "verified")
            }
            timed.append(
                dict(
                    issue=design["issue"],
                    worker=i,
                    tool=design["tool"],
                    n=design["target_length"],
                    prefix=w["prefix"],
                    accepted=m["accepted"],
                    median_ms=times,
                    saved_ms=median(xs),
                    saving_range=[min(xs), max(xs)],
                    winning_rounds=sum(v > 0 for v in xs),
                    same_top=sum(q["same_top"] for q in m["quality"]),
                    max_kl=max(q["kl"] for q in m["quality"]),
                    mean_kl=mean(q["kl"] for q in m["quality"]),
                )
            )
    assert stopped or (len(controls) == 14 and len(timed) == 8)
    issue_means = (
        {
            r["issue"]: mean(x["saved_ms"] for x in timed if x["issue"] == r["issue"])
            for r in timed
        }
        if not stopped
        else {}
    )
    keep(
        OUT / (stage + "-results.json"),
        dict(
            design=digest(seal_path),
            raw=digest(path),
            job=raw["job"],
            gpu_seconds=receipt["gpu_seconds"],
            estimated_su=receipt["gpu_seconds"] / 72,
            stopped=stopped,
            controls=controls,
            timed=timed,
            issue_means=issue_means,
            mean_saved_ms=mean(issue_means.values()) if issue_means else None,
        ),
    )
    print(
        "controls",
        len(controls),
        "timed",
        len(timed),
        "stopped",
        stopped,
        "issue savings",
        issue_means,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "submit", "collect", "report"))
    a = p.parse_args().action
    if a == "prepare":
        prepare()
    elif a == "submit":
        assert digest(ROOT / "checksums") == digest(MANIFEST) and read(SEAL)[
            "protocol"
        ] == digest(PROTOCOL)
        submit(ROOT, STAGE, 6, publication=OUT)
    elif a == "collect":
        collect(ROOT, STAGE, SEAL, "service.json", publication=OUT)
    else:
        report()
