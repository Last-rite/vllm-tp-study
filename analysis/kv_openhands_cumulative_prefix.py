"""Select and measure the marginal value of verified interior reuse after an exact prefix hit."""

import argparse
import shlex
from pathlib import Path
from shutil import copyfile
from statistics import mean, median

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_output_quality import collect, submit
from analysis.kv_openhands_inputs import OUT, load
from analysis.kv_openhands_replay import key
from analysis.kv_overnight_device import ssh, scp
from analysis.kv_overnight_screen import PRIVATE, atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_selective_work import TAU

STAGE = "openhands-cumulative-prefix"
ROOT = PRIVATE / STAGE
BASE = PRIVATE / "openhands-confirm-focal1"
SEAL = OUT / (STAGE + "-design.json")
PROTOCOL = OUT / "cumulative-prefix-protocol.md"
CENSUS = OUT / "full-census.json"
FRAMES = [OUT / "natural-ordered-frame.json", OUT / "rereads.json"]
N = 2048
LIMIT = 12288


def prepare():
    banned = {r["tag"] for f in FRAMES for r in read(f)["rows"]}
    groups = [g for g in read(CENSUS)["rows"] if g["layout"] == "append"]
    dual = [r for g in groups for r in g["dual_rows"]]
    close = [
        r
        for r in dual
        if abs(r["worker_prefix"][0] - r["worker_prefix"][1]) <= N
        and abs(r["gap_ms"]) <= 4
    ]
    archive = {}
    roster, cases = [], {}
    for r in close:
        issue = r["issue"]
        if issue not in archive:
            archive[issue] = {m["record"]: (m, ids) for m, ids in load(issue)}

        def view(ref, origin):
            src, turn = ref
            m, ids = archive[issue][src]
            end, _, lo, hi = m["turns"][turn]
            assert 0 <= lo and hi - lo >= N + 32 and lo + N <= end - 32
            assert key(ids[lo : lo + N].tobytes()).hex() == r["unit"]
            return dict(tokens=ids[: lo + N if origin else end].tolist(), start=lo)

        target = view((r["source_row"], r["turn"]), False)
        workers = [
            dict(prefix=p, origin=view(h[0], True))
            for p, h in zip(
                r["worker_prefix"], r["origin_and_prior_by_worker"], strict=True
            )
        ]
        assert (
            len(target["tokens"]) == r["N"] and target["start"] == r["candidate_start"]
        )
        for w in workers:
            o = w["origin"]
            assert 0 < w["prefix"] <= target["start"]
            assert (
                o["tokens"][o["start"] :]
                == target["tokens"][target["start"] : target["start"] + N]
            )
        eligible = (
            issue not in banned
            and max([r["N"]] + [len(w["origin"]["tokens"]) for w in workers]) <= LIMIT
        )
        id_ = fingerprint(
            "cumulative-prefix-arrival-v1", issue, r["source_row"], r["turn"]
        )
        row = dict(
            id=id_,
            issue=issue,
            repo=issue.rsplit("-", 1)[0],
            source_row=r["source_row"],
            turn=r["turn"],
            target_length=r["N"],
            start=target["start"],
            target=token_hash(target["tokens"]),
            tool=r["tool"],
            unit=r["unit"],
            gap_ms=r["gap_ms"],
            workers=[
                dict(
                    prefix=w["prefix"],
                    donor_length=len(w["origin"]["tokens"]),
                    donor_start=w["origin"]["start"],
                    origin=token_hash(w["origin"]["tokens"]),
                )
                for w in workers
            ],
            earlier_panel_issue=issue in banned,
            eligible=eligible,
        )
        roster.append(row)
        if eligible:
            cases[id_] = dict(id=id_, target=target, workers=workers, length=N)
    first = {}
    for r in sorted(
        roster, key=lambda r: fingerprint("cumulative-prefix-within-issue-v1", r["id"])
    ):
        if r["eligible"]:
            first.setdefault(r["issue"], r)
    chosen = {}
    for r in sorted(
        first.values(),
        key=lambda r: fingerprint("cumulative-prefix-across-issues-v1", r["issue"]),
    ):
        chosen.setdefault(r["repo"], r)
        if len(chosen) == 4:
            break
    rows = list(chosen.values())
    assert len(rows) == 4 and len({r["id"] for r in roster}) == len(roster)
    keep(
        SEAL,
        dict(
            protocol=digest(PROTOCOL),
            census=digest(CENSUS),
            prior_frames={f.name: digest(f) for f in FRAMES},
            counts=dict(
                arrivals=sum(g["counts"]["arrivals"] for g in groups),
                dual=len(dual),
                dual_issues=len({r["issue"] for r in dual}),
                close=len(close),
                close_issues=len({r["issue"] for r in close}),
                unseen=sum(not r["earlier_panel_issue"] for r in roster),
                eligible=len(cases),
                eligible_issues=len(first),
            ),
            tau=TAU,
            roster=roster,
            rows=rows,
        ),
    )
    packet = dict(design=digest(SEAL), tau=TAU, cases=[cases[r["id"]] for r in rows])
    ROOT.mkdir(exist_ok=True, parents=True)
    if (ROOT / "attempt").exists():
        assert private_rows(ROOT / "probe.json.gz") == packet
        return
    atomic_json(ROOT / "probe.json.gz", packet)
    names = [
        "probe.json.gz",
        "submit.sbatch",
        "kv_executor.py",
        "kv_packed_prefill.py",
        "kv_anchor_attention.py",
        "kv_cumulative_prefix.py",
    ]
    copyfile(BASE / "kv_executor.py", ROOT / "kv_executor.py")
    for name in names[3:]:
        copyfile(Path("harness") / name, ROOT / name)
    template = (BASE / "submit.sbatch").read_text()
    assert template.count("kv_anchor_service.py") == 1
    (ROOT / "submit.sbatch").write_text(
        template.replace("kv_anchor_service.py", "kv_cumulative_prefix.py")
    )
    weights = [
        x for x in (BASE / "checksums").read_text().splitlines() if "  model/" in x
    ]
    manifest = "\n".join([f"{digest(ROOT / n)}  {n}" for n in names] + weights) + "\n"
    (ROOT / "checksums").write_text(manifest)
    (OUT / (STAGE + "-inputs.sha256")).write_text(manifest)


def collect_stop():
    """Preserve a stopped numerical-control pilot, including the unmeasured alternatives."""
    job = (ROOT / "job").read_text().strip()
    remote = shlex.quote((ROOT / "remote").read_text().strip())
    sub = read(OUT / (STAGE + "-submission.json"))
    assert job.isdigit() and job == sub["job"]
    fields = ssh(
        "sacct -n -X -j "
        + job
        + " --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P"
    ).split("|")
    assert fields[:3] == [job, "FAILED", "1:0"] and "gres/gpu=1" in fields[4].split(",")
    filenames = ["prefix.json", "slurm-" + job + ".log"]
    shas = ssh("cd " + remote + " && sha256sum " + " ".join(filenames)).splitlines()
    local = [OUT / (STAGE + "-partial.json"), OUT / (STAGE + "-" + job + ".txt")]
    for source, line, dest in zip(filenames, shas, local, strict=True):
        expected, name = line.split()
        assert name == source
        scp(["nano5:" + (ROOT / "remote").read_text().strip() + "/" + source, dest])
        assert digest(dest) == expected
    raw = read(local[0])
    assert (
        raw["job"] == job and raw["design"] == digest(SEAL) and "H100" in raw["device"]
    )
    assert "Prefix/dense correctness control failed" in local[1].read_text()
    assert sub["checksums"] == digest(OUT / (STAGE + "-inputs.sha256"))
    keep(
        OUT / (STAGE + "-stopped-accounting.json"),
        dict(
            job=job,
            state=fields[1],
            exit=fields[2],
            gpu_seconds=int(fields[3]),
            estimated_su=int(fields[3]) / 72,
            tres=fields[4],
            files={p.name: digest(p) for p in local},
            inputs=sub["checksums"],
        ),
    )


def stopped_report():
    seal = read(SEAL)
    data = read(OUT / (STAGE + "-partial.json"))
    receipt = read(OUT / (STAGE + "-stopped-accounting.json"))
    assert receipt["job"] == data["job"] and receipt["files"][
        STAGE + "-partial.json"
    ] == digest(OUT / (STAGE + "-partial.json"))
    assert data["design"] == digest(SEAL) and seal["protocol"] == digest(PROTOCOL)
    summary = []
    failed = 0
    for i, r in enumerate(data["rows"]):
        case = seal["rows"][i]
        assert r["id"] == case["id"]
        for j, w in enumerate(r["workers"]):
            assert w["worker"] == j and w["prefix"] == case["workers"][j]["prefix"]
            q = w["quality"]
            assert set(q) == {"dense", "prefix", "forced_fresh", "combined"} and all(
                len(v) == 4 for v in q.values()
            )
            assert all(v["max_abs"] == 0 and v["same_top"] for v in q["dense"])
            failures = {
                name: [
                    pos
                    for pos, v in enumerate(q[name])
                    if not (v["same_top"] and v["max_abs"] <= 0.5)
                ]
                for name in ("prefix", "forced_fresh")
            }
            assert w["control_passed"] == bool(not any(failures.values()))
            if not w["control_passed"]:
                failed += 1
                assert (i, j) == (
                    len(data["rows"]) - 1,
                    len(r["workers"]) - 1,
                ) and "timing" not in w
            summary.append(
                dict(
                    issue=case["issue"],
                    worker=j,
                    prefix=w["prefix"],
                    n=case["target_length"],
                    accepted=w["accepted"],
                    failing_positions=failures,
                    timed="timing" in w,
                    quality=q,
                )
            )
    assert failed == 1
    keep(
        OUT / (STAGE + "-stopped-results.json"),
        dict(
            design=data["design"],
            job=data["job"],
            worker_alternatives_planned=len(seal["rows"]) * 2,
            timed=sum(r["timed"] for r in summary),
            observations=summary,
            estimated_su=receipt["estimated_su"],
        ),
    )


def report():
    seal = read(SEAL)
    rawfile = OUT / (STAGE + "-raw.json")
    job = read(OUT / (STAGE + "-accounting.json"))
    sub = read(OUT / (STAGE + "-submission.json"))
    data = read(rawfile)
    assert (
        job["job"] == data["job"] == sub["job"]
        and job["exit"] == "0:0"
        and job["state"] == "COMPLETED"
    )
    assert job["files"]["raw.json"] == digest(rawfile) and job["files"][
        "inputs.sha256"
    ] == sub["checksums"] == digest(OUT / (STAGE + "-inputs.sha256"))
    assert (
        data["design"] == digest(SEAL)
        and seal["protocol"] == digest(PROTOCOL)
        and "H100" in data["device"]
        and "gres/gpu=1" in job["tres"].split(",")
    )
    rows = []
    for r, meta in zip(data["rows"], seal["rows"], strict=True):
        assert r["id"] == meta["id"] and len(r["workers"]) == 2
        for i, (w, design) in enumerate(
            zip(r["workers"], meta["workers"], strict=True)
        ):
            assert (w["worker"], w["prefix"], w["control_passed"]) == (
                i,
                design["prefix"],
                True,
            )
            assert all(
                len(v) == 6 and all(x > 0 for x in v) for v in w["timing"].values()
            )
            assert 0 <= w["accepted"] <= N
            t = w["timing"]
            comparisons = {}
            for a, b in (("dense", "prefix"), ("prefix", "combined")):
                paired = [x - y for x, y in zip(t[a], t[b], strict=True)]
                comparisons[a + "_minus_" + b] = dict(
                    median=median(paired),
                    range=[min(paired), max(paired)],
                    positive=sum(v > 0 for v in paired),
                )
            assert all(len(v) == 4 for v in w["quality"].values())
            assert all(
                q["same_top"] and q["max_abs"] <= 0.5
                for name in ("prefix", "forced_fresh")
                for q in w["quality"][name]
            )
            q = w["quality"]["combined"]
            rows.append(
                dict(
                    issue=meta["issue"],
                    worker=i,
                    n=meta["target_length"],
                    prefix=w["prefix"],
                    accepted=w["accepted"],
                    times_ms={k: median(v) for k, v in t.items()},
                    paired_ms=comparisons,
                    agreement=sum(x["same_top"] for x in q),
                    max_abs=max(x["max_abs"] for x in q),
                    mean_kl=mean(x["kl"] for x in q),
                )
            )
    contrasts = {
        k: dict(
            mean_paired_median_ms=mean(x["paired_ms"][k]["median"] for x in rows),
            worker_wins=sum(x["paired_ms"][k]["median"] > 0 for x in rows),
        )
        for k in rows[0]["paired_ms"]
    }
    keep(
        OUT / (STAGE + "-results.json"),
        dict(
            job=job["job"],
            raw=digest(rawfile),
            design=digest(SEAL),
            gpu_seconds=job["gpu_seconds"],
            estimated_su=job["gpu_seconds"] / 72,
            contrasts=contrasts,
            rows=rows,
        ),
    )
    print(contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "prepare",
            "submit",
            "collect",
            "report",
            "collect-stop",
            "stopped-report",
        ),
    )
    action = p.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "submit":
        assert digest(ROOT / "checksums") == digest(
            OUT / (STAGE + "-inputs.sha256")
        ) and read(SEAL)["protocol"] == digest(PROTOCOL)
        submit(ROOT, STAGE, 5, publication=OUT)
    elif action == "collect":
        collect(ROOT, STAGE, SEAL, "prefix.json", publication=OUT)
    elif action == "collect-stop":
        collect_stop()
    elif action == "stopped-report":
        stopped_report()
    else:
        report()
