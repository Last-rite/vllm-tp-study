"""Analyze the frozen actions on two card mappings and keep card-specific control failures visible."""

from pathlib import Path
from statistics import mean, median
import math
from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_device import scp, ssh

PUB = Path("results/kv/four_arm")


def collect():
    s = read(PUB / "submission.json")
    job, remote = s["job"], s["remote"]
    line = ssh(
        f"sacct -X -j {job} -n -P -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).splitlines()
    assert len(line) == 1
    jid, state, exitcode, elapsed, tres = line[0].split("|")
    assert (jid, state, exitcode) == (
        job,
        "COMPLETED",
        "0:0",
    ) and "gres/gpu=2" in tres.split(",")
    for source, dest in (
        ("pilot.json", "raw.json"),
        (f"slurm-{job}.log", "slurm.log"),
        ("checksums", "remote-inputs.sha256"),
    ):
        target = PUB / dest
        if not target.exists():
            temp = target.with_suffix(".download")
            scp(["nano5:" + remote + "/" + source, temp])
            temp.replace(target)
    assert (
        s["inputs"]
        == digest(PUB / "remote-inputs.sha256")
        == digest(PUB / "inputs.sha256")
    )
    keep(
        PUB / "accounting.json",
        dict(
            job=jid,
            state=state,
            exit=exitcode,
            seconds=int(elapsed),
            tres=tres,
            su=int(elapsed) * 2 / 72,
            raw=digest(PUB / "raw.json"),
        ),
    )


def analyze():
    design = read(PUB / "decisions.json")
    data = read(PUB / "raw.json")
    s = read(PUB / "submission.json")
    acct = read(PUB / "accounting.json")
    assert acct["job"] == data["job"] == s["job"] and acct["raw"] == digest(
        PUB / "raw.json"
    )
    assert (
        data["design"] == s["design"] == digest(PUB / "decisions.json")
        and len(set(data["uuids"])) == 2
    )
    assert all("H100" in name for name in data["gpus"])
    cases = {r["issue"]: r for r in design["rows"]}
    indexed = {}
    unresolved = []
    for card, observations in enumerate(data["cards"]):
        assert len(observations) == len(cases) * 2
        for r in observations:
            i, w = r["issue"], r["worker"]
            key = (i, w, card)
            assert key not in indexed and r["prefix"] == cases[i]["prefixes"][w]
            chk = r["control"]
            assert chk["passed"] == all(
                v == 0 for v in [*chk["cache_max"].values(), *chk["logit_max"]]
            )
            if not chk["passed"]:
                unresolved.append(key)
            else:
                measure = r["measurement"]
                kinds = (
                    {"prefix", "verified"}
                    if w == cases[i]["donor_worker"]
                    else {"prefix"}
                )
                assert len(measure["rounds"]) == 6
                assert all(
                    set(x["ms"]) == kinds
                    and all(math.isfinite(t) and t > 0 for t in x["ms"].values())
                    for x in measure["rounds"]
                )
            indexed[key] = r
    out = []
    for i, case in cases.items():
        item = dict(issue=i, actions=case["actions"])
        rows = [indexed[i, w, c] for w in (0, 1) for c in (0, 1)]
        if any(not r["control"]["passed"] for r in rows):
            item["unresolved"] = True
            out.append(item)
            continue
        item["ordinary_teacher_agreement"] = (
            len({tuple(r["teacher"]) for r in rows}) == 1
        )
        hot = case["donor_worker"]
        item["top_matches_by_card"] = [
            [q["same_top"] for q in indexed[i, hot, c]["measurement"]["quality"]]
            for c in (0, 1)
        ]
        times = {}
        for policy, a in case["actions"].items():
            w = a // 2
            times[policy] = [
                median(
                    z["ms"]["verified" if a % 2 else "prefix"]
                    for z in indexed[i, w, w ^ flip]["measurement"]["rounds"]
                )
                for flip in (0, 1)
            ]
        item["ms_by_mapping"] = times
        item["savings_ms"] = {
            f"{new}_vs_{old}": [a - b for a, b in zip(times[old], times[new])]
            for old, new in (
                ("A_star", "C"),
                ("A_plus", "B"),
                ("A_star", "A_plus"),
                ("B", "C"),
            )
        }
        out.append(item)
    means = (
        {}
        if unresolved
        else {
            pair: mean(mean(i["savings_ms"][pair]) for i in out)
            for pair in out[0]["savings_ms"]
        }
    )
    keep(
        PUB / "results.json",
        dict(
            job=s["job"],
            design=data["design"],
            issues=out,
            total_controls=len(indexed),
            failed_controls=unresolved,
            mean_savings_ms=means,
            mean_service_ms={}
            if unresolved
            else {
                arm: mean(mean(i["ms_by_mapping"][arm]) for i in out)
                for arm in out[0]["actions"]
            },
        ),
    )


if __name__ == "__main__":
    import sys

    if "--collect" in sys.argv:
        collect()
    analyze()
