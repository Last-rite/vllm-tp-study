"""Collect a SHA-verified Nsight report and attribute correlated GPU kernels to prefill paths."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import shlex
import shutil
import sqlite3
import subprocess
import sys
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_device import scp, ssh

PUB = Path("results/kv/four_arm")
PILOT = Path("../kv-four-arm-work/pilot")
WORK = PILOT.parent / "profile"


def prepare():
    changed = [
        r
        for r in read(PUB / "decisions.json")["rows"]
        if r["actions"]["A_plus"] != r["actions"]["B"]
    ]
    assert len(changed) == 1
    WORK.mkdir(exist_ok=True)
    (WORK / "case-id").write_text(changed[0]["issue"] + "\n")
    lines = []
    for line in (PILOT / "checksums").read_text().splitlines():
        h, n = line.split("  ")
        if n.startswith("model/"):
            lines.append(line)
        elif n not in ("kv_four_arm_pilot.sbatch", "kv_four_arm_receiver.py"):
            assert h == digest(PILOT / n)
            shutil.copyfile(PILOT / n, WORK / n)
            lines.append(line)
    cmd = "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --output=placement ../reference-env/bin/python -u kv_four_arm_profile.py"
    script = (
        (PILOT / "kv_four_arm_pilot.sbatch")
        .read_text()
        .replace("cpus-per-task=8", "cpus-per-task=4")
        .replace("gpus-per-node=2", "gpus-per-node=1")
        .replace("kv-four-pilot", "kv-four-nsys")
        .replace("00:03:00", "00:02:00")
        .replace(
            "../reference-env/bin/python -u kv_four_arm_receiver.py",
            "module load cuda/12.6\nnsys --version\n"
            + cmd
            + "\nsha256sum placement.nsys-rep profile.json > output-hashes",
        )
    )
    (WORK / "submit.sbatch").write_text(script)
    shutil.copyfile("harness/kv_four_arm_profile.py", WORK / "kv_four_arm_profile.py")
    lines.extend(
        digest(WORK / n) + "  " + n
        for n in ("submit.sbatch", "kv_four_arm_profile.py", "case-id")
    )
    (WORK / "checksums").write_text("\n".join(lines) + "\n")
    keep(
        PUB / "profile-design.json",
        dict(
            issue=changed[0]["issue"],
            inputs=digest(WORK / "checksums"),
            decisions=digest(PUB / "decisions.json"),
            selection="only A+ to B switch",
        ),
    )


def submit():
    assert not (WORK / "attempt").exists()
    s = read(PUB / "submission.json")
    remote = ssh(
        "mktemp -d " + shlex.quote(str(Path(s["remote"]).parent / "four-nsys-XXXXXXXX"))
    )
    scp([*[p for p in WORK.iterdir() if p.is_file()], "nano5:" + remote + "/"])
    (WORK / "attempt").write_text(remote + "\n")
    job = ssh(
        "cd "
        + shlex.quote(remote)
        + " && ln -s "
        + shlex.quote(s["remote"] + "/model")
        + " model && sbatch --parsable submit.sbatch > submitted-id && cat submitted-id"
    )
    assert job.isdigit()
    keep(
        PUB / "profile-submission.json",
        dict(remote=remote, job=job, design=digest(PUB / "profile-design.json")),
    )
    print(job, flush=True)


def collect():
    s = read(PUB / "profile-submission.json")
    job, remote = s["job"], s["remote"]
    a = ssh(
        f"sacct -X -n -P -j {job} -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    assert a[:3] == [job, "COMPLETED", "0:0"] and "gres/gpu=1" in a[4].split(",")
    for name in (
        "output-hashes",
        "placement.nsys-rep",
        "profile.json",
        "checksums",
        f"slurm-{job}.log",
    ):
        scp(["nano5:" + remote + "/" + name, WORK / name])
    d = read(PUB / "profile-design.json")
    assert s["design"] == digest(PUB / "profile-design.json") and d["inputs"] == digest(
        WORK / "checksums"
    )
    for line in (WORK / "output-hashes").read_text().splitlines():
        h, n = line.split("  ")
        assert digest(WORK / n) == h
    raw = read(WORK / "profile.json")
    assert (
        raw["job"] == job
        and raw["issue"] == d["issue"]
        and raw["design"] == d["decisions"]
    )
    db = WORK / "placement.sqlite"
    if not db.exists():
        subprocess.run(
            [
                "nsys",
                "export",
                "--type",
                "sqlite",
                "--output",
                str(db),
                str(WORK / "placement.nsys-rep"),
            ],
            check=True,
        )
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as cx:
        names = dict(cx.execute("select id,value from StringIds"))
        bounds = defaultdict(list)
        for x, y, tid, t, n in cx.execute(
            "select start,end,globalTid,text,textId from NVTX_EVENTS where end is not null"
        ):
            label = t or names.get(n, "")
            if label.startswith(("arm/", "stage/", "layer/")):
                bounds[tid].append((x, y, label))
        launches = {}
        for tbl in ("CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_RUNTIME"):
            if not cx.execute(
                "select 1 from sqlite_master where name=?", (tbl,)
            ).fetchone():
                continue
            for cid, tid, t in cx.execute(
                "select correlationId,globalTid,start from " + tbl
            ):
                match = [s for x, y, s in bounds[tid] if x <= t < y]
                arm = next((s for s in match if s.startswith("arm/")), None)
                if arm:
                    layer = next((s for s in match if s.startswith("layer/")), None)
                    phase = (
                        (
                            "lower"
                            if int(layer.split("/")[1]) < raw["first_upper"]
                            else "upper"
                        )
                        if layer
                        else next(
                            (s for s in match if s.startswith("stage/")),
                            "outside_layers",
                        )
                    )
                    launches[cid] = (arm, phase)
        ms = defaultdict(Counter)
        calls = Counter()
        missed = 0
        for cid, duration in cx.execute(
            "select correlationId,end-start from CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            if cid not in launches:
                missed += 1
                continue
            arm, part = launches[cid]
            ms[arm][part] += duration * 1e-6
            calls[arm] += 1
    assert missed == 0 and len(ms) == 6
    summary = {}
    for arm in ["router_ordinary", "donor_ordinary", "joint_verify"]:
        keys = [f"arm/{arm}/{i}" for i in (0, 1)]
        summary[arm] = dict(
            mean_kernel_ms=mean(sum(ms[k].values()) for k in keys),
            mean_launches=mean(calls[k] for k in keys),
            phase_kernel_ms={
                p: mean(ms[k][p] for k in keys)
                for p in sorted(set.union(*(set(ms[k]) for k in keys)))
            },
        )
    keep(
        PUB / "profile-results.json",
        dict(
            raw=raw,
            job=job,
            accounting=a,
            su=int(a[3]) / 72,
            arms=summary,
            unattributed_kernels=missed,
            report_sha256=digest(WORK / "placement.nsys-rep"),
            report=str(WORK / "placement.nsys-rep"),
        ),
    )


if __name__ == "__main__":
    {"prepare": prepare, "submit": submit, "collect": collect}[sys.argv[1]]()
