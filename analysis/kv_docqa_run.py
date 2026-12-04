"""Seal bounded Slurm allocations against cumulative 20-SU cap and copy receipts."""

import shlex
import shutil
import re
import sys
from pathlib import Path
from analysis.kv_docqa_inputs import WORK, PUB
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_device import ssh, scp
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_selective_work import TAU


def past():
    f = read(PUB / "frame.json")
    rows = f["rows"]
    tasks = []
    for r in rows:
        for s, v in r["sizes"].items():
            w = r["placement"]
            os = [x[0] for x in v["workers"]]
            if os[w] is not None:
                tasks.append(dict(i=r["i"], n=int(s), pre=r["pre"], orig=os, w=w))
    make("past", tasks, PUB / "frame.json")


def make(mode, tasks, seal):
    rows = read(PUB / "frame.json")["rows"]
    ids = {x["i"] for x in tasks} | {
        o for x in tasks for o in x["orig"] if o is not None
    }
    f = private_rows(WORK / "tokens.json.gz")
    assert digest(WORK / "tokens.json.gz") == read(PUB / "frame.json")["tokens"]
    views = {i: dict(tokens=f[i], start=rows[i]["start"]) for i in sorted(ids)}
    atomic_json(
        WORK / (mode + ".json.gz"),
        dict(views=views, tasks=tasks, tau=TAU, seal=digest(seal)),
    )


def submit(mode):
    root = Path(read(Path("results/kv/four_arm/submission.json"))["remote"])
    d = WORK / mode
    d.mkdir(exist_ok=True)
    assert not (d / "attempt").exists() and not (PUB / (mode + "-job.json")).exists()
    used = sum(
        read(PUB / (m + "-cost.json"))["su"]
        for m in {
            "past": [],
            "service": ["past"],
            "answer": ["past", "service"],
            "replicate": ["past", "service"],
        }[mode]
    )
    ngpu = 1 if mode == "replicate" else 2
    if mode == "answer" and (PUB / "replicate-cost.json").exists():
        used += read(PUB / "replicate-cost.json")["su"]
    if mode == "replicate" and (PUB / "answer-cost.json").exists():
        used += read(PUB / "answer-cost.json")["su"]
    if mode == "replicate":
        seconds = 60
    elif mode == "answer":
        seconds = read(PUB / "answers-panel.json")["seconds"]
        assert seconds in (120, 180)
    else:
        seconds = 360 if mode == "past" else 60 * min(10, int((20 - used) * 36 // 60))
    assert seconds > 30 and used + seconds * ngpu / 72 <= 20
    base = WORK.parent / "pilot"
    lines = []
    for line in (base / "checksums").read_text().splitlines():
        h, k = line.split("  ")
        if k.startswith("model/"):
            lines.append(line)
        elif k.endswith(".py") and k != "kv_four_arm_receiver.py":
            assert digest(base / k) == h
            shutil.copyfile(base / k, d / k)
            lines.append(line)
    for name in [
        "kv_scale_receiver.py",
        "kv_four_arm_quality.py",
        "kv_docqa_device.py",
    ]:
        shutil.copyfile(Path("harness") / name, d / name)
    shutil.copyfile(WORK / (mode + ".json.gz"), d / "packet.json.gz")
    script = (
        (base / "kv_four_arm_pilot.sbatch")
        .read_text()
        .replace("00:03:00", f"00:{seconds // 60:02}:{seconds % 60:02}")
        .replace("kv-four-pilot", "kv-docqa-" + mode)
        .replace("kv_four_arm_receiver.py", "kv_docqa_device.py " + mode)
    )
    if mode == "replicate":
        script = script.replace("gpus-per-node=2", "gpus-per-node=1").replace(
            "cpus-per-task=8", "cpus-per-task=4"
        )
    (d / "submit.sbatch").write_text(script)
    lines += [
        digest(d / f) + "  " + f
        for f in [
            "packet.json.gz",
            "submit.sbatch",
            "kv_scale_receiver.py",
            "kv_four_arm_quality.py",
            "kv_docqa_device.py",
        ]
    ]
    (d / "checksums").write_text("\n".join(lines) + "\n")
    remote = ssh(
        "mktemp -d " + shlex.quote(str(root.parent / ("docqa-" + mode + "-XXXXXXXX")))
    )
    scp([*sorted(d.iterdir()), "nano5:" + remote + "/"])
    (d / "attempt").write_text(remote + "\n")
    ssh(
        "cd "
        + shlex.quote(remote)
        + " && ln -s "
        + shlex.quote(str(root / "model"))
        + " model && sbatch --parsable submit.sbatch > job-id",
        timeout=180,
    )
    receipt(mode)


def receipt(mode):
    d = WORK / mode
    remote = (d / "attempt").read_text().strip()
    job = ssh("cat " + shlex.quote(remote + "/job-id"))
    assert job.isdigit(), "submission receipt pending"
    mm, ss = map(
        int,
        re.search(r"--time=00:(\d+):(\d+)", (d / "submit.sbatch").read_text()).groups(),
    )
    seconds = mm * 60 + ss
    keep(
        PUB / (mode + "-job.json"),
        dict(
            job=job,
            remote=remote,
            seconds=seconds,
            inputs=digest(d / "checksums"),
            packet=digest(d / "packet.json.gz"),
        ),
    )
    shutil.copyfile(d / "checksums", PUB / (mode + "-inputs.sha256"))
    print(mode, job, remote, flush=True)


def collect(mode):
    s = read(PUB / (mode + "-job.json"))
    j = s["job"]
    d = WORK / mode
    acct = ssh(
        "sacct -X -n -P -j " + j + " -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    print(acct, flush=True)
    ngpu = 1 if mode == "replicate" else 2
    recovered = mode == "replicate" and acct[:2] == [j, "TIMEOUT"]
    assert (
        recovered or acct[:3] == [j, "COMPLETED", "0:0"]
    ) and f"gres/gpu={ngpu}" in acct[4].split(",")
    for name in ["result.json", "checksums", "slurm-" + j + ".log"]:
        scp(["nano5:" + s["remote"] + "/" + name, d / name])
    assert digest(d / "checksums") == s["inputs"]
    raw = read(d / "result.json")["cards"]
    seal = digest(
        PUB
        / {
            "past": "frame.json",
            "service": "execution.json",
            "answer": "answers-panel.json",
            "replicate": "replicate-panel.json",
        }[mode]
    )
    assert {c["rank"] for c in raw} == set(range(ngpu)) and len(
        {c["uuid"] for c in raw}
    ) == ngpu
    assert all(
        c["job"] == j
        and c["mode"] == mode
        and c["seal"] == seal
        and "H100" in c["device"]
        for c in raw
    )
    if recovered:
        tasks = read(PUB / "replicate-panel.json")["tasks"]
        assert [(r["i"], r["n"]) for r in raw[0]["rows"]] == [
            (r["i"], r["n"]) for r in tasks
        ]
        assert all(
            {int(k) for k in r["ms"]} == set(t["choices"].values())
            and all(len(v) == 2 for v in r["ms"].values())
            for r, t in zip(raw[0]["rows"], tasks, strict=True)
        )
    if mode != "answer":
        shutil.copyfile(d / "result.json", PUB / (mode + "-raw.json"))
    keep(
        PUB / (mode + "-cost.json"),
        dict(
            accounting=acct, su=int(acct[3]) * ngpu / 72, raw=digest(d / "result.json")
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "past":
        past()
    else:
        {"submit": submit, "collect": collect, "receipt": receipt}[sys.argv[1]](
            sys.argv[2]
        )
