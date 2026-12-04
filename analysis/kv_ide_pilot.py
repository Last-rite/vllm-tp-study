"""Seal the IDE pilot, stage a single bounded job, and retrieve its receipts."""

from collections import Counter
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import shlex
import shutil
import sys

from analysis.kv_cache_residency import digest, read
from analysis.kv_ide_policy_screen import screen_session
from analysis.kv_ide_screen import OUT as SCREEN, WORK
from analysis.kv_local_mode_transfer import LOCK
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_device import ssh, scp
from analysis.kv_scale_frame import PILOT
from analysis.kv_selective_work import TAU
from analysis.kv_trust_inputs import GATE

OUT = Path("results/kv/ide_gpu_pilot")
STAGE = WORK / "gpu-pilot"
BASE = Path("../kv-four-arm-work/docqa/replicate")


def order(*values):
    return hashlib.sha256(json.dumps(["ide-pilot-v1", *values]).encode()).hexdigest()


def prepare():
    STAGE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    trace = WORK / "crowd-python-discovery.jsonl.gz"
    frozen = read(SCREEN / "text-policy.json")
    assert digest(trace) == frozen["trace"] and digest(LOCK) == frozen["fit"]
    switches = read(SCREEN / "switches-affinity.json")
    assert len(switches) == 71 and all(r["span"] == 512 for r in switches)
    expected = {(r["session"], r["sequence"]): r for r in switches}
    focal_sessions = {s for s, _ in expected}
    census = read(SCREEN / "discovery.json")["crowd_sessions"]
    other = sorted(
        (
            r["source"]
            for r in census
            if r["arrivals"] and r["source"] not in focal_sessions
        ),
        key=lambda s: order("control-session", s),
    )[:10]
    sessions = focal_sessions | set(other)
    base = read(PILOT / "decisions.json")
    model = read(LOCK)["models"]["text"]
    threshold = read(GATE)["threshold"]
    tasks, views = [], {}
    with gzip.open(trace, "rt") as f:
        for s, stream in groupby(map(json.loads, f), lambda r: r["session"]):
            if s not in sessions:
                continue
            rows = {r["sequence"]: r for r in stream}
            controls = [i for i in rows if (s, i) not in expected]
            chosen = min(controls, key=lambda i: order("agreement", s, i))

            def observe(i, pre, local, joint, origins):
                if (s, i) not in expected and i != chosen:
                    return
                r = rows[i]
                if i == chosen:
                    assert local == joint
                    group = "agreement"
                else:
                    a = expected[s, i]
                    assert [pre, local, joint, origins] == [
                        a["pre"],
                        a["local"],
                        a["joint"],
                        [tuple(x) if x else None for x in a["donors"]],
                    ]
                    assert pre == [0, 0] and joint % 2 == 1 and local // 2 != joint // 2
                    group = "verify_to_verify" if local % 2 else "ordinary_to_verify"

                def view(j):
                    z = rows[j]
                    k = f"{s}/{j}"
                    views[k] = dict(tokens=z["tokens"], start=z["right_start"])
                    return k

                key = view(i)
                donors = [None, None]
                for a in (local, joint):
                    if a % 2:
                        w = a // 2
                        j = origins[w][0]
                        old = rows[j]
                        lo = r["right_start"]
                        start = old["right_start"]
                        assert (
                            j < i and old["file_key"] == r["file_key"] and pre[w] <= lo
                        )
                        assert lo + 512 + 32 <= len(r["tokens"])
                        assert (
                            old["tokens"][start : start + 512]
                            == r["tokens"][lo : lo + 512]
                        )
                        donors[w] = view(j)
                tasks.append(
                    dict(
                        id=key,
                        group=group,
                        pre=pre,
                        local=local,
                        joint=joint,
                        origins=donors,
                    )
                )

            screen_session(rows.values(), s, model, base, threshold, True, [], observe)
    assert Counter(r["group"] for r in tasks) == {
        "agreement": 20,
        "ordinary_to_verify": 43,
        "verify_to_verify": 28,
    }
    tasks.sort(key=lambda r: order("timing", r["id"]))
    keep(
        OUT / "panel.json",
        dict(
            protocol=digest(Path("docs/KV_IDE_GPU_PILOT.md")),
            trace=digest(trace),
            switches=digest(SCREEN / "switches-affinity.json"),
            tasks=tasks,
            arrivals=6410,
            rounds=3,
            tau=TAU,
        ),
    )
    packet = dict(tasks=tasks, views=views, tau=TAU, seal=digest(OUT / "panel.json"))
    with (
        (STAGE / "packet.json.gz").open("wb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as f,
    ):
        f.write(json.dumps(packet, separators=(",", ":")).encode())
    lines = []
    for line in (BASE / "checksums").read_text().splitlines():
        h, k = line.split("  ")
        if k.startswith("model/"):
            lines.append(line)
        elif k.endswith(".py") and k != "kv_docqa_device.py":
            assert digest(BASE / k) == h
            shutil.copyfile(BASE / k, STAGE / k)
            lines.append(line)
    name = "kv_ide_device.py"
    shutil.copyfile(Path("harness") / name, STAGE / name)
    script = (
        (BASE / "submit.sbatch")
        .read_text()
        .replace("--time=00:01:00", "--time=00:06:00")
        .replace("--gpus-per-node=1", "--gpus-per-node=2")
        .replace("--cpus-per-task=4", "--cpus-per-task=8")
        .replace("kv-docqa-replicate", "kv-ide-pilot")
        .replace("kv_docqa_device.py replicate", name)
    )
    assert (
        "--time=00:06:00" in script
        and "--gpus-per-node=2" in script
        and name in script
        and "--partition=dev" in script
    )
    (STAGE / "submit.sbatch").write_text(script)
    for k in ["packet.json.gz", name, "submit.sbatch"]:
        lines.append(digest(STAGE / k) + "  " + k)
    (STAGE / "checksums").write_text("\n".join(lines) + "\n")
    print(
        "sealed",
        len(tasks),
        "requests",
        len(views),
        "views",
        digest(OUT / "panel.json"),
    )


def submit():
    assert not (STAGE / "attempt").exists() and not (OUT / "job.json").exists()
    root = Path(read(Path("results/kv/four_arm/submission.json"))["remote"])
    dst = ssh("mktemp -d " + shlex.quote(str(root.parent / "ide-placement-XXXXXXXX")))
    scp([*sorted(STAGE.iterdir()), "nano5:" + dst + "/"])
    (STAGE / "attempt").write_text(dst + "\n")
    job = ssh(
        "cd "
        + shlex.quote(dst)
        + " && ln -s "
        + shlex.quote(str(root / "model"))
        + " model && sbatch --parsable submit.sbatch > job-id && cat job-id",
        timeout=60,
    )
    assert job.isdigit()
    keep(
        OUT / "job.json",
        dict(
            job=job,
            remote=dst,
            seconds=360,
            gpus=2,
            inputs=digest(STAGE / "checksums"),
            seal=digest(OUT / "panel.json"),
        ),
    )
    shutil.copyfile(STAGE / "checksums", OUT / "inputs.sha256")
    print("submitted", job, dst, flush=True)


def collect():
    job = read(OUT / "job.json")
    j = job["job"]
    receipt = ssh(
        "sacct -X -n -P -j " + j + " -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    print(receipt)
    assert receipt[0] == j and receipt[1] not in (
        "PENDING",
        "RUNNING",
        "CONFIGURING",
        "COMPLETING",
    )
    assert "gres/gpu=2" in receipt[4].split(",")
    keep(OUT / "cost.json", dict(accounting=receipt, su=int(receipt[3]) * 2 / 72))
    dst = job["remote"]
    for file in ("checksums", "slurm-" + j + ".log", "card-0.json", "card-1.json"):
        scp(["nano5:" + dst + "/" + file, STAGE / file])
    assert digest(STAGE / "checksums") == job["inputs"]
    cards = [read(STAGE / f"card-{w}.json") for w in range(2)]
    assert len({c["uuid"] for c in cards}) == 2 and all(
        c["seal"] == job["seal"] and c["job"] == j and c["rank"] == n
        for n, c in enumerate(cards)
    )
    keep(OUT / "raw.json", dict(cards=cards))


if __name__ == "__main__":
    {"prepare": prepare, "submit": submit, "collect": collect}[sys.argv[1]]()
