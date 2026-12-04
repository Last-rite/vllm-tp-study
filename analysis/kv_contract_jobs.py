"""Stage and retrieve bounded offline ContractNLI Slurm jobs for real paired H100 tests."""

import shlex
import shutil
import sys

from analysis.kv_cache_residency import digest, read
from analysis.kv_contract_four_arm import WORK, PUB, SPLIT, QUALITY
from analysis.kv_ide_pilot import BASE
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_device import scp, ssh
from pathlib import Path

MINUTES = {"past": 3, "service": 9, "control": 2}


def submit(mode):
    limit = MINUTES[mode] * 60
    used = 0 if mode == "past" else read(PUB / "past-cost.json")["su"]
    gpus = 1 if mode == "control" else 2
    if mode == "control":
        used += read(PUB / "service-cost.json")["su"]
    budget = 12 if QUALITY else 14 if SPLIT == "validation" else 20
    if QUALITY or SPLIT == "validation":
        assert mode in ("past", "service")
        limit = (
            120
            if mode == "past"
            else min(480, 60 * int(((budget - used) * 72 / gpus - 5) // 60))
        )
    assert 0 < limit and used + limit * gpus / 72 <= budget
    stage(mode, WORK, PUB, gpus, limit)


def stage(mode, work, pub, gpus, limit):
    dst = work / mode
    dst.mkdir(exist_ok=True)
    assert not (dst / "attempt").exists() and not (pub / (mode + "-job.json")).exists()
    seal = pub / (mode + "-panel.json")
    assert read(seal)["tasks"]
    wall = f"00:{limit // 60:02}:{limit % 60:02}"
    script = (
        (BASE / "submit.sbatch")
        .read_text()
        .replace("--time=00:01:00", f"--time={wall}")
        .replace("gpus-per-node=1", f"gpus-per-node={gpus}")
        .replace("cpus-per-task=4", f"cpus-per-task={4 * gpus}")
        .replace("kv-docqa-replicate", f"kv-contract-{mode}")
        .replace("kv_docqa_device.py replicate", f"kv_docqa_device.py {mode}")
    )
    if mode == "control":
        script = script.replace("kv_docqa_device.py control", "kv_contract_control.py")
    assert (
        "--partition=dev" in script
        and f"--gpus-per-node={gpus}" in script
        and f"--time={wall}" in script
    )
    (dst / "submit.sbatch").write_text(script)
    files = []
    for line in (BASE / "checksums").read_text().splitlines():
        h, k = line.split("  ")
        if k.startswith("model/"):
            files.append(line)
        elif k.endswith(".py"):
            src = BASE / k
            assert digest(src) == h
            if k in (
                "kv_docqa_device.py",
                "kv_matched_prefix_service.py",
                "kv_full_prefix_precision.py",
            ):
                src = Path("harness") / k
            shutil.copyfile(src, dst / k)
            files.append(digest(dst / k) + "  " + k)
    if mode == "control":
        name = "kv_contract_control.py"
        shutil.copyfile(Path("harness") / name, dst / name)
        files.append(digest(dst / name) + "  " + name)
    shutil.copyfile(work / (mode + ".json.gz"), dst / "packet.json.gz")
    for k in ("submit.sbatch", "packet.json.gz"):
        files.append(digest(dst / k) + "  " + k)
    (dst / "checksums").write_text("\n".join(files) + "\n")
    root = Path(read(Path("results/kv/four_arm/submission.json"))["remote"])
    remote = ssh(
        "mktemp -d "
        + shlex.quote(str(root.parent / ("contract-" + mode + "-XXXXXXXX")))
    )
    scp([*sorted(dst.iterdir()), "nano5:" + remote + "/"])
    (dst / "attempt").write_text(remote + "\n")
    job = ssh(
        "cd "
        + shlex.quote(remote)
        + " && ln -s "
        + shlex.quote(str(root / "model"))
        + " model && sbatch --parsable submit.sbatch > job-id && cat job-id",
        timeout=60,
    )
    assert job.isdigit()
    keep(
        pub / (mode + "-job.json"),
        dict(
            job=job,
            remote=remote,
            inputs=digest(dst / "checksums"),
            seal=digest(seal),
            gpus=gpus,
            seconds=limit,
        ),
    )
    shutil.copyfile(dst / "checksums", pub / (mode + "-inputs.sha256"))
    print(mode, job, remote, flush=True)


def collect(mode, work=WORK, pub=PUB):
    spec = read(pub / (mode + "-job.json"))
    j = spec["job"]
    receipt = ssh(
        "sacct -X -n -P -j " + j + " -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    print(receipt, flush=True)
    if len(receipt) < 5 or receipt[1] in (
        "RUNNING",
        "PENDING",
        "CONFIGURING",
        "COMPLETING",
    ):
        raise SystemExit(3)
    gpus = spec["gpus"]
    assert receipt[0] == j and f"gres/gpu={gpus}" in receipt[4].split(",")
    keep(
        pub / (mode + "-cost.json"),
        dict(accounting=receipt, su=int(receipt[3]) * gpus / 72),
    )
    d = work / mode
    remote = spec["remote"]
    scp(["nano5:" + remote + "/slurm-" + j + ".log", d / "slurm.log"])
    assert receipt[1:3] == ["COMPLETED", "0:0"], (d / "slurm.log").read_text()[-3000:]
    for file in ("checksums", "result.json"):
        scp(["nano5:" + remote + "/" + file, d / file])
    assert digest(d / "checksums") == spec["inputs"]
    raw = read(d / "result.json")
    cards = sorted(raw["cards"], key=lambda c: c["rank"])
    assert len(cards) == len({c["uuid"] for c in cards}) == gpus
    tasks = read(pub / (mode + "-panel.json"))["tasks"]
    for rank, c in enumerate(cards):
        assert (c["rank"], c["job"], c["seal"], c["mode"]) == (
            rank,
            j,
            spec["seal"],
            mode,
        ) and "H100" in c["device"]
        assigned = tasks[rank::2] if mode == "past" else tasks
        assert [(r["i"], r["n"]) for r in c["rows"]] == [
            (t["i"], t["n"]) for t in assigned
        ]
    keep(pub / (mode + "-raw.json"), raw)


if __name__ == "__main__":
    {"submit": submit, "collect": collect}[sys.argv[1]](sys.argv[2])
