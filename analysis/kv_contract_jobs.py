"""Stage and retrieve bounded offline ContractNLI Slurm jobs for real paired H100 tests."""

import shlex
import shutil
import sys

from analysis.kv_cache_residency import digest, read
from analysis.kv_contract_four_arm import WORK, PUB
from analysis.kv_ide_pilot import BASE
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_device import scp, ssh
from pathlib import Path

MINUTES = {"past": 3, "service": 9}


def submit(mode):
    dst = WORK / mode
    dst.mkdir(exist_ok=True)
    assert not (dst / "attempt").exists() and not (PUB / (mode + "-job.json")).exists()
    seal = PUB / (mode + "-panel.json")
    panel = read(seal)
    limit = MINUTES[mode] * 60
    used = 0 if mode == "past" else read(PUB / "past-cost.json")["su"]
    assert used + limit * 2 / 72 <= 20 and len(panel["tasks"]) > 0
    script = (
        (BASE / "submit.sbatch")
        .read_text()
        .replace("--time=00:01:00", f"--time=00:{MINUTES[mode]:02}:00")
        .replace("gpus-per-node=1", "gpus-per-node=2")
        .replace("cpus-per-task=4", "cpus-per-task=8")
        .replace("kv-docqa-replicate", f"kv-contract-{mode}")
        .replace("kv_docqa_device.py replicate", f"kv_docqa_device.py {mode}")
    )
    assert (
        "--partition=dev" in script
        and "--gpus-per-node=2" in script
        and f"--time=00:{MINUTES[mode]:02}:00" in script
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
    shutil.copyfile(WORK / (mode + ".json.gz"), dst / "packet.json.gz")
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
        PUB / (mode + "-job.json"),
        dict(
            job=job,
            remote=remote,
            inputs=digest(dst / "checksums"),
            seal=digest(seal),
            gpus=2,
            seconds=limit,
        ),
    )
    shutil.copyfile(dst / "checksums", PUB / (mode + "-inputs.sha256"))
    print(mode, job, remote, flush=True)


def collect(mode):
    spec = read(PUB / (mode + "-job.json"))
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
    assert receipt[0] == j and "gres/gpu=2" in receipt[4].split(",")
    keep(
        PUB / (mode + "-cost.json"),
        dict(accounting=receipt, su=int(receipt[3]) * 2 / 72),
    )
    d = WORK / mode
    remote = spec["remote"]
    scp(["nano5:" + remote + "/slurm-" + j + ".log", d / "slurm.log"])
    assert receipt[1:3] == ["COMPLETED", "0:0"], (d / "slurm.log").read_text()[-3000:]
    for file in ("checksums", "result.json"):
        scp(["nano5:" + remote + "/" + file, d / file])
    assert digest(d / "checksums") == spec["inputs"]
    raw = read(d / "result.json")
    cards = sorted(raw["cards"], key=lambda c: c["rank"])
    assert len(cards) == len({c["uuid"] for c in cards}) == 2
    tasks = read(PUB / (mode + "-panel.json"))["tasks"]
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
    keep(PUB / (mode + "-raw.json"), raw)


if __name__ == "__main__":
    {"submit": submit, "collect": collect}[sys.argv[1]](sys.argv[2])
