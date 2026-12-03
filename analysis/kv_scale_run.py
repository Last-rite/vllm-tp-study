"""Stage and account each sequential Nano5 phase in an isolated directory."""

from pathlib import Path
import shlex
import shutil
import sys
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_device import ssh, scp
from analysis.kv_long_agent_external import keep
from analysis.kv_scale_frame import PUB, WORK, PILOT
from analysis.kv_overnight_screen import private_rows


def submit(mode):
    directory = WORK / mode
    directory.mkdir(exist_ok=True)
    assert not (directory / "attempt").exists()
    earlier = {"prior": [], "service": ["prior"], "quality": ["prior", "service"]}[mode]
    spent = sum(read(PUB / (s + "-accounting.json"))["su"] for s in earlier)
    count = 1 if mode == "prior" else 2
    minutes = {"prior": 3, "service": 6, "quality": 10}[mode]
    assert spent + minutes * 60 * count / 72 <= 20
    data = WORK / (
        "prior-packet.json.gz" if mode == "prior" else "locked-packet.json.gz"
    )
    seal = PUB / ("snapshots.json" if mode == "prior" else "decisions.json")
    assert private_rows(data)["design"] == digest(seal)
    shutil.copyfile(data, directory / "packet.json.gz")
    pilot = WORK.parent / "pilot"
    sums = []
    for line in (pilot / "checksums").read_text().splitlines():
        h, n = line.split("  ")
        if n.startswith("model/"):
            sums.append(line)
        elif n.endswith(".py") and n != "kv_four_arm_receiver.py":
            assert digest(pilot / n) == h
            shutil.copyfile(pilot / n, directory / n)
            sums.append(line)
    for n in ["kv_scale_receiver.py", "kv_four_arm_quality.py"]:
        shutil.copyfile(Path("harness") / n, directory / n)
    script = (
        (pilot / "kv_four_arm_pilot.sbatch")
        .read_text()
        .replace("gpus-per-node=2", f"gpus-per-node={count}")
        .replace("cpus-per-task=8", f"cpus-per-task={4 * count}")
        .replace("00:03:00", f"00:{minutes:02}:00")
        .replace("kv-four-pilot", "kv-scale-" + mode)
        .replace("kv_four_arm_receiver.py", "kv_scale_receiver.py " + mode)
    )
    (directory / "submit.sbatch").write_text(script)
    sums.extend(
        digest(directory / n) + "  " + n
        for n in [
            "kv_scale_receiver.py",
            "kv_four_arm_quality.py",
            "submit.sbatch",
            "packet.json.gz",
        ]
    )
    (directory / "checksums").write_text("\n".join(sums) + "\n")
    shutil.copyfile(directory / "checksums", PUB / (mode + "-inputs.sha256"))
    root = read(PILOT / "submission.json")["remote"]
    remote = ssh(
        "mktemp -d "
        + shlex.quote(str(Path(root).parent / ("scale-" + mode + "-XXXXXXXX")))
    )
    scp([*[p for p in directory.iterdir() if p.is_file()], "nano5:" + remote + "/"])
    (directory / "attempt").write_text(remote + "\n")
    job = ssh(
        "cd "
        + shlex.quote(remote)
        + " && ln -s "
        + shlex.quote(root + "/model")
        + " model && sbatch --parsable submit.sbatch > submitted-id && cat submitted-id"
    )
    assert job.isdigit()
    keep(
        PUB / (mode + "-submission.json"),
        dict(
            job=job,
            remote=remote,
            seal=digest(seal),
            inputs=digest(directory / "checksums"),
            gpu_count=count,
            max_seconds=minutes * 60,
        ),
    )
    print(mode, job, remote, flush=True)


def collect(mode):
    directory = WORK / mode
    sub = read(PUB / (mode + "-submission.json"))
    j, remote = sub["job"], sub["remote"]
    acct = ssh(
        f"sacct -X -n -P -j {j} -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    assert acct[:3] == [
        j,
        "COMPLETED",
        "0:0",
    ] and f"gres/gpu={sub['gpu_count']}" in acct[4].split(",")
    for n in ["result.json", "checksums", f"slurm-{j}.log"]:
        scp(["nano5:" + remote + "/" + n, directory / n])
    assert digest(directory / "checksums") == sub["inputs"]
    received = read(directory / "result.json")
    assert received["mode"] == mode and len(received["cards"]) == sub["gpu_count"]
    assert len({c["uuid"] for c in received["cards"]}) == sub["gpu_count"]
    for c in received["cards"]:
        assert c["job"] == j and c["design"] == sub["seal"] and "H100" in c["device"]
    # Quality outputs include generated token sequences; keep these in the private working directory.
    if mode != "quality":
        shutil.copyfile(directory / "result.json", PUB / (mode + "-raw.json"))
    keep(
        PUB / (mode + "-accounting.json"),
        dict(
            job=j,
            accounting=acct,
            raw=digest(directory / "result.json"),
            inputs=sub["inputs"],
            su=int(acct[3]) * sub["gpu_count"] / 72,
        ),
    )
    print(mode, acct, flush=True)


if __name__ == "__main__":
    {"submit": submit, "collect": collect}[sys.argv[1]](sys.argv[2])
