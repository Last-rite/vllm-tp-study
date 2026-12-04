"""Stage a single capped, offline OpenHands job and verify the allocation receipt."""

from pathlib import Path
import shlex
import shutil
import sys

from analysis.kv_openhands_final import WORK, OUT
from analysis.kv_scale_frame import WORK as OLD, PUB as OLD_PUB, PILOT
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_device import ssh, scp
from analysis.kv_overnight_screen import private_rows
from analysis.kv_long_agent_external import keep

STAGE = WORK / "job"
MANIFEST = OUT / "inputs.sha256"
RECEIPT = OUT / "allocation.json"
REQUEST = OUT / "submission.json"


def stage():
    STAGE.mkdir(exist_ok=True)
    assert not (STAGE / "attempt").exists()
    source = OLD / "service"
    lines = []
    assert (
        digest(source / "checksums")
        == read(OLD_PUB / "service-accounting.json")["inputs"]
    )
    for line in (source / "checksums").read_text().splitlines():
        h, name = line.split("  ")
        if name.startswith("model/"):
            lines.append(line)
        elif name.endswith(".py"):
            assert digest(source / name) == h
            shutil.copyfile(source / name, STAGE / name)
            lines.append(line)
    extra = "kv_openhands_final_receiver.py"
    shutil.copyfile(Path("harness") / extra, STAGE / extra)
    base = (source / "submit.sbatch").read_text()
    script = (
        base.replace("00:06:00", "00:07:00")
        .replace("kv-scale-service", "kv-oh-final")
        .replace("kv_scale_receiver.py service", extra)
    )
    assert all(
        x in script
        for x in (
            "--time=00:07:00",
            "--gpus-per-node=2",
            "--partition=dev",
            "--account=ACD115218",
            "sha256sum -c checksums",
        )
    )
    (STAGE / "submit.sbatch").write_text(script)
    assert private_rows(WORK / "packet.json.gz")["design"] == digest(OUT / "panel.json")
    shutil.copyfile(WORK / "packet.json.gz", STAGE / "packet.json.gz")
    lines.extend(
        digest(STAGE / n) + "  " + n for n in [extra, "submit.sbatch", "packet.json.gz"]
    )
    (STAGE / "checksums").write_text("\n".join(lines) + "\n")
    shutil.copyfile(STAGE / "checksums", MANIFEST)


def submit():
    assert (
        MANIFEST.is_file() and not REQUEST.exists() and not (STAGE / "attempt").exists()
    )
    root = read(PILOT / "submission.json")["remote"]
    remote = ssh(
        "mktemp -d " + shlex.quote(str(Path(root).parent / "openhands-final-XXXXXXXX"))
    )
    (STAGE / "attempt").write_text(remote + "\n")
    files = [p for p in STAGE.iterdir() if p.is_file() and p.name != "attempt"]
    scp([*files, "nano5:" + remote + "/"])
    job = ssh(
        "cd "
        + shlex.quote(remote)
        + " && ln -s "
        + shlex.quote(root + "/model")
        + " model && test -r model/config.json && test -x ../reference-env/bin/python && sbatch --parsable submit.sbatch > submitted-id && cat submitted-id"
    )
    assert job.isdigit()
    keep(
        REQUEST,
        dict(
            job=job,
            remote=remote,
            gpu_count=2,
            max_seconds=420,
            inputs=digest(MANIFEST),
            seal=digest(OUT / "panel.json"),
        ),
    )
    print(job, remote, flush=True)


def collect():
    req = read(REQUEST)
    j, remote = req["job"], req["remote"]
    parts = ssh(
        f"sacct -X -n -P -j {j} -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    assert parts[:3] == [j, "COMPLETED", "0:0"] and "gres/gpu=2" in parts[4].split(",")
    files = [
        f"{mode}-{card}.json" for mode in ("service", "quality") for card in (0, 1)
    ]
    files.extend(["checksums", f"slurm-{j}.log"])
    for n in files:
        scp(["nano5:" + remote + "/" + n, STAGE / n])
    assert digest(STAGE / "checksums") == req["inputs"]
    roster = read(OUT / "panel.json")["rows"]
    uuids = set()
    for i in (0, 1):
        for mode in ("service", "quality"):
            f = STAGE / f"{mode}-{i}.json"
            d = read(f)
            assert (d["card"], d["mode"], d["job"], d["design"]) == (
                i,
                mode,
                j,
                req["seal"],
            )
            assert [r["id"] for r in d["rows"]] == [
                r["id"]
                for k, r in enumerate(roster)
                if mode == "service" or (k % 2 == i and r["stratum"] != "shared_move")
            ]
            if mode == "service":
                shutil.copyfile(f, OUT / f.name)
                uuids.add(d["uuid"])
            else:
                assert d["uuid"] == read(OUT / f"service-{i}.json")["uuid"]
    assert len(uuids) == 2
    keep(
        RECEIPT,
        dict(
            accounting=parts,
            su=int(parts[3]) * 2 / 72,
            raw={n: digest(STAGE / n) for n in files},
        ),
    )
    print(parts, read(RECEIPT)["su"])


if __name__ == "__main__":
    {"stage": stage, "submit": submit, "collect": collect}[sys.argv[1]]()
