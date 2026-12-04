#!/usr/bin/env python3
"""Stage, submit and collect one capped nano5 job from the workstation, in the style of
analysis/kv_openhands_final_job.py, for the executor owner's account.

The ssh/scp calls use BatchMode=yes and ProxyCommand=false, so they only work through a
ControlMaster connection that a person opened beforehand (`ssh -fN nano5`). The program cannot
log in by itself. Standard library only.

  python3 -m analysis.kv_nano5_job check
  python3 -m analysis.kv_nano5_job stage   WORK/<name>      # spec.json -> submit.sbatch, checksums
  python3 -m analysis.kv_nano5_job submit  WORK/<name>
  python3 -m analysis.kv_nano5_job status  WORK/<name>
  python3 -m analysis.kv_nano5_job collect WORK/<name>

A job directory holds spec.json:
  {"name": "k8-calibration", "gpus": 2, "minutes": 6, "timeout_s": 330,
   "files": {"<name on nano5>": "<local path>", ...},       # programs and private inputs
   "entry": "kv_some_receiver.py --args",                  # run with the reference env python
   "outputs": ["service-0.json", ...],                     # files collect must bring back
   "max_su": 10.0}
Remote layout per attempt: $STORE/kv-work/<name>-XXXXXXXX/ with symlinks `model` and `env`.
"""
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "env" / "nano5.remote.json"
LEDGER = ROOT / "results" / "logs" / "remote_ledger.jsonl"
DEFAULTS = dict(
    host="nano5",
    repo="~/vllm-tp-study",                    # sourced for $STORE and $SLURM_ACCT
    work="$STORE/kv-work",
    venv="$STORE/venv-ref",
    model="$STORE/hf/models/Qwen3-8B",
    partition="dev",
    cpus=4,
    max_minutes=6,                             # course rule; raise only if the course allows it
    su_per_gpu_hour=50.0,
    budget_su=188.5,                           # wallet balance when this session started
    reserve_su=30.0,
)


def cfg():
    c = dict(DEFAULTS)
    if CONFIG.exists():
        c.update(json.loads(CONFIG.read_text()))
    return c


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ssh(cmd, timeout=60):
    c = cfg()
    return subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ProxyCommand=false", "-o", "ConnectTimeout=6",
         c["host"], cmd], timeout=timeout).decode("utf-8", "replace").strip()   # wallet prints Big5


def scp(args, timeout=300):
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "ProxyCommand=false", *map(str, args)],
                   check=True, timeout=timeout)


def remote_env(cmd, timeout=60):
    """Run cmd on nano5 after sourcing the repo's env file (defines $STORE, $SLURM_ACCT)."""
    c = cfg()
    return ssh(f"cd {c['repo']} && VENV=/nonexistent source env/nano5.env.sh >/dev/null && {cmd}", timeout)


def spent():
    """(SU charged by collected jobs, SU still at risk: collected actual + uncollected maximum)."""
    if not LEDGER.exists():
        return 0.0, 0.0
    sub, got = {}, {}
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        if r["event"] == "submit":
            sub[r["job"]] = r["max_su"]
        elif r["event"] == "collect":
            got[r["job"]] = r["su"]
    used = sum(got.values())
    return used, used + sum(v for j, v in sub.items() if j not in got)


def log(event, **kw):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(dict(event=event, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw)) + "\n")


def check():
    c = cfg()
    print("host:", ssh("hostname"))
    print(remote_env("echo STORE=$STORE ACCT=$SLURM_ACCT"))
    print(remote_env(f"test -x {c['venv']}/bin/python && {c['venv']}/bin/python -c "
                     "'import torch,transformers,tokenizers;print(\"env\",torch.__version__,"
                     "transformers.__version__,tokenizers.__version__)'"))
    print(remote_env(f"test -r {c['model']}/config.json && echo model ok"))
    print(remote_env("squeue -h -u $USER | wc -l | sed 's/^/jobs queued or running: /'"))
    print(remote_env("wallet $SLURM_ACCT 2>&1 | tail -5 || true"))
    used, exposure = spent()
    print(f"local ledger: {used:.2f} SU charged, {exposure:.2f} SU committed incl. uncollected jobs; "
          f"budget {c['budget_su']} SU, reserve {c['reserve_su']} SU")


def verify():
    """Check the nano5 checkpoint against the model/ lines of the prior H100 receipt (b968826)."""
    c = cfg()
    want = [l for l in (ROOT / "results/kv/openhands_final/inputs.sha256").read_text().splitlines()
            if l.split()[1].startswith("model/")]
    lines = " ".join(shlex.quote(l.replace("model/", "", 1)) for l in want)
    out = remote_env(f"cd {c['model']} && printf '%s\\n' {lines} | sha256sum -c - 2>&1; echo exit=$?", timeout=1200)
    print(out)
    assert out.endswith("exit=0") and out.count(": OK") == len(want), "model hash mismatch"


def stage(d):
    d = Path(d)
    spec = json.loads((d / "spec.json").read_text())
    c = cfg()
    assert spec["gpus"] in (1, 2) and 1 <= spec["minutes"] <= c["max_minutes"], "gpus 1-2, minutes within cap"
    assert spec["timeout_s"] < spec["minutes"] * 60 - 15, "leave time to write outputs"
    max_su = spec["gpus"] * spec["minutes"] / 60 * c["su_per_gpu_hour"]
    assert spec.get("max_su", max_su) >= max_su - 1e-9, f"spec max_su below the allocation cap {max_su:.2f}"
    assert not (d / "request.json").exists(), "already submitted; make a new job directory"
    files = d / "files"
    files.mkdir(exist_ok=True)
    lines = []
    for name, src in sorted(spec["files"].items()):
        src = Path(src)
        dst = files / name
        dst.write_bytes(src.read_bytes())
        lines.append(f"{sha(dst)}  {name}")
    sbatch = f"""#!/usr/bin/env bash
#SBATCH --job-name=vtp-{spec['name']}
#SBATCH --partition={c['partition']}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={c['cpus']}
#SBATCH --gpus-per-node={spec['gpus']}
#SBATCH --time=00:{spec['minutes']:02d}:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
sha256sum -c checksums
nvidia-smi --query-gpu=name,uuid,memory.total,clocks.sm,temperature.gpu --format=csv,noheader
timeout {spec['timeout_s']} ./env/bin/python -u {spec['entry']}
"""
    (files / "submit.sbatch").write_text(sbatch)
    lines.append(f"{sha(files / 'submit.sbatch')}  submit.sbatch")
    (files / "checksums").write_text("\n".join(lines) + "\n")
    (d / "staged.json").write_text(json.dumps(dict(checksums=sha(files / "checksums"), max_su=max_su), indent=1))
    print(f"staged {len(lines)} files, maximum {max_su:.2f} SU")


def submit(d):
    d = Path(d)
    c = cfg()
    st = json.loads((d / "staged.json").read_text())
    spec = json.loads((d / "spec.json").read_text())
    assert not (d / "request.json").exists(), "already submitted"
    assert sha(d / "files" / "checksums") == st["checksums"], "files changed since stage"
    used, exposure = spent()
    room = c["budget_su"] - c["reserve_su"] - exposure
    assert st["max_su"] <= room, f"budget: {st['max_su']:.2f} SU exceeds remaining {room:.2f} (reserve kept)"
    busy = int(remote_env("squeue -h -u $USER | wc -l"))
    assert busy == 0, f"{busy} job(s) already queued or running; one job at a time"
    remote = remote_env(f"mkdir -p {c['work']} && mktemp -d {c['work']}/{spec['name']}-XXXXXXXX")
    (d / "attempt").write_text(remote + "\n")
    scp([*sorted((d / "files").iterdir()), f"{c['host']}:{remote}/"])
    job = remote_env(
        f"cd {shlex.quote(remote)} && ln -s {c['model']} model && ln -s {c['venv']} env"
        " && test -r model/config.json && test -x env/bin/python && sha256sum -c --quiet checksums"
        " && sbatch --parsable -A \"$SLURM_ACCT\" submit.sbatch")
    assert job.isdigit(), job
    req = dict(job=job, remote=remote, gpus=spec["gpus"], max_seconds=spec["minutes"] * 60,
               max_su=st["max_su"], inputs=st["checksums"])
    (d / "request.json").write_text(json.dumps(req, indent=1))
    log("submit", name=spec["name"], **req)
    print("submitted", job, remote)


def acct(job):
    out = remote_env(f"sacct -X -n -P -j {job} -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES")
    return out.splitlines()[0].split("|") if out else []


def status(d):
    req = json.loads((Path(d) / "request.json").read_text())
    print(remote_env(f"squeue -h -j {req['job']} -o '%i %T %M %R' || true") or "not in queue")
    print(acct(req["job"]))


def collect(d):
    d = Path(d)
    c = cfg()
    req = json.loads((d / "request.json").read_text())
    spec = json.loads((d / "spec.json").read_text())
    parts = acct(req["job"])
    assert parts and parts[0] == req["job"], parts
    out = d / "out"
    out.mkdir(exist_ok=True)
    names = [*spec["outputs"], f"slurm-{req['job']}.log", "checksums"]
    got = []
    for n in names:
        try:
            scp([f"{c['host']}:{req['remote']}/{n}", out / n])
            got.append(n)
        except subprocess.CalledProcessError:
            print("missing", n)
    seconds = int(parts[3])
    su = seconds * req["gpus"] / 3600 * c["su_per_gpu_hour"]
    receipt = dict(accounting=parts, su=round(su, 3), seconds=seconds,
                   complete=parts[1] == "COMPLETED" and parts[2] == "0:0",
                   gpus_allocated=f"gres/gpu={req['gpus']}" in parts[4].split(","),
                   inputs_unchanged="checksums" in got and sha(out / "checksums") == req["inputs"],
                   raw={n: sha(out / n) for n in got})
    (d / "receipt.json").write_text(json.dumps(receipt, indent=1))
    log("collect", name=spec["name"], job=req["job"], su=receipt["su"], state=parts[1])
    print(json.dumps({k: receipt[k] for k in ("accounting", "su", "complete", "gpus_allocated", "inputs_unchanged")}))
    if not receipt["complete"]:
        sys.exit(1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check()
    elif cmd == "verify":
        verify()
    else:
        {"stage": stage, "submit": submit, "status": status, "collect": collect}[cmd](sys.argv[2])
