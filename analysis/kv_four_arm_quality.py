"""Register a bounded tool-action fidelity diagnostic, separated from serving-time runs."""

from pathlib import Path
import shutil
import shlex
import sys
from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_inputs import load, TOKENIZER
from analysis.kv_worker_local_opportunities import DEST
from analysis.kv_overnight_device import ssh, scp
from tokenizers import Tokenizer
from harness.kv_four_arm_quality import tool_action, identity

PUB = Path("results/kv/four_arm")
PILOT = Path("../kv-four-arm-work/pilot")
WORK = PILOT.parent / "quality"


def prepare():
    tok = Tokenizer.from_file(str(TOKENIZER))
    reference = {}
    for r in read(DEST)["selected"]:
        tag = r["issue"]
        if tag not in {x["issue"] for x in read(PUB / "decisions.json")["rows"]}:
            continue
        m, ids = next(
            (m, ids) for m, ids in load(tag) if m["record"] == r["source_row"]
        )
        a, b, _, _ = m["turns"][r["turn"]]
        action = tool_action(tok.decode(ids[a:b].tolist()))
        assert action
        reference[tag] = dict(
            hash=identity(action), tools=[v[0] for v in action], recorded_tokens=b - a
        )
    WORK.mkdir(exist_ok=True)
    lines = []
    for line in (PILOT / "checksums").read_text().splitlines():
        h, n = line.split("  ")
        if n.startswith("model/"):
            lines.append(line)
            continue
        if n in ("kv_four_arm_receiver.py", "kv_four_arm_pilot.sbatch"):
            continue
        assert digest(PILOT / n) == h
        shutil.copyfile(PILOT / n, WORK / n)
        lines.append(line)
    shutil.copyfile(
        Path("harness/kv_four_arm_quality.py"), WORK / "kv_four_arm_quality.py"
    )
    script = (
        (PILOT / "kv_four_arm_pilot.sbatch")
        .read_text()
        .replace("cpus-per-task=8", "cpus-per-task=4")
        .replace("gpus-per-node=2", "gpus-per-node=1")
        .replace("kv-four-pilot", "kv-four-quality")
        .replace("kv_four_arm_receiver.py", "kv_four_arm_quality.py")
    )
    (WORK / "submit.sbatch").write_text(script)
    for n in ("submit.sbatch", "kv_four_arm_quality.py"):
        lines.append(digest(WORK / n) + "  " + n)
    (WORK / "checksums").write_text("\n".join(lines) + "\n")
    keep(
        PUB / "quality-design.json",
        dict(
            pilot=digest(PUB / "decisions.json"),
            source=digest(DEST),
            cap=256,
            reference=reference,
            inputs=digest(WORK / "checksums"),
        ),
    )


def submit():
    assert not (WORK / "attempt").exists()
    s = read(PUB / "submission.json")
    parent = str(Path(s["remote"]).parent)
    remote = ssh("mktemp -d " + shlex.quote(parent + "/four-action-XXXXXXXX"))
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
        PUB / "quality-submission.json",
        dict(remote=remote, job=job, design=digest(PUB / "quality-design.json")),
    )
    print(job, flush=True)


def collect():
    s = read(PUB / "quality-submission.json")
    j = s["job"]
    a = ssh(
        f"sacct -X -n -P -j {j} -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    assert a[:3] == [j, "COMPLETED", "0:0"] and "gres/gpu=1" in a[4].split(",")
    design = read(PUB / "quality-design.json")
    assert s["design"] == digest(PUB / "quality-design.json") and design[
        "pilot"
    ] == digest(PUB / "decisions.json")
    for name in ("quality.json", "checksums", f"slurm-{j}.log"):
        scp(["nano5:" + s["remote"] + "/" + name, WORK / name])
    assert digest(WORK / "checksums") == design["inputs"]
    raw = read(WORK / "quality.json")
    assert raw["job"] == j and raw["design"] == design["pilot"] and "H100" in raw["gpu"]
    choices = read(PUB / "decisions.json")["rows"]
    tok = Tokenizer.from_file(str(TOKENIZER))
    indexed = {}
    summaries = []
    for r in raw["rows"]:
        i = r["issue"]
        key = (i, r["worker"], r["mode"])
        assert key not in indexed and len(r["ids"]) == r["tokens"] <= design["cap"]
        obs = tool_action(tok.decode(r["ids"], skip_special_tokens=False))
        assert (
            obs == r["action"] and (identity(obs) if obs else None) == r["action_hash"]
        )
        indexed[key] = r
    assert len(indexed) == 3 * len(choices)
    for d in choices:
        i = d["issue"]
        baseline = indexed[i, d["native"]["worker"], "prefix"]
        gold = design["reference"][i]["hash"]

        def summary(r):
            return dict(
                stop=r["stop"],
                tokens=r["tokens"],
                decoded_hash=identity(r["ids"]),
                tool_names=[a[0] for a in (r["action"] or [])],
                action_hash=r["action_hash"],
                match_ordinary=(
                    r["action_hash"] == baseline["action_hash"]
                    if r["action"] and baseline["action"]
                    else None
                ),
                same_tokens_as_ordinary=r["ids"] == baseline["ids"],
                match_recorded=r["action_hash"] == gold,
            )

        arms = {}
        for arm, decision in d["actions"].items():
            arms[arm] = summary(
                indexed[i, decision // 2, "verify" if decision % 2 else "prefix"]
            )
        summaries.append(
            dict(
                issue=i,
                ordinary=summary(baseline),
                arms=arms,
                paths={
                    str(w) + "/" + m: summary(r)
                    for (k, w, m), r in indexed.items()
                    if k == i
                },
            )
        )
    keep(
        PUB / "quality-results.json",
        dict(
            job=j,
            accounting=a,
            su=int(a[3]) / 72,
            raw_hash=digest(WORK / "quality.json"),
            inputs=design["inputs"],
            cases=summaries,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "submit":
        submit()
    elif sys.argv[1] == "collect":
        collect()
