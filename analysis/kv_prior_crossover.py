"""Freeze the external placement rule, stage a complete two-card crossover and retain receipts."""

import argparse
import math
from pathlib import Path
import shlex
from shutil import copyfile

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_natural_output_quality import collect
from analysis.kv_openhands_history_ablation import CHOICES, ORIGINAL
from analysis.kv_openhands_inputs import OUT, SOURCE, load
from analysis.kv_openhands_natural import VIEWS
from analysis.kv_openhands_replay import make_turns, simulate
from analysis.kv_overnight_device import scp, ssh
from analysis.kv_overnight_screen import PRIVATE, atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash

STAGE = "prior-crossover"
ROOT = PRIVATE / STAGE
SEAL = OUT / (STAGE + "-design.json")
PROTOCOL = OUT / (STAGE + "-protocol.md")
MINUTES = 8


def dispatch_states(original):
    tags = read(OUT / "full-source.json")["issues"][len(read(SOURCE)["issues"]) :]
    wanted = {(r["source_row"], r["turn"]): r for r in original}
    issues = {r["tag"] for r in original}
    states = {}
    for start in range(0, len(tags), 4):
        group = tags[start : start + 4]
        if issues.isdisjoint(group):
            continue
        index = {}
        streams = [
            (
                tag,
                [
                    (m["record"], make_turns(tag, m, ids, "tail4k", index))
                    for m, ids in load(tag)
                ],
            )
            for tag in group
        ]
        finished_at = [[], []]

        def observe(run, turn, prefix, rank, free, now, arms, ix):
            key = (run, turn.e.prompt[1])
            if key in wanted:
                old = wanted[key]
                waits = [max(0, f - now) for f in free]
                counts = [sum(t > now for t in times) for times in finished_at]
                assert counts == [math.ceil(w / 140) for w in waits]
                assert waits[1] - waits[0] == old["gap"] and list(prefix) == [0, 0]
                assert old["tag"] not in states and old["tag"] == turn.e.task
                states[old["tag"]] = dict(
                    waits=waits,
                    counts=counts,
                    index=ix,
                    prior_worker=counts.index(min(counts)),
                )
            finished_at[rank].append(max(now, free[rank]) + 140)

        simulate(streams, 2, observe=observe)
    assert set(states) == issues
    return states


def prepare():
    old = read(ORIGINAL)["rows"]
    states = dispatch_states(old)
    rows, policies = [], []
    for o, r in zip(old, read(CHOICES)["rows"], strict=True):
        issue = o["tag"]
        assert issue == r["issue"]
        s = states[issue]
        current = r["choices"]["replay"]
        hist = o["choices"]["replay"]["selective_history"]
        assert hist == current["selective_history"]
        least_wait = o["choices"]["replay"]["fresh"] // 2
        assert s["waits"][least_wait] == min(s["waits"])
        actions = dict(
            prior_prefix=2 * s["prior_worker"],
            prior_fixed=2 * s["prior_worker"] + 1,
            wait_fixed=2 * least_wait + 1,
            wait_prefix=2 * least_wait,
            chosen_fixed=2 * (hist // 2) + 1,
            context=current["context_only"],
            joint=hist,
        )
        policies.append(
            dict(issue=issue, repo=r["repo"], tool=o["tool"], **s, actions=actions)
        )
        for w, d in enumerate(o["ds"]):
            key = fingerprint(d["origin"], o["target"])
            assert key == r["ids"][w]
            rows.append(
                dict(
                    tag=issue,
                    worker=w,
                    id=key,
                    length=d["length"],
                    origin=d["origin"],
                    target=o["target"],
                )
            )
    assert len(rows) == len({r["id"] for r in rows}) == 52
    keep(
        SEAL,
        dict(
            protocol=digest(PROTOCOL),
            choices=digest(CHOICES),
            original=digest(ORIGINAL),
            policies=policies,
            rows=rows,
        ),
    )
    if (ROOT / "attempt").exists():
        assert digest(ROOT / "checksums") == digest(OUT / (STAGE + "-inputs.sha256"))
        assert private_rows(ROOT / "probe.json.gz")["design"] == digest(SEAL)
        return
    save_packet(STAGE, SEAL, rows, False, stream=VIEWS, publication=OUT)
    packet = private_rows(ROOT / "probe.json.gz")
    assert packet["design"] == digest(SEAL)
    for s, c in zip(rows, packet["cases"], strict=True):
        o, t, n = c["origin"], c["target"], c["length"]
        assert (
            s["id"] == c["id"]
            and n == s["length"]
            and token_hash(o["tokens"]) == s["origin"]
        )
        assert (
            token_hash(t["tokens"]) == s["target"]
            and len(t["tokens"]) == len(o["tokens"]) == 4096
        )
        assert (
            o["tokens"][o["start"] : o["start"] + n]
            == t["tokens"][t["start"] : t["start"] + n]
        )
    copyfile("harness/kv_prior_crossover.py", ROOT / "kv_prior_crossover.py")
    script = ROOT / "submit.sbatch"
    script.write_text(
        script.read_text()
        .replace("gpus-per-node=1", "gpus-per-node=2")
        .replace("cpus-per-task=4", "cpus-per-task=8")
        .replace("kv-hybrid", "kv-prior-compare")
        .replace(" -u kv_anchor_service.py", " -u kv_prior_crossover.py")
    )
    sums = ROOT / "checksums"
    lines = sums.read_text().splitlines()
    lines = [
        digest(script) + "  submit.sbatch" if line.endswith("  submit.sbatch") else line
        for line in lines
    ]
    sums.write_text(
        "\n".join(
            [*lines, digest(ROOT / "kv_prior_crossover.py") + "  kv_prior_crossover.py"]
        )
        + "\n"
    )
    copyfile(sums, OUT / (STAGE + "-inputs.sha256"))


def submit():
    assert not (ROOT / "attempt").exists() and read(SEAL)["protocol"] == digest(
        PROTOCOL
    )
    base = Path("../kv-history-reliability-work/remote_trial.txt").read_text().strip()
    model = Path("../kv-sparse-timing-work/run-dir.txt").read_text().strip() + "/model"
    remote = ssh("mktemp -d " + shlex.quote(base + "/prior-crossover-XXXXXXXX"))
    (ROOT / "remote").write_text(remote + "\n")
    names = [
        line.split("  ", 1)[1]
        for line in (ROOT / "checksums").read_text().splitlines()
        if "  model/" not in line
    ]
    scp([*[ROOT / n for n in ["checksums", *names]], "nano5:" + remote + "/"])
    (ROOT / "attempt").write_text(remote + "\n")
    cmd = (
        "cd "
        + shlex.quote(remote)
        + " && ln -s "
        + shlex.quote(model)
        + " model && sbatch --parsable --time="
        + str(MINUTES)
        + " submit.sbatch > submitted-id && cat submitted-id"
    )
    job = ssh(cmd)
    assert job.isdigit()
    (ROOT / "job").write_text(job + "\n")
    keep(
        OUT / (STAGE + "-submission.json"),
        dict(
            job=job,
            request_gpus=2,
            maximum_wall_seconds=60 * MINUTES,
            checksums=digest(ROOT / "checksums"),
        ),
    )
    print(job, flush=True)


def collect_both():
    collect(ROOT, STAGE, SEAL, "crossover.json", publication=OUT)
    p = OUT / (STAGE + "-accounting.json")
    if p.exists():
        rec = read(p)
        assert "gres/gpu=2" in rec["tres"].split(",")
        rec["wall_seconds"] = rec["gpu_seconds"]
        rec["gpu_seconds"] = 2 * rec["wall_seconds"]
        atomic_json(p, rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "submit", "collect"])
    {"prepare": prepare, "submit": submit, "collect": collect_both}[
        p.parse_args().action
    ]()
