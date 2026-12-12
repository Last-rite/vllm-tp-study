"""Freeze the development snapshots, choose via upstream Dynamo, and prepare the two-card pilot."""

import asyncio
from pathlib import Path
import shutil
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import FIT_MS
from analysis.kv_local_mode_transfer import DEST, LOCK, received, reconstruct
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_selective_work import TAU
from analysis.kv_shared_paper_hardware import actions

PUB = Path("results/kv/four_arm")
WORK = Path("../kv-four-arm-work/pilot")
TRAIN = Path("../kv-overnight-residency-work/local-mode-train")
WHEEL = Path(
    "../kv-four-arm-work/ai_dynamo_runtime-1.6.0-cp310-abi3-manylinux_2_28_x86_64.whl"
)
WHEEL_SHA = "c70a3f0ed1a756fc199c44c1558314dd44cdab82233849d0b1e53f4f41267f0b"


def ordinary_features(n, prefix):
    suffix = n - prefix
    return [1, suffix / 1000, suffix * (n + prefix) / 1e6]


async def prepare():
    from analysis.kv_four_arm_dynamo import choose
    import dynamo._core as core
    import zipfile
    from hashlib import sha256

    assert digest(WHEEL) == WHEEL_SHA
    with zipfile.ZipFile(WHEEL) as z:
        assert (
            digest(Path(core.__file__))
            == sha256(z.read("dynamo/_core.abi3.so")).hexdigest()
        )
    data = read(DEST)["selected"]
    prior = received("train")
    training = []
    for r in data:
        if r["panel"] != "development":
            continue
        obs = prior[r["issue"], "development"]
        if obs["control"]["passed"]:
            ms = np.median([z["ms"]["prefix"] for z in obs["measurement"]["rounds"]])
            training.append((ordinary_features(r["length"], r["prefix"]), ms))
    X, y = zip(*training)
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    assert rank == 3
    fit = read(LOCK)
    margin = read(FIT_MS)["loo_mae_ms"]
    selected = []
    for tool in ("execute_bash", "editor.view"):
        eligible = [
            r for r in data if r["panel"] == "confirmation" and r["tool"] == tool
        ]
        selected.extend(sorted(eligible, key=lambda r: (r["length"], r["issue"]))[:2])
    decisions, packet = [], []
    for r in selected:
        o, _, t = reconstruct(r)
        i = r["issue"]
        hot = r["rank"]
        prefixes = list(r["both_prefixes"])
        n = len(t["tokens"])
        assert max(prefixes) <= t["start"] and n <= 40960
        native = await choose(t["tokens"], prefixes)
        w = native["worker"]
        est = fit["actions"][i]
        pred = [float(np.dot(beta, ordinary_features(n, p))) for p in prefixes]
        assert min(pred) > 0
        gain = [None, None]
        gain[hot] = dict(
            metadata=est["text_ms"],
            history=est["feedback_ms"],
            gate=est["text_ms"],
            carry=est["text_ms"],
        )
        picks = actions(pred[1] - pred[0], 0, gain, margin)
        decisions.append(
            dict(
                issue=i,
                tool=r["tool"],
                tokens=n,
                prefixes=prefixes,
                donor_worker=hot,
                hash=token_hash(t["tokens"]),
                donor_hash=token_hash(o["tokens"]),
                text_gain=est["text_ms"],
                feedback_gain=est["feedback_ms"],
                ordinary_ms=pred,
                previous_failed=prior[i, "prior"].get("failed"),
                native=native,
                actions=dict(
                    A_star=2 * w + int(w == hot),
                    A_plus=2 * w + int(w == hot and est["text"]),
                    B=picks["metadata"],
                    C=picks["veto"],
                ),
            )
        )
        packet.append(
            dict(
                id=i,
                tokens=t["tokens"],
                start=t["start"],
                length=2048,
                rank=hot,
                prefixes=prefixes,
                origin=o,
            )
        )
    seal = PUB / "decisions.json"
    keep(
        seal,
        dict(
            wheel=WHEEL_SHA,
            origin=digest(DEST),
            fits=digest(LOCK),
            margin_ms=margin,
            ordinary_beta=beta.tolist(),
            development_rows=len(training),
            rows=decisions,
        ),
    )
    WORK.mkdir(exist_ok=True, parents=True)
    atomic_json(
        WORK / "inputs.json.gz", dict(design=digest(seal), cases=packet, tau=TAU)
    )
    sourcepaths = {}
    for line in (TRAIN / "checksums").read_text().splitlines():
        h, name = line.split("  ")
        if name.startswith("kv_") and name != "kv_local_mode_transfer.py":
            assert digest(TRAIN / name) == h
            sourcepaths[name] = TRAIN / name
    for name in ("kv_four_arm_receiver.py", "kv_four_arm_pilot.sbatch"):
        sourcepaths[name] = Path("harness") / name
    for name, path in sourcepaths.items():
        shutil.copyfile(path, WORK / name)
    sums = [
        digest(WORK / n) + "  " + n for n in sorted([*sourcepaths, "inputs.json.gz"])
    ]
    sums.extend(
        line
        for line in Path("../kv-shape-trace-work/checksums").read_text().splitlines()
        if "  model/" in line
    )
    (WORK / "checksums").write_text("\n".join(sums) + "\n")
    shutil.copyfile(WORK / "checksums", PUB / "inputs.sha256")


if __name__ == "__main__":
    asyncio.run(prepare())
