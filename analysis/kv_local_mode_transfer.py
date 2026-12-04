"""Stage disjoint donor-history, development and confirmation packets for fixed placement."""

import argparse
from pathlib import Path
from shutil import copyfile
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_output_quality import collect, submit
from analysis.kv_openhands_history_ablation import inputs, interval
from analysis.kv_openhands_inputs import OUT, load
from analysis.kv_openhands_replay import key
from analysis.kv_overnight_screen import PRIVATE, atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_selective_work import TAU
from analysis.kv_stock_decode_repeat import ROOT as SOURCE_ROOT
from analysis.kv_worker_local_opportunities import DEST

PROTO = OUT / "local-mode-transfer-protocol.md"
LOCK = OUT / "local-mode-transfer-choices.json"


def paths(which):
    name = "local-mode-" + which
    return name, PRIVATE / name, OUT / (name + "-design.json")


def reconstruct(r):
    source = {m["record"]: (m, ids) for m, ids in load(r["issue"])}

    def view(record, turn, start, length, origin=False):
        m, ids = source[record]
        end, _, lo, hi = m["turns"][turn]
        assert (
            lo == start
            and end == length
            and lo + 2048 <= hi - 32
            and lo + 2048 <= end - 32
        )
        assert key(ids[lo : lo + 2048].tobytes()).hex() == r["unit"]
        tokens = ids[: lo + 2048 if origin else end].tolist()
        return dict(tokens=tokens, start=lo)

    def previous_view(p, origin=False):
        return view(p["record"], p["turn"], p["start"], p["tokens"], origin)

    return (
        previous_view(r["origin"], True),
        previous_view(r["previous"]),
        view(r["source_row"], r["turn"], r["start"], r["length"]),
    )


def prepare(which):
    stage, root, seal = paths(which)
    entries = []
    rows = []
    seen_targets = set()
    confirm = set()
    for r in read(DEST)["selected"]:
        o, p, t = reconstruct(r)
        if r["panel"] == "confirmation":
            confirm.add(token_hash(t["tokens"]))
        kinds = (
            (["prior", "development"] if r["panel"] == "development" else ["prior"])
            if which == "train"
            else (["confirmation"] if r["panel"] == "confirmation" else [])
        )
        for role in kinds:
            v = p if role == "prior" else t
            prefix = r["previous"]["prefix"] if role == "prior" else r["prefix"]
            assert (
                0 < prefix <= v["start"]
                and v["tokens"][v["start"] : v["start"] + 2048]
                == o["tokens"][o["start"] :]
            )
            k = fingerprint("local-mode-v1", r["issue"], role)
            seen_targets.add(token_hash(v["tokens"]))
            rows.append(
                dict(
                    id=k,
                    issue=r["issue"],
                    repo=r["repo"],
                    role=role,
                    prefix=prefix,
                    target=token_hash(v["tokens"]),
                    origin=token_hash(o["tokens"]),
                    rank=r["rank"],
                )
            )
            entries.append(
                dict(
                    id=k,
                    tokens=v["tokens"],
                    start=v["start"],
                    length=2048,
                    workers=[dict(prefix=prefix, origin=o)],
                    phase=role,
                    rank=r["rank"],
                )
            )
    if which == "train":
        assert not confirm & seen_targets
    else:
        assert confirm == seen_targets and {r["issue"] for r in rows} == set(
            read(LOCK)["actions"]
        )
    keep(
        seal,
        dict(
            source=digest(DEST),
            protocol=digest(PROTO),
            decisions=digest(LOCK) if which == "test" else None,
            rows=rows,
        ),
    )
    packet = dict(cases=entries, tau=TAU, design=digest(seal))
    root.mkdir(exist_ok=True)
    if (root / "attempt").exists():
        assert private_rows(root / "probe.json.gz") == packet
        return
    atomic_json(root / "probe.json.gz", packet)
    lines = []
    weights = []
    for line in (SOURCE_ROOT / "checksums").read_text().splitlines():
        h, n = line.split("  ")
        if n.startswith("model/"):
            weights.append(line)
            continue
        if n == "submit.sbatch":
            script = (SOURCE_ROOT / n).read_text()
            assert script.count("-u kv_stock_decode_repeat.py") == 1
            (root / n).write_text(
                script.replace(
                    "-u kv_stock_decode_repeat.py", "-u kv_local_mode_transfer.py"
                )
            )
        elif n != "probe.json.gz":
            assert digest(SOURCE_ROOT / n) == h
            copyfile(SOURCE_ROOT / n, root / n)
        lines.append(digest(root / n) + "  " + n)
    runner = "kv_local_mode_transfer.py"
    copyfile(Path("harness") / runner, root / runner)
    lines.append(digest(root / runner) + "  " + runner)
    (root / "checksums").write_text("\n".join(lines + weights) + "\n")
    copyfile(root / "checksums", OUT / (stage + "-inputs.sha256"))


def received(which):
    stage, root, seal = paths(which)
    acct = read(OUT / (stage + "-accounting.json"))
    sub = read(OUT / (stage + "-submission.json"))
    path = OUT / (stage + "-raw.json")
    raw = read(path)
    assert raw["design"] == digest(seal) and digest(path) == acct["files"]["raw.json"]
    assert (
        sub["job"] == acct["job"] == raw["job"]
        and acct["state"] == "COMPLETED"
        and acct["exit"] == "0:0"
    )
    assert (
        sub["checksums"] == digest(root / "checksums") == acct["files"]["inputs.sha256"]
    )
    assert "H100" in raw["device"] and "gres/gpu=1" in acct["tres"].split(",")
    out = {}
    for s, r in zip(read(seal)["rows"], raw["rows"], strict=True):
        assert s["id"] == r["id"] and r["role"] == s["role"]
        if r["control"]["passed"]:
            assert all(
                x == 0
                for x in [
                    *r["control"]["cache_max"].values(),
                    *r["control"]["logit_max"],
                ]
            )
            if r["role"] == "prior":
                assert 0 <= r["failed"] <= 2048
            else:
                m = r["measurement"]
                assert len(m["rounds"]) == 6 and len(m["quality"]) == 4
                assert all(
                    np.isfinite(list(p["ms"].values())).all()
                    and min(p["ms"].values()) > 0
                    for p in m["rounds"]
                )
        out[(s["issue"], s["role"])] = r
    return out


def savings(r):
    return float(
        np.median(
            [
                v["ms"]["prefix"] - v["ms"]["verified"]
                for v in r["measurement"]["rounds"]
            ]
        )
    )


def vectors(r, prior):
    o, p, t = reconstruct(r)
    meta = inputs(2048, o, p, t, 0)["previous"]
    x = np.r_[
        meta,
        r["prefix"],
        r["length"] - r["prefix"],
        r["previous"]["prefix"],
        r["previous"]["tokens"] - r["previous"]["prefix"],
    ]
    return dict(
        text=x,
        feedback=np.r_[x, prior["failed"] / 2048]
        if prior["control"]["passed"]
        else None,
    )


def fit(rows):
    x = np.array([q[0] for q in rows])
    y = np.array([q[1] for q in rows])
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    z = (x - center) / scale
    beta = np.linalg.solve(z.T @ z + len(y) * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        beta=beta.tolist(),
        intercept=float(y.mean()),
        n=len(y),
    )


def predict(m, x):
    return float(
        ((x - np.array(m["center"])) / m["scale"]) @ m["beta"] + m["intercept"]
    )


def lock():
    train = received("train")
    data = {}
    inputs_by_issue = {}
    selected = read(DEST)["selected"]
    for r in selected:
        tag = r["issue"]
        inputs_by_issue[tag] = vectors(r, train[tag, "prior"])
        if (
            r["panel"] == "development"
            and train[tag, "development"]["control"]["passed"]
        ):
            data[tag] = savings(train[tag, "development"])
    models = {}
    for k in ("text", "feedback"):
        examples = [
            (inputs_by_issue[tag][k], y)
            for tag, y in data.items()
            if inputs_by_issue[tag][k] is not None
        ]
        if examples:
            models[k] = fit(examples)
    assert "text" in models
    decisions = {}
    for r in selected:
        if r["panel"] != "confirmation":
            continue
        tag = r["issue"]
        vs = inputs_by_issue[tag]
        baseline = predict(models["text"], vs["text"])
        informed = (
            predict(models["feedback"], vs["feedback"])
            if "feedback" in models and vs["feedback"] is not None
            else baseline
        )
        decisions[tag] = dict(
            text_ms=baseline,
            feedback_ms=informed,
            text=baseline > 0,
            feedback=informed > 0,
            no_usable_history=vs["feedback"] is None,
        )
    assert not set(data) & decisions.keys()
    keep(
        LOCK,
        dict(
            protocol=digest(PROTO),
            source=digest(DEST),
            training=digest(OUT / "local-mode-train-raw.json"),
            models=models,
            training_gains=data,
            actions=decisions,
        ),
    )


def report():
    ys = received("test")
    acts = read(LOCK)["actions"]
    rows = []
    assert digest(LOCK) == read(paths("test")[2])["decisions"]
    for r in read(DEST)["selected"]:
        if r["panel"] != "confirmation":
            continue
        i = r["issue"]
        y = ys[i, "confirmation"]
        a = acts[i]
        entry = dict(
            issue=i,
            repo=r["repo"],
            tool=r["tool"],
            **a,
            qualified=y["control"]["passed"],
        )
        if entry["qualified"]:
            g = savings(y)
            entry.update(
                gain_ms=g,
                different_verified_top=sum(
                    not s["same_top"] for s in y["measurement"]["quality"]
                ),
                positions=len(y["measurement"]["quality"]),
            )
        rows.append(entry)
    contrasts = {}
    for base in ("fixed_verify", "prefix", "text", "oracle"):
        deltas = []
        repos = []
        changed = 0
        unresolved = []
        for r in rows:
            old = {
                "fixed_verify": True,
                "prefix": False,
                "text": r["text"],
                "oracle": r.get("gain_ms", 0) > 0,
            }[base]
            if not r["qualified"] and (old != r["feedback"] or base == "oracle"):
                unresolved.append(r["issue"])
                continue
            repos.append(r["repo"])
            changed += int(old != r["feedback"])
            deltas.append((int(r["feedback"]) - int(old)) * r.get("gain_ms", 0))
        comparisons = interval(deltas) if deltas else None
        contrasts[base] = dict(
            resolved=len(deltas),
            changes=changed,
            unresolved=unresolved,
            resolved_stats=comparisons,
            leave_one_repo_out={
                repo: float(
                    np.mean(
                        [
                            v
                            for v, label in zip(deltas, repos, strict=True)
                            if label != repo
                        ]
                    )
                )
                for repo in sorted(set(repos))
                if len(set(repos)) > 1
            },
            complete_mean=comparisons["mean"]
            if comparisons and not unresolved
            else None,
        )
    qualified = [r for r in rows if r["qualified"]]
    forecast_mae = (
        {
            k: float(np.mean([abs(r[k + "_ms"] - r["gain_ms"]) for r in qualified]))
            for k in ("text", "feedback")
        }
        if qualified
        else {}
    )
    tool_savings = {
        t: interval([r["gain_ms"] for r in qualified if r["tool"] == t])
        for t in sorted({r["tool"] for r in qualified})
    }
    keep(
        OUT / "local-mode-transfer-results.json",
        dict(
            choices=digest(LOCK),
            test=digest(OUT / "local-mode-test-raw.json"),
            rows=rows,
            feedback_over=contrasts,
            forecast_mae_ms=forecast_mae,
            verified_saving_by_tool=tool_savings,
            quality={
                arm: dict(
                    positions=sum(r.get("positions", 0) for r in rows),
                    different_top=sum(
                        r.get("different_verified_top", 0)
                        for r in rows
                        if arm == "fixed_verify" or (arm != "prefix" and r[arm])
                    ),
                )
                for arm in ("prefix", "fixed_verify", "text", "feedback")
            },
            prefix_wins=sum(r.get("gain_ms", 0) < 0 for r in rows),
            verify_wins=sum(r.get("gain_ms", 0) > 0 for r in rows),
            headroom_over_fixed_verify_ms=float(
                np.mean([max(0, -r["gain_ms"]) for r in rows if r["qualified"]])
            )
            if any(r["qualified"] for r in rows)
            else None,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "submit", "collect", "lock", "report"])
    p.add_argument("stage", choices=["train", "test"], nargs="?", default="train")
    arg = p.parse_args()
    stage, root, seal = paths(arg.stage)
    if arg.action == "prepare":
        prepare(arg.stage)
    elif arg.action == "submit":
        assert read(seal)["protocol"] == digest(PROTO)
        submit(root, stage, 8 if arg.stage == "train" else 4, publication=OUT)
    elif arg.action == "collect":
        collect(root, stage, seal, "local-mode.json", publication=OUT)
    elif arg.action == "lock":
        lock()
    else:
        report()
