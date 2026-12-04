"""Prepare historical inputs only, seal placements, then score against saved target rows."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from analysis.kv_attention_ablation import MARGIN, OUT, choice, read, summarize
from analysis.kv_chronological_history import OUT as CHRONO, WORK, digest
from analysis.kv_context_overlap import write

MEASURED = CHRONO / "measured"
NAMES = ("A", "B", "A2", "B2")


def prepare(repo, work):
    work.mkdir(exist_ok=True, parents=True)
    manifest = read(CHRONO / "pilot-manifest.json")
    payload = WORK / "pilot-inputs.json.gz"
    assert digest(payload) == manifest["inputs"]
    with gzip.open(payload, "rt") as stream:
        ds = json.load(stream)
    choices = read(MEASURED / "choices.json")
    calib = read(OUT / "N44-lock.json")["calibration"]
    base = read(MARGIN / "N44-lock.json")
    assert [c["task"] for c in choices] == [e["task"] for e in ds["episodes"]] == manifest["tasks"]
    hist_inputs, refs = [], {}
    selected = {r["task"] for r in choices if r["close"]}
    assert len(selected) == 8
    with np.load(repo / "results/raw/kvroute_swe_h100_qwen3-8b.npz") as archive:
        ids, pairs, rows = (archive[k] for k in ("episode", "pair", "row"))
        l1, weighted = archive["l1"], archive["s"]
    with np.load(MEASURED / "historical-scores.npz") as history:
        for group in ("controls", "episodes"):
            for i, e in enumerate(ds[group]):
                if group == "episodes" and e["task"] not in selected:
                    continue
                key = f"{group}-{i}"
                hist_inputs.append(dict(key=key, task=e["task"], length=e["length"],
                                        views={w: e["views"][w] for w in NAMES}))
                for w, letter in enumerate(("A", "B")):
                    index = key + "-" + letter
                    if group == "controls":
                        keep = (ids == i) & (pairs == w)
                        order = np.argsort(rows[keep])
                        assert np.array_equal(rows[keep][order], np.arange(e["length"]))
                        refs[index + "-raw"] = l1[keep][order]
                        scores = weighted[keep][order]
                    else:
                        scores = history[f"{i}_{letter}2"]
                    refs[index + "-flags"] = scores > base["tau"]
    assert len(hist_inputs) == 12
    body = dict(tau=base["tau"], threshold=calib["threshold"], inputs=hist_inputs)
    with (work / "history.json.gz").open("wb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
            zipped.write(json.dumps(body, separators=(",", ":")).encode())
    np.savez_compressed(work / "reference.npz", **refs)
    shared = {"model-00001-of-00005.safetensors", "config.json", "kvreuse_probe.py",
              "kv_chronological_reference.py", "kv_chronological_pilot.py"}
    hashes = {}
    for line in (MEASURED / "reference-checksums").read_text().splitlines():
        sha, name = line.split()
        if name in shared:
            hashes[name] = sha
    assert set(hashes) == shared
    for path in (work / "history.json.gz", Path("harness/kv_attention_transfer.py"),
                 Path("scripts/nano5/attention_transfer.sbatch")):
        hashes[path.name] = digest(path)
    (work / "transfer-checksums").write_text("".join(f"{sha}  {k}\n" for k, sha in sorted(hashes.items())))
    write(OUT / "transfer-manifest.json", dict(
        inputs=digest(work / "history.json.gz"), reference=digest(work / "reference.npz"),
        job_inputs=digest(work / "transfer-checksums"),
        fit=digest(OUT / "N44-lock.json"), tasks=sorted(selected),
        historical_flags=sum(len(v) for k, v in refs.items() if k.endswith("-flags")),
        raw_control_rows=sum(len(v) for k, v in refs.items() if k.endswith("-raw"))))


def placements(work):
    manifest = read(OUT / "transfer-manifest.json")
    assert digest(OUT / "N44-lock.json") == manifest["fit"]
    assert digest(work / "history.json.gz") == manifest["inputs"]
    assert digest(work / "reference.npz") == manifest["reference"]
    lock = read(OUT / "N44-lock.json")
    tau = read(MARGIN / "N44-lock.json")["tau"]
    threshold = lock["calibration"]["threshold"]
    sealed = read(MEASURED / "choices.json")
    dispatch = read(MEASURED / "dispatch-metadata.json")
    result = []
    with gzip.open(work / "history.json.gz", "rt") as stream:
        inputs = json.load(stream)["inputs"]
    with np.load(work / "reference.npz") as ref, np.load(work / "scores.npz") as new:
        assert len(new.files) == 4 * len(inputs)
        for e in inputs:
            for w in ("A", "B"):
                key = e["key"] + "-" + w
                raw = new[key + "-raw"]
                scores = new[key + "-weighted"]
                assert raw.shape == scores.shape == (e["length"],)
                assert np.isfinite(raw).all() and (raw >= 0).all() and np.isfinite(scores).all()
                np.testing.assert_array_equal(scores > tau, ref[key + "-flags"])
                if e["key"].startswith("controls-"):
                    expected = ref[key + "-raw"]
                    np.testing.assert_allclose(raw, expected, rtol=2e-5, atol=2e-8)
                    np.testing.assert_array_equal(raw > threshold, expected > threshold)
        for i, (r, m) in enumerate(zip(sealed, dispatch, strict=True)):
            assert r["task"] == m["task"]
            assert r["close"] == (r["task"] in manifest["tasks"])
            meta = r["metadata"]
            row = dict(request=r["task"], family=r["task"], close=r["close"], metadata=meta, weighted=r["latest"])
            if r["close"]:
                rates = [float(np.mean(new[f"episodes-{i}-{w}-raw"] > threshold)) for w in ("A", "B")]
                row["unweighted"] = choice(m["delta"], rates, lock["fits"]["unweighted"], True, meta)
                row["unweighted_fractions"] = rates
            else:
                assert row["weighted"] == meta
                row["unweighted"] = meta
            result.append(row)
    return dict(scores=digest(work / "scores.npz"), manifest=digest(OUT / "transfer-manifest.json"), choices=result)


def audit(work):
    """Replay the transfer evaluation using only checked-in features and H100 row arrays."""
    manifest = read(OUT / "transfer-manifest.json")
    lock = read(OUT / "transfer-lock.json")
    assert digest(OUT / "transfer-manifest.json") == lock["manifest"]
    assert digest(work / "reference.npz") == manifest["reference"]
    assert digest(work / "scores.npz") == lock["scores"]
    assert digest(OUT / "N44-lock.json") == manifest["fit"]
    fit = read(OUT / "N44-lock.json")
    base = read(MARGIN / "N44-lock.json")
    tau = base["tau"]
    thresholds = dict(weighted=tau, unweighted=fit["calibration"]["threshold"])
    metadata = read(MEASURED / "dispatch-metadata.json")
    costs = {}
    totals = dict(metadata=0, weighted=0, unweighted=0)
    flag_rows = control_rows = 0
    max_raw_error = 0.
    eligible = []
    with (np.load(work / "reference.npz") as ref, np.load(work / "scores.npz") as acquired,
          np.load(MEASURED / "target-scores.npz") as targets):
        for key in ref.files:
            prefix, tag = key.rsplit("-", 1)
            if tag == "flags":
                np.testing.assert_array_equal(acquired[prefix + "-weighted"] > tau, ref[key])
                flag_rows += ref[key].size
            else:
                assert tag == "raw"
                np.testing.assert_allclose(acquired[key], ref[key], rtol=2e-5, atol=2e-8)
                np.testing.assert_array_equal(acquired[key] > thresholds["unweighted"], ref[key] > thresholds["unweighted"])
                control_rows += ref[key].size
                max_raw_error = max(max_raw_error, float(np.abs(acquired[key] - ref[key]).max()))
        for i, (m, r) in enumerate(zip(metadata, lock["choices"], strict=True)):
            assert m["task"] == r["request"] == r["family"]
            x = np.array(m["delta"])
            gap = x @ base["fits"]["metadata"]
            close = abs(gap) <= base["cut"]
            assert r["close"] == close and r["metadata"] == int(gap > 0)
            if close:
                eligible.append(m["task"])
            for arm, tag in (("weighted", "weighted"), ("unweighted", "raw")):
                score = gap
                if close:
                    a, b = (acquired[f"episodes-{i}-{w}-{tag}"] for w in ("A", "B"))
                    assert a.shape == b.shape == (m["length"],)
                    diff = (a > thresholds[arm]).mean() - (b > thresholds[arm]).mean()
                    score = np.r_[x, diff] @ fit["fits"][arm]
                assert r[arm] == int(score > 0)
            costs[m["task"]] = [int(np.count_nonzero(targets[f"{i}_{w}"] > tau)) for w in ("A", "B")]
            for policy in totals:
                totals[policy] += costs[m["task"]][r[policy]]
    assert sorted(eligible) == manifest["tasks"]
    assert (flag_rows, control_rows) == (manifest["historical_flags"], manifest["raw_control_rows"])
    assert summarize(lock["choices"], costs) == read(OUT / "transfer-results.json")
    return dict(weighted_flags_verified=flag_rows, raw_control_rows_verified=control_rows,
                maximum_raw_absolute_error=max_raw_error, total_active_rows=totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "freeze", "evaluate", "audit"))
    p.add_argument("work", type=Path)
    p.add_argument("--repo", type=Path, default=Path("../kv-hengliao-evidence"))
    args = p.parse_args()
    if args.stage == "prepare":
        prepare(args.repo, args.work)
    elif args.stage == "freeze":
        path = OUT / "transfer-lock.json"
        assert not path.exists()
        write(path, placements(args.work))
    elif args.stage == "audit":
        print(json.dumps(audit(args.work), sort_keys=True))
    else:
        lock = read(OUT / "transfer-lock.json")
        assert placements(args.work) == lock
        costs = {r["task"]: r["cost"] for r in read(MEASURED / "outcomes.json")}
        write(OUT / "transfer-results.json", summarize(lock["choices"], costs))
