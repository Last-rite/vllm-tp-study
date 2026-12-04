"""Evaluate stock decoder repeatability and recover the locked panel when qualification passes."""

import argparse
from pathlib import Path
from shutil import copyfile
from statistics import mean

from analysis import kv_matched_prefix_service as original
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_output_quality import collect, submit
from analysis.kv_overnight_screen import PRIVATE, atomic_json, private_rows

OUT = original.OUT
STAGE = "openhands-stock-decode-repeat"
PROTOCOL = OUT / "stock-decode-repeat-protocol.md"
SEAL = OUT / (STAGE + "-design.json")
MANIFEST = OUT / (STAGE + "-inputs.sha256")
ROOT = PRIVATE / STAGE


def prepare():
    old = read(original.SEAL)
    blocked = OUT / (original.STAGE + "-results.json")
    stop = read(blocked)
    assert stop["stopped"] and not stop["timed"] and len(stop["controls"]) == 1
    assert stop["controls"][0]["issue"] == old["rows"][0]["issue"]
    keep(
        SEAL,
        dict(
            protocol=digest(PROTOCOL),
            roster=digest(original.SEAL),
            stopped=digest(blocked),
            rows=old["rows"],
        ),
    )
    prior = private_rows(original.ROOT / "probe.json.gz")
    assert prior["design"] == digest(original.SEAL)
    packet = dict(prior, design=digest(SEAL))
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "attempt").exists():
        assert private_rows(ROOT / "probe.json.gz") == packet
        return
    atomic_json(ROOT / "probe.json.gz", packet)
    lines = []
    names = [s.split("  ") for s in original.MANIFEST.read_text().splitlines()]
    for h, n in names:
        if n.startswith("model/"):
            continue
        if n == "submit.sbatch":
            text = (original.ROOT / n).read_text()
            assert text.count("-u kv_matched_prefix_service.py") == 1
            (ROOT / n).write_text(
                text.replace(
                    "-u kv_matched_prefix_service.py", "-u kv_stock_decode_repeat.py"
                )
            )
        elif n == "kv_matched_prefix_service.py":
            copyfile(Path("harness") / n, ROOT / n)
        elif n != "probe.json.gz":
            assert digest(original.ROOT / n) == h
            copyfile(original.ROOT / n, ROOT / n)
        lines.append(f"{digest(ROOT / n)}  {n}")
    runner = "kv_stock_decode_repeat.py"
    copyfile(Path("harness") / runner, ROOT / runner)
    lines.append(f"{digest(ROOT / runner)}  {runner}")
    lines.extend(f"{h}  {n}" for h, n in names if n.startswith("model/"))
    (ROOT / "checksums").write_text("\n".join(lines) + "\n")
    copyfile(ROOT / "checksums", MANIFEST)


def placement_summary(timing, design):
    """Exploratory fixed-placement contrast under the recorded equal waits."""
    issues = []
    for meta in design["rows"]:
        if meta["phase"] != "holdout":
            continue
        rows = [x for x in timing["timed"] if x["issue"] == meta["issue"]]
        assert (
            meta["gap_ms"] == 0
            and len(rows) == 2
            and rows[0]["prefix"] != rows[1]["prefix"]
        )
        chosen = max(rows, key=lambda x: x["prefix"])
        best = min(rows, key=lambda x: x["median_ms"]["verified"])
        issues.append(
            dict(
                issue=meta["issue"],
                worker=chosen["worker"],
                same_worker_paired_saving_ms=chosen["saved_ms"],
                longest_prefix_ms=chosen["median_ms"]["prefix"],
                verified_ms=chosen["median_ms"]["verified"],
                hindsight_verified_worker=best["worker"],
                additional_hindsight_ms=chosen["median_ms"]["verified"]
                - best["median_ms"]["verified"],
            )
        )
    keep(
        OUT / (STAGE + "-placement.json"),
        dict(
            design=digest(SEAL),
            timing=digest(OUT / (STAGE + "-results.json")),
            issues=issues,
            same_worker_mean_saving_ms=mean(
                x["same_worker_paired_saving_ms"] for x in issues
            ),
            mean_additional_hindsight_ms=mean(
                x["additional_hindsight_ms"] for x in issues
            ),
        ),
    )


def report():
    raw = read(OUT / (STAGE + "-raw.json"))
    receipt = read(OUT / (STAGE + "-accounting.json"))
    sub = read(OUT / (STAGE + "-submission.json"))
    design = read(SEAL)
    assert (
        raw["job"] == receipt["job"] == sub["job"]
        and raw["design"] == digest(SEAL)
        and design["roster"] == digest(original.SEAL)
    )
    assert (
        receipt["state"] == "COMPLETED"
        and receipt["exit"] == "0:0"
        and "gres/gpu=1" in receipt["tres"].split(",")
    )
    assert (
        receipt["files"]["raw.json"] == digest(OUT / (STAGE + "-raw.json"))
        and receipt["files"]["inputs.sha256"] == digest(MANIFEST) == sub["checksums"]
    )
    assert (
        design["protocol"] == digest(PROTOCOL)
        and design["rows"] == read(original.SEAL)["rows"]
        and "H100" in raw["device"]
    )
    d = raw["decode_diagnostic"]
    assert (
        d["id"] == design["rows"][0]["id"]
        and d["worker"] == 0
        and len(d["teacher"]) == 3
    )
    for xs in d["decoders"].values():
        assert [x["arm"] for x in xs] == [
            "stock_repeat_1",
            "packed",
            "stock_repeat_2",
        ] and all(len(x["delta"]) == len(x["same_top"]) == 4 for x in xs)
    passed = (
        all(max(r["delta"]) == 0 for r in d["decoders"]["math"])
        and max(d["cache_max"].values()) == 0
    )
    assert d["passed"] == passed
    if passed:
        original.report(STAGE, SEAL, MANIFEST, PROTOCOL)
        timing = read(OUT / (STAGE + "-results.json"))
        if not timing["stopped"]:
            placement_summary(timing, design)
    else:
        assert all(r["status"] == "unvisited" and not r["workers"] for r in raw["rows"])
        keep(
            OUT / (STAGE + "-results.json"),
            dict(
                job=raw["job"],
                raw=digest(OUT / (STAGE + "-raw.json")),
                design=digest(SEAL),
                stopped=True,
                reason="decoder qualification",
                timed=[],
                gpu_seconds=receipt["gpu_seconds"],
                estimated_su=receipt["gpu_seconds"] / 72,
            ),
        )
    print(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "submit", "collect", "report"))
    a = p.parse_args().action
    if a == "prepare":
        prepare()
    elif a == "submit":
        assert digest(MANIFEST) == digest(ROOT / "checksums") and read(SEAL)[
            "protocol"
        ] == digest(PROTOCOL)
        submit(ROOT, STAGE, 6, publication=OUT)
    elif a == "collect":
        collect(ROOT, STAGE, SEAL, "service.json", publication=OUT)
    else:
        report()
