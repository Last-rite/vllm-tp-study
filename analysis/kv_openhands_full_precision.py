"""Seal the original failing H100 prefix split, then validate its numerical diagnostics."""

import argparse
from pathlib import Path
from shutil import copyfile
import math

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_output_quality import collect, submit
from analysis.kv_openhands_cumulative_prefix import (
    ROOT as PREVIOUS,
    SEAL as PILOT,
    STAGE as PILOT_STAGE,
    OUT,
)
from analysis.kv_overnight_screen import PRIVATE, atomic_json, private_rows
from analysis.kv_recurrence_inputs import token_hash

STAGE = "openhands-full-prefix-precision"
ROOT = PRIVATE / STAGE
SEAL = OUT / (STAGE + "-design.json")
PROTOCOL = OUT / "full-prefix-precision-protocol.md"
STOP = OUT / (PILOT_STAGE + "-stopped-results.json")
MANIFEST = OUT / (STAGE + "-inputs.sha256")


def prepare():
    prior, stop = read(PILOT), read(STOP)
    row = prior["rows"][0]
    (incident,) = stop["observations"]
    assert (
        stop["timed"] == 0
        and stop["design"] == digest(PILOT)
        and incident["issue"] == row["issue"]
        and incident["worker"] == 0
    )
    manifest = dict(
        line.split("  ")[::-1]
        for line in (OUT / (PILOT_STAGE + "-inputs.sha256")).read_text().splitlines()
    )
    assert digest(PREVIOUS / "probe.json.gz") == manifest["probe.json.gz"]
    frozen = private_rows(PREVIOUS / "probe.json.gz")
    case = frozen["cases"][0]
    assert (
        frozen["design"] == digest(PILOT)
        and case["id"] == row["id"]
        and token_hash(case["target"]["tokens"]) == row["target"]
    )
    entry = dict(
        id=row["id"],
        tokens=case["target"]["tokens"],
        prefix=case["workers"][0]["prefix"],
        start=case["target"]["start"],
        length=case["length"],
    )
    assert (len(entry["tokens"]), entry["prefix"], entry["start"], entry["length"]) == (
        incident["n"],
        incident["prefix"],
        row["start"],
        2048,
    )
    keep(
        SEAL,
        dict(
            protocol=digest(PROTOCOL),
            pilot=digest(PILOT),
            stopped=digest(STOP),
            rows=[
                dict(
                    id=row["id"],
                    target=row["target"],
                    issue=row["issue"],
                    worker=0,
                    prefix=entry["prefix"],
                    n=incident["n"],
                    start=entry["start"],
                    length=entry["length"],
                )
            ],
        ),
    )
    ROOT.mkdir(exist_ok=True)
    packet = dict(design=digest(SEAL), case=entry)
    if (ROOT / "attempt").exists():
        assert private_rows(ROOT / "probe.json.gz") == packet
        return
    atomic_json(ROOT / "probe.json.gz", packet)
    for name in (
        "kv_executor.py",
        "kv_packed_prefill.py",
        "kv_anchor_attention.py",
        "kv_cumulative_prefix.py",
    ):
        assert digest(PREVIOUS / name) == manifest[name]
        copyfile(PREVIOUS / name, ROOT / name)
    runner = "kv_full_prefix_precision.py"
    copyfile(Path("harness") / runner, ROOT / runner)
    template = (PREVIOUS / "submit.sbatch").read_text()
    assert template.count("-u kv_cumulative_prefix.py") == 1
    (ROOT / "submit.sbatch").write_text(
        template.replace("-u kv_cumulative_prefix.py", "-u " + runner).replace(
            "kv-hybrid", "kv-precision"
        )
    )
    names = [
        "probe.json.gz",
        "submit.sbatch",
        "kv_executor.py",
        "kv_packed_prefill.py",
        "kv_anchor_attention.py",
        "kv_cumulative_prefix.py",
        runner,
    ]
    lines = [f"{digest(ROOT / n)}  {n}" for n in names] + [
        f"{h}  {n}" for n, h in manifest.items() if n.startswith("model/")
    ]
    (ROOT / "checksums").write_text("\n".join(lines) + "\n")
    copyfile(ROOT / "checksums", MANIFEST)


def report():
    raw_path = OUT / (STAGE + "-raw.json")
    raw = read(raw_path)
    design = read(SEAL)
    job = read(OUT / (STAGE + "-accounting.json"))
    submission = read(OUT / (STAGE + "-submission.json"))
    assert (
        design["stopped"] == digest(STOP)
        and design["protocol"] == digest(PROTOCOL)
        and raw["design"] == digest(SEAL)
    )
    assert (
        job["job"] == submission["job"] == raw["job"]
        and job["state"] == "COMPLETED"
        and job["exit"] == "0:0"
    )
    assert job["files"]["raw.json"] == digest(raw_path) and job["files"][
        "inputs.sha256"
    ] == submission["checksums"] == digest(MANIFEST)
    assert (
        "gres/gpu=1" in job["tres"].split(",")
        and "H100" in raw["device"]
        and raw["allow_tf32"] is False
    )
    (row,) = raw["rows"]
    assert row["id"] == design["rows"][0]["id"] and len(row["dense_fp32_vs_bf16"]) == 4
    assert set(row["precision"]) == {"bfloat16", "float32"}
    stats = {}
    for dtype, out in row["precision"].items():
        assert (
            len(out["teacher"]) == 3
            and out["teacher"] == row["precision"]["bfloat16"]["teacher"]
        )
        assert all(len(v) == 4 for v in out["tops"].values())
        assert out["teacher"] == [
            s["argmax"] for s in row["precision"]["bfloat16"]["tops"]["dense"][:3]
        ]
        ds = {}
        for k, v in out["pairs"].items():
            assert len(v["logits"]) == 4
            xs = [z["max_abs"] for z in v["logits"]]
            assert all(math.isfinite(x) and x >= 0 for x in xs)
            a, b = k.split("_vs_")
            assert [z["same_top"] for z in v["logits"]] == [
                x["argmax"] == y["argmax"]
                for x, y in zip(out["tops"][a], out["tops"][b], strict=True)
            ]
            errors = v["last_token_residual_max_by_block"]
            assert len(errors) == len(v["last_token_residual_rms_by_block"]) == 36
            ds[k] = dict(
                max_logit=max(xs),
                by_position=xs,
                top_matches=sum(z["same_top"] for z in v["logits"]),
                max_kl=max(z["kl"] for z in v["logits"]),
                first_differing_block=next(
                    (j + 1 for j, e in enumerate(errors) if e > 0), None
                ),
                residual_max=max(errors),
            )
        assert set(ds) == {
            "dense_vs_repeat",
            "dense_vs_prefix",
            "prefix_vs_packed",
            "dense_vs_packed",
        }
        cs = out["cache_max_by_block"]
        assert set(cs) == {
            "prefix_keys",
            "prefix_values",
            "suffix_keys",
            "suffix_values",
        } and all(len(v) == 36 for v in cs.values())
        stats[dtype] = dict(
            comparisons=ds,
            cache_max={k: max(v) for k, v in cs.items()},
            dense_margins=[z["margin"] for z in out["tops"]["dense"]],
            peak_gib=out["peak_gib"],
        )
    single = stats["float32"]["comparisons"]["dense_vs_prefix"]
    low = stats["bfloat16"]["comparisons"]["dense_vs_prefix"]
    repeat_ok = all(
        s["comparisons"]["dense_vs_repeat"]["max_logit"] == 0
        and s["comparisons"]["dense_vs_repeat"]["residual_max"] == 0
        for s in stats.values()
    )
    keep(
        OUT / (STAGE + "-results.json"),
        dict(
            design=digest(SEAL),
            raw=digest(raw_path),
            job=job["job"],
            gpu_seconds=job["gpu_seconds"],
            estimated_su=job["gpu_seconds"] / 72,
            stock_precision_pattern=bool(
                repeat_ok
                and single["top_matches"] == 4
                and single["max_logit"] < 0.01
                and low["max_logit"] > 0
                and single["max_logit"] <= low["max_logit"] / 10
            ),
            dense_repeats_identical=repeat_ok,
            stats=stats,
        ),
    )
    for dtype, s in stats.items():
        print(
            dtype,
            {k: v["by_position"] for k, v in s["comparisons"].items()},
            s["cache_max"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "submit", "collect", "report"))
    action = p.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "submit":
        assert digest(ROOT / "checksums") == digest(MANIFEST) and read(SEAL)[
            "protocol"
        ] == digest(PROTOCOL)
        submit(ROOT, STAGE, 5, publication=OUT)
    elif action == "collect":
        collect(ROOT, STAGE, SEAL, "precision.json", publication=OUT)
    else:
        report()
