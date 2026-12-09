"""Rebuttal E1: retimed numerator (job 523463) on the same stack as the E1 baseline.

This runs the unchanged estimator `kv_openhands_final_report.paired()` on the new two-card service
files. It uses a scratch output directory, so the archived results/kv/openhands_final stays
untouched. The original receipt digest check is replaced by the new job's receipt.

It then reruns dad-rebuttal/summarize_e1.py with its archive pointed at the retimed numerator.
- The bridge comparison then compares the same stack against itself.
- The percentage pairs the numerator and denominator measured on one stack.

  python3 -m analysis.rebuttal_e1_numerator
"""
import json
from pathlib import Path
import runpy
import shutil
import sys
import types

JOB = Path("../kv-exec-work/rebuttal-e1-numerator")
PUB = Path("results/rebuttal/e1")
SCRATCH = Path("../kv-rebuttal-work/e1-numerator")


def main():
    sys.modules.setdefault("jsonschema", types.SimpleNamespace(Draft7Validator=None))
    import analysis.kv_openhands_final_report as rep
    from analysis.kv_cache_residency import digest

    SCRATCH.mkdir(parents=True, exist_ok=True)
    for f in SCRATCH.iterdir():
        f.unlink()
    shutil.copy(Path("results/kv/openhands_final/panel.json"), SCRATCH / "panel.json")
    raw = {}
    for i in (0, 1):
        shutil.copy(JOB / "out" / f"card-{i}.json", SCRATCH / f"service-{i}.json")
        raw[f"service-{i}.json"] = digest(SCRATCH / f"service-{i}.json")
    (SCRATCH / "receipt.json").write_text(json.dumps(dict(raw=raw)))
    rep.OUT = SCRATCH
    rep.RECEIPT = SCRATCH / "receipt.json"
    rep.paired()
    timing = json.loads((SCRATCH / "timing.json").read_text())
    old = json.loads(Path("results/kv/openhands_final/timing.json").read_text())

    # summarize_e1 with ARCHIVE -> the retimed numerator
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    argv = sys.argv
    sys.argv = ["summarize_e1.py", "../dad-e1/card-0.json", "../dad-e1/card-1.json"]
    try:
        with redirect_stdout(buf):
            g = runpy.run_path("dad-rebuttal/summarize_e1.py", run_name="not_main")
            g["ARCHIVE"] = SCRATCH
            g["main"].__globals__["ARCHIVE"] = SCRATCH
            g["main"]()
    finally:
        sys.argv = argv
    same_stack = json.loads(buf.getvalue())
    out = dict(
        job="523463",
        su=json.loads((JOB / "receipt.json").read_text())["su"],
        controls=timing["controls"],
        numerator_retimed=dict(all_arrival_saved_ms=timing["all_arrival_saved_ms"],
                               secondary_sampling95_ms=timing["secondary_sampling95_ms"],
                               strata={k: dict(n=v["n"], mean_ms=v["mean_ms"], baseline_ms=v["baseline_ms"])
                                       for k, v in timing["strata"].items()}),
        numerator_archived=dict(all_arrival_saved_ms=old["all_arrival_saved_ms"],
                                secondary_sampling95_ms=old["secondary_sampling95_ms"],
                                strata={k: dict(n=v["n"], mean_ms=v["mean_ms"], baseline_ms=v["baseline_ms"])
                                        for k, v in old["strata"].items()}),
        same_stack_summary=same_stack,
        uuids=[json.loads((JOB / "out" / f"card-{i}.json").read_text())["uuid"] for i in (0, 1)],
    )
    raw_dir = PUB / "raw"
    for f in (JOB / "out").iterdir():
        shutil.copy(f, raw_dir / f"numerator-{f.name}")
    shutil.copy(JOB / "receipt.json", raw_dir / "numerator-receipt.json")
    shutil.copy(SCRATCH / "timing.json", PUB / "numerator-timing.json")
    (PUB / "numerator.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "uuids"}, indent=1))


if __name__ == "__main__":
    main()
