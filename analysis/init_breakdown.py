#!/usr/bin/env python3
"""Engine start-up and warm-up breakdown, parsed from the job logs.

vLLM prints how long each start-up phase took; bench_tp.py prints when the
engine was ready and (newer runs) how long the warm-up generate call took.
This collects them per job so start-up cost can be reported separately from
the measured prefill/decode times.

  python analysis/init_breakdown.py            # all logs in results/logs
  -> results/init_breakdown.csv

Columns (seconds; empty if the log does not contain the line):
  weights_load_s   "Loading weights took"           (per worker; max over workers)
  model_load_s     "Model loading took ... and X seconds"
  compile_s        "torch.compile took X s in total" (0.3 s when the cache is warm)
  graph_capture_s  "Graph capturing finished in X secs" (sum of the capture passes)
  engine_init_s    "init engine (profile, create kv cache, warmup model) took X s"
  engine_ready_s   bench_tp.py "engine ready in X s" (LLM() constructor, wall clock)
  warmup_s         bench_tp.py "warm-up done in X s" (first generate call)
"""
import glob
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATS = {
    "weights_load_s": (r"Loading weights took ([\d.]+) seconds", max),
    "model_load_s": (r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds", max),
    "compile_s": (r"torch\.compile took ([\d.]+) s in total", max),
    "graph_capture_s": (r"Graph capturing finished in ([\d.]+) secs", None),
    "engine_init_s": (r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s", max),
    "engine_ready_s": (r"engine ready in ([\d.]+)s", max),
    "warmup_s": (r"warm-up done in ([\d.]+)s", max),
}


def parse(path):
    text = open(path, errors="ignore").read()
    row = {"log": os.path.basename(path)}
    m = re.search(r"args: (.*)", text)
    row["args"] = m.group(1).strip() if m else ""
    m = re.search(r"tensor_parallel_size=(\d+)", text)
    row["tp"] = int(m.group(1)) if m else None
    for col, (pat, how) in PATS.items():
        vals = [float(v) for v in re.findall(pat, text)]
        if not vals:
            row[col] = None
        elif how is None:
            # one capture pass per worker per phase; workers run in parallel, so sum
            # the passes of the first worker only (= half of all lines at TP=2)
            n = max(1, len(vals) // (row["tp"] or 1))
            row[col] = sum(vals[:n])
        else:
            row[col] = how(vals)
    row["ok"] = "== exit code 0" in text
    return row


def main():
    logs = sorted(glob.glob(os.path.join(ROOT, "results", "logs", "nano5_*.log")))
    rows = [parse(p) for p in logs]
    df = pd.DataFrame(rows)
    df = df[df["engine_ready_s"].notna()]
    out = os.path.join(ROOT, "results", "init_breakdown.csv")
    df.to_csv(out, index=False)
    cols = ["log", "tp", "weights_load_s", "compile_s", "graph_capture_s",
            "engine_init_s", "engine_ready_s", "warmup_s"]
    print(df[cols].to_string(index=False, max_colwidth=46))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
