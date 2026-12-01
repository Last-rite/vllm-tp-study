#!/usr/bin/env python3
"""P2/P3 answer quality with copied KV: summary per variant, with paired bootstrap CIs.

Input: results/raw/kvqual_h100_qwen3-8b_*.csv (harness/kvreuse_probe.py quality).
Output: results/analysis/kvreuse/kv_quality.csv and stdout table.
  f1_gold    : token F1 against the HotpotQA answer
  f1_dense   : token F1 against the dense (no reuse) answer of the same request
  same_dense : fraction of answers identical (after normalization) to the dense answer
  d_f1_gold  : mean paired difference f1_gold(variant) - f1_gold(dense), 95% bootstrap CI
  reused_frac: reused rows / candidate rows (rows of passages that had a copy)
"""
import csv
import glob
import random
import re
import string
import sys


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def main():
    files = sys.argv[1:] or sorted(glob.glob("results/raw/kvqual_h100_qwen3-8b_*.csv"))
    rows = [r for f in files for r in csv.DictReader(open(f))]
    by = {}
    for r in rows:
        by.setdefault(r["variant"], {})[r["r"] + "|" + r["qid"]] = r
    dense = by["dense"]
    keys = sorted(dense)
    out = []
    rng = random.Random(0)
    for v in ["dense"] + [k for k in by if k != "dense"]:
        d = by[v]
        ks = [k for k in keys if k in d]
        fg = [float(d[k]["f1_gold"]) for k in ks]
        fd = [float(d[k]["f1_dense"]) for k in ks]
        same = [norm(d[k]["pred"]) == norm(dense[k]["pred"]) for k in ks]
        diff = [float(d[k]["f1_gold"]) - float(dense[k]["f1_gold"]) for k in ks]
        boots = []
        for _ in range(2000):
            sm = [diff[rng.randrange(len(diff))] for _ in diff]
            boots.append(sum(sm) / len(sm))
        boots.sort()
        rf = sum(int(d[k]["reused_rows"]) for k in ks) / max(1, sum(int(d[k]["copy_rows"]) for k in ks))
        out.append(dict(variant=v, n=len(ks), reused_frac=round(rf, 3),
                        f1_gold=round(sum(fg) / len(fg), 4), f1_dense=round(sum(fd) / len(fd), 4),
                        same_dense=round(sum(same) / len(same), 4),
                        d_f1_gold=round(sum(diff) / len(diff), 4),
                        d_f1_lo=round(boots[49], 4), d_f1_hi=round(boots[1949], 4)))
    with open("results/analysis/kvreuse/kv_quality.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
