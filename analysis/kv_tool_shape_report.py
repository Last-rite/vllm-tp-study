"""Replay fixed-donor, nested-mask contrasts in the SWE shape diagnostic."""
import itertools
import gzip
import hashlib
import random
from statistics import median

from analysis.kv_causal_tools import OUT, read_gzip
from analysis.kv_context_overlap import write
from analysis.kv_paired_report import read


def summarize():
    path = OUT/"shape-samples.json.gz"
    expected, name = (OUT/"shape-output-sha256").read_text().split()
    assert name == "shape.json"
    with gzip.open(path, "rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest() == expected
    raw = read_gzip(path)
    primary = read(OUT/"summary.json")
    first = "hgrecco__pint-pandas-204"
    second = next(r["task"] for r in primary["tasks"] if r["task"]!=first and r["length"]-r["eligible"]<=829 and r["length"]>=835)
    assert [c["request"] for c in raw["cases"]] == [first, second]
    estimates = []
    counts = tuple(range(829,836))
    for c in raw["cases"]:
        samples = c["samples"]
        assert len(samples) == 8*2*2*len(counts)
        for rep in range(8):
            order = list(itertools.product("AB",("prefix","permuted"),counts))
            random.Random(417+rep//2).shuffle(order)
            if rep%2:
                order.reverse()
            assert [(s["worker"],s["layout"],s["k"]) for s in samples if s["rep"]==rep] == order
        for w,layout in itertools.product("AB",("prefix","permuted")):
            subset = {(s["rep"],s["k"]):s for s in samples if s["worker"]==w and s["layout"]==layout}
            diffs = {}
            for k in counts[1:]:
                delta = {key:[subset[rep,k][key]-subset[rep,k-1][key] for rep in range(8)] for key in ("wall_ms","upper_ms")}
                diffs[str(k)] = {key:dict(median=median(vals),minimum=min(vals),maximum=max(vals)) for key,vals in delta.items()}
            estimates.append(dict(task=c["request"],worker=w,layout=layout,adjacent_deltas=diffs))
    return dict(job=raw["job"],gpu=raw["gpu"],conditions=estimates,
                all_wall_deltas_above_2ms=all(r["adjacent_deltas"]["832"]["wall_ms"]["median"]>2 for r in estimates))


if __name__ == "__main__":
    s=summarize()
    write(OUT/"shape-summary.json",s)
    for c in s["conditions"]:
        print(c["task"],c["worker"],c["layout"],*(round(c["adjacent_deltas"]["832"][key]["median"],3) for key in ("wall_ms","upper_ms")))
