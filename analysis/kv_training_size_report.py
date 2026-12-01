"""Compare six locked placements using article-level pairing and equal overlap-dose weights."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

from analysis.kv_context_overlap import DOSES, write
from analysis.kv_history_report import paired
from analysis.kv_history_sweep import digest
from analysis.kv_training_size_inputs import OUT, SIZES


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row)
    families = sorted(grouped)
    if len({len(grouped[key]) for key in families}) != 1:
        raise ValueError("families need equal numbers of settings")
    def family_average(series):
        return np.array([np.mean([series(r) for r in grouped[key]]) for key in families])
    oracle = family_average(lambda r:min(r["active"]))
    results, gains = {}, {}
    for n in SIZES:
        base, extra = f"exact_{n}", f"exact_l1_{n}"
        def cost(r,model):
            return r["active"][r["chosen"][model]]
        baseline = family_average(lambda r:cost(r,base))
        augmented = family_average(lambda r:cost(r,extra))
        gain = baseline-augmented
        gains[n] = gain
        results[n] = dict(metadata_rows=float(baseline.mean()), l1_rows=float(augmented.mean()),
                          metadata_headroom=float((baseline-oracle).mean()), l1_headroom=float((augmented-oracle).mean()),
                          gain=paired(gain), family_gains=dict(zip(families,gain.tolist(),strict=True)),
                          family_wins_ties_losses=[int((gain>0).sum()),int((gain==0).sum()),int((gain<0).sum())],
                          changed_placements=sum(r["chosen"][base] != r["chosen"][extra] for r in rows))
    return dict(sizes=results, gain_change_32_minus_8=paired(gains[32]-gains[8]),
                oracle_rows=float(oracle.mean()), settings=len(rows), unique_prompts=len({r["token_id"] for r in rows}))


def report(out):
    seal = json.loads((out/"seal.json").read_text())
    for key,name in (("choices","choices.json"),("fits","fits.json"),("protocol","protocol.md")):
        assert digest(out/name) == seal[key]
    fit = json.loads((out/"fits.json").read_text())
    assert digest(out/"split.json")==fit["split"]
    expected = set(json.loads((out/"split.json").read_text())["holdout"])
    rows = json.loads((out/"choices.json").read_text())
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["request"]].append(r)
    assert {r["family"] for r in rows} == expected and len(expected)==16
    keys = {f"{arm}_{n}" for arm in ("exact","exact_l1") for n in SIZES}
    for req, rr in grouped.items():
        assert {(r["k"],r["side"]) for r in rr}=={(k,s) for k in DOSES for s in ("near","far")} and len(rr)==10
        with np.load(out/"observations"/(req+".npz")) as data:
            assert str(data["seal"]) == digest(out/"seal.json")
            assert set(data.files)-{"seal"} == {r["token_id"] for r in rr}
            for r in rr:
                assert set(r["chosen"]) == keys
                scores = data[r["token_id"]]
                assert scores.shape[0]==2 and np.isfinite(scores).all()
                r["active"] = (r["tokens"]-(scores<=fit["tau"]).sum(1)).tolist()
        for k in (0,40):
            a,b = [r for r in rr if r["k"]==k]
            assert a["token_id"]==b["token_id"] and a["chosen"]==b["chosen"]
    overall = summarize(rows)
    assert (overall["settings"],overall["unique_prompts"])==(160,128)
    return dict(overall=overall, by_dose={k:summarize([r for r in rows if r["k"]==k]) for k in DOSES},
                measurements=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    out = parser.parse_args().out
    write(out/"report.json", report(out))
