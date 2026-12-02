"""Freeze a small routing-blind and an explicitly routing-enriched SQuAD timing shard."""
import gzip
import hashlib
import json
from pathlib import Path

from analysis.kv_context_overlap import write
from analysis.kv_nano5_history_gate import inputs, digest
from analysis.kv_verifier_margin import OUT as MARGIN

OUT = Path("results/kv/paired_executor")


def prepare():
    files, eps = inputs(Path("../kv-hengliao-evidence"), "N42")
    lock = json.loads((MARGIN / "N42-lock.json").read_text())
    choices = {r["request"]: r["gated"] for r in lock["choices"]}
    eligible = [e for e in eps if e["split"] == "validation" and not e["identical_donors"]
                and max(len(x["tokens"]) for x in [*e["donors"], e["target"]]) <= 1024]
    eligible.sort(key=lambda e: hashlib.sha256(e["request"].encode()).digest())
    selected, families = [], set()
    for group, quota in (("unconditioned", 4), ("disagreement", 2)):
        rows = []
        for e in eligible:
            r = choices[e["request"]]
            if e["family"] in families or (group == "disagreement" and r["metadata"] == r["failed"]):
                continue
            t = e["target"]
            matched = list(range(t["start"], t["start"] + e["length"]))
            anchors = t["question"][-32:]
            mandatory = sorted({*anchors, len(t["tokens"])-1})
            assert not (set(matched) & set(mandatory))
            donors = {}
            for w, d in zip("AB", e["donors"], strict=True):
                assert d["tokens"][d["start"]:d["start"]+len(matched)] == t["tokens"][t["start"]:t["start"]+len(matched)]
                donors[w] = dict(generation=e["request"] + "-" + w, tokens=d["tokens"], start=d["start"])
            rows.append(dict(request=e["request"], family=e["family"], group=group, tokens=t["tokens"],
                             matched=matched, anchors=anchors, mandatory=mandatory, donors=donors,
                             metadata=r["metadata"], history=r["failed"], answers=e["answers"]))
            families.add(e["family"])
            if len(rows) == quota:
                break
        selected.extend(rows)
    payload = dict(tau=lock["tau"], cases=selected)
    path=Path("../kv-sparse-timing-work/cases.json.gz")
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        f.write(json.dumps(payload, separators=(",", ":")).encode())
    manifest = dict(inputs=digest(path), source=digest(files[0]), fits=digest(MARGIN/"N42-lock.json"),
                    roster=[{k:r[k] for k in ("request","family","group","metadata","history")} for r in selected])
    write(OUT/"input-manifest.json",manifest)
    print("Frozen", len(selected), "article-disjoint requests")


if __name__ == "__main__":
    prepare()
