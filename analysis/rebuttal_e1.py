"""Rebuttal E1 on nano5: split the frozen 192-request packet into 6-minute jobs, then merge.

The handoff stages one two-H100 run of `kv_scale_receiver.py service` over all 192 requests. Each
card times every request (warmup + 4 repetitions). That does not fit the course rule of at most
6 minutes per job, so the packet is split into contiguous parts. The packet order is already the
handoff's fixed hash interleaving of strata. Nothing else changes:
- every case keeps its single sampled action, so the receiver's order alternation is moot;
- `design` and `tau` are copied unchanged;
- the receiver and its modules are byte-identical to the stage.

Deviation, disclosed in results: the two cards of one part come from one allocation, but
different parts come from different allocations. `merge` checks within each part that the two
cards are distinct H100s with the frozen design. It then concatenates rows per card index, so
dad-rebuttal/summarize_e1.py runs unchanged. Its single-allocation check sees the joined job and
UUID strings.

  python3 -m analysis.rebuttal_e1 split 3          # writes ../dad-e1/part-<k>/packet.json.gz
  python3 -m analysis.rebuttal_e1 merge part-0 part-1 part-2   # out dirs under ../kv-exec-work
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys

STAGE = Path("../dad-e1")
JOBS = Path("../kv-exec-work")
PACKET_SHA = "c16d90d28b6ce4eff7948f1ef752e666dc59561eaeb924986dc90ebb7f0c7e61"
MODULES = ("kv_anchor_attention.py", "kv_cumulative_prefix.py", "kv_executor.py", "kv_four_arm_quality.py",
           "kv_full_prefix_precision.py", "kv_matched_prefix_service.py", "kv_packed_prefill.py",
           "kv_scale_receiver.py", "kv_stock_decode_repeat.py")


def split(parts):
    raw = gzip.decompress((STAGE / "packet.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == PACKET_SHA
    packet = json.loads(raw)
    cases = packet["cases"]
    assert len(cases) == 192 and all(len(set(c["actions"].values())) == 1 for c in cases)
    size = -(-len(cases) // parts)
    for k in range(parts):
        d = JOBS / f"rebuttal-e1-part{k}"
        d.mkdir(parents=True, exist_ok=True)
        sub = dict(packet, cases=cases[k * size:(k + 1) * size])
        with gzip.open(d / "packet.json.gz", "wt") as f:
            json.dump(sub, f)
        spec = dict(name=f"rebuttal-e1-part{k}", gpus=2, minutes=6, timeout_s=340,
                    files={**{m: str((STAGE / m).resolve()) for m in MODULES},
                           "packet.json.gz": str((d / "packet.json.gz").resolve())},
                    entry="kv_scale_receiver.py service", outputs=["card-0.json", "card-1.json"], max_su=10.0)
        (d / "spec.json").write_text(json.dumps(spec, indent=1))
        print(d, len(sub["cases"]), "cases")


def merge(names):
    merged = [None, None]
    for name in names:
        out = JOBS / name / "out"
        cards = [json.loads((out / f"card-{c}.json").read_text()) for c in (0, 1)]
        assert cards[0]["uuid"] != cards[1]["uuid"] and cards[0]["job"] == cards[1]["job"]
        assert cards[0]["design"] == cards[1]["design"] and all("H100" in c["device"] for c in cards)
        for c in (0, 1):
            if merged[c] is None:
                merged[c] = dict(cards[c], rows=[], uuid=[], job=[])
            assert merged[c]["design"] == cards[c]["design"]
            merged[c]["rows"] += cards[c]["rows"]
            merged[c]["uuid"].append(cards[c]["uuid"])
            merged[c]["job"].append(cards[c]["job"])
    for c in (0, 1):
        merged[c]["parts"] = dict(uuid=merged[c]["uuid"], job=merged[c]["job"])
        merged[c]["uuid"] = "+".join(merged[c]["uuid"])
        merged[c]["job"] = "+".join(merged[c]["job"])
        (STAGE / f"card-{c}.json").write_text(json.dumps(merged[c]))
    print("merged", [len(m["rows"]) for m in merged], "rows into", STAGE)


if __name__ == "__main__":
    {"split": lambda: split(int(sys.argv[2])), "merge": lambda: merge(sys.argv[2:])}[sys.argv[1]]()
