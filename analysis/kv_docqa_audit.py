"""Cross-check chronology, dataset isolation, real upstream binary and device sample accounting."""

from collections import Counter
import hashlib
from pathlib import Path
import zipfile
import dynamo._core as core
from analysis.kv_four_arm_pilot import WHEEL, WHEEL_SHA
from analysis.kv_docqa_inputs import PUB
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep


def main():
    assert digest(WHEEL) == WHEEL_SHA
    with zipfile.ZipFile(WHEEL) as z:
        actual = hashlib.sha256(z.read("dynamo/_core.abi3.so")).hexdigest()
    assert digest(Path(core.__file__)) == actual
    frame = read(PUB / "frame.json")["rows"]
    up = read(PUB / "upstream.json")["workers"]
    dec = read(PUB / "decisions.json")["rows"]
    panel = read(PUB / "execution.json")
    cost = read(PUB / "results.json")["su"]
    assert len(frame) == 6267 and len(dec) == 2 * len(frame) and cost <= 20
    assert len({(r["source"], r["session"], r["turn"]) for r in frame}) == len(frame)
    assert all(r["pre"][w] == max(r["pre"]) for r, w in zip(frame, up, strict=True))
    measured = {
        (r["i"], r["n"]): r
        for c in read(PUB / "past-raw.json")["cards"]
        for r in c["rows"]
    }
    expected = set()
    referenced = set()
    for r in frame:
        i = r["i"]
        for sn, v in r["sizes"].items():
            n = int(sn)
            for w, (o, p) in enumerate(v["workers"]):
                if o is None:
                    assert p is None
                    continue
                assert (
                    o < i
                    and frame[o]["source"] == r["source"]
                    and frame[o]["placement"] == w
                    and frame[o]["doc"] == r["doc"]
                )
                if w == r["placement"]:
                    expected.add((i, n))
                if p is not None:
                    assert (
                        o < p < i and (p, n) in measured and frame[p]["placement"] == w
                    )
                    assert frame[p]["sizes"][sn]["workers"][w][0] == o
                    referenced.add((p, n))
    assert set(measured) == expected
    assert len({(r["i"], r["n"]) for r in panel["tasks"]}) == len(panel["tasks"])
    paircounts = Counter((r["source"], r["n"]) for r in dec)
    for (src, n), count in paircounts.items():
        strata = [v for k, v in panel["strata"].items() if k.startswith(f"{src}/{n}/")]
        assert sum(a for a, b in strata) == count
    keep(
        PUB / "audit.json",
        dict(
            requests=len(frame),
            decisions=len(dec) * 4,
            verified_neutral_paths=len(expected),
            earlier_readouts_referenced=len(referenced),
            panel_rows=len(panel["tasks"]),
            different_panel_arrivals=len({r["i"] for r in panel["tasks"]}),
            dynamo_binary=actual,
            prior_and_service_su=cost,
        ),
    )


if __name__ == "__main__":
    main()
