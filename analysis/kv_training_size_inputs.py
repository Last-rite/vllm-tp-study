"""Pin a nested 8/16/32 training draw and disjoint evaluation articles before scoring."""
import json
from pathlib import Path

from analysis.kv_context_overlap import write
from analysis.kv_exact_run_inputs import draw
from analysis.kv_history_sweep import digest

ASSETS = Path("../kv-e1-inputs")
PREVIOUS = Path("results/kv/exact_runs")
OUT = Path("results/kv/training_size")
WORK = Path("../kv-size-work")
SIZES = (8, 16, 32)


def run():
    eps = draw(ASSETS, Path("../kv-shape-work/train-v1.1.json"), 48)
    WORK.mkdir(exist_ok=True)
    def save(name, rows):
        path = WORK/(name+".jsonl")
        path.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
        return digest(path)

    hashes = {k:save(k,r) for k,r in (("previous",eps[:16]),("additional",eps[16:32]),
                                        ("train",eps[:32]),("episodes",eps[32:]),("prepare",eps[16:]))}
    old = json.loads((PREVIOUS/"seal.json").read_text())
    if hashes["previous"] != old["episodes"]:
        raise ValueError("first 16 must reproduce the archived episodes byte-for-byte")
    seen_questions, seen_spans = set(), set()
    for ep in eps:
        spans = {tuple(p["tokens"][:40]) for p in [*ep["donors"], *ep["primes"], ep["target"]]}
        t = ep["target"]
        spans.add(tuple(t["tokens"][t["start"]:t["start"]+ep["length"]]))
        if seen_questions.intersection(ep["question_ids"]) or seen_spans.intersection(spans):
            raise ValueError("identical passage, context or question ID in multiple families")
        seen_questions.update(ep["question_ids"])
        seen_spans.update(spans)
    write(OUT/"split.json", dict(hashes=hashes, train=[e["family"] for e in eps[:32]],
                                  holdout=[e["family"] for e in eps[32:]], sizes=SIZES,
                                  requests=[e["request"] for e in eps],
                                  protocol=digest(OUT/"protocol.md")))


if __name__ == "__main__":
    run()
