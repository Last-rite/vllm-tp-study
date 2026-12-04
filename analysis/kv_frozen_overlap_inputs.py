"""Pin articles 65–80 and generate unique targets for the overlap crossover."""
import json
from pathlib import Path

from analysis.kv_context_overlap import intervene, token_id, write
from analysis.kv_exact_run_inputs import draw
from analysis.kv_history_sweep import digest
from analysis.kv_question_owner_inputs import ASSETS, CORPUS, OUT as PREVIOUS

OUT = Path("results/kv/frozen_overlap")
WORK = Path("../kv-frozen-overlap-work")


def targets(ep):
    for k in (0, 20, 40):
        for owner in ((0,) if k == 0 else (0, 1)):
            base, head, tail = intervene(ep, owner, "near", k)
            for worker in (None, 0, 1):
                prompt = base
                if worker is not None:
                    old = ep["primes"][worker]
                    q = [old["tokens"][i] for i in old["question"]]
                    start = base["question"][0]
                    prompt = dict(base, tokens=base["tokens"][:start] + q,
                                  question=list(range(start, start + len(q))))
                if worker is None:
                    relation = "new"
                elif k == 0:
                    relation = "repeat"
                else:
                    relation = "same" if owner == worker else "opposite"
                yield dict(overlap=k, owner=owner if k else None, question_worker=worker,
                           relation=relation, head=head if k else None, tail=tail if k else None,
                           replay=k == 40 and relation == "same"), prompt


def pin():
    eps = draw(ASSETS, CORPUS, 80)
    previous = json.loads((PREVIOUS/"split.json").read_text())
    assert [ep["family"] for ep in eps[32:64]] == previous["train"] + previous["holdout"]
    spans, ids = set(), set()
    for ep in eps:
        t = ep["target"]
        pieces = {tuple(p["tokens"][:40]) for p in [*ep["primes"], *ep["donors"], t]}
        pieces.add(tuple(t["tokens"][t["start"]:t["start"] + ep["length"]]))
        assert not spans.intersection(pieces) and not ids.intersection(ep["question_ids"])
        spans.update(pieces)
        ids.update(ep["question_ids"])
    for ep in eps[64:]:
        variants = list(targets(ep))
        assert len({token_id(p) for _, p in variants}) == len(variants) == 15
        primes = {token_id(p) for p in ep["primes"]}
        assert all((token_id(p) in primes) == condition["replay"] for condition, p in variants)
    path = WORK/"episodes.jsonl"
    content = "".join(json.dumps(ep, sort_keys=True) + "\n" for ep in eps[64:])
    if path.exists():
        assert path.read_text() == content
    else:
        WORK.mkdir(exist_ok=True)
        path.write_text(content)
    seal = json.loads((PREVIOUS/"seal.json").read_text())
    assert seal["fits"] == digest(PREVIOUS/"fits.json")
    split = dict(holdout=[ep["family"] for ep in eps[64:]], episodes=digest(path),
                 protocol=digest(OUT/"protocol.md"), fits=seal["fits"])
    if (OUT/"split.json").exists():
        assert json.loads((OUT/"split.json").read_text()) == split
    else:
        write(OUT/"split.json", split)


if __name__ == "__main__":
    pin()
