"""Pin the question-owner crossover cohorts and their six prompts per article."""
import json
from pathlib import Path

from analysis.kv_context_overlap import intervene, token_id, write
from analysis.kv_exact_run_inputs import draw
from analysis.kv_history_sweep import digest
from analysis.kv_size_input_settings import CORPUS
from analysis.kv_training_size_inputs import ASSETS, OUT as SIZE

OUT = Path("results/kv/question_owner")
WORK = Path("../kv-question-work")


def prompts(ep):
    for owner in (0, 1):
        new, _, _ = intervene(ep, owner, "near", 20)
        yield owner, "new", new
        before = new["tokens"][:new["question"][0]]
        for relation, worker in (("same",owner),("opposite",1-owner)):
            source = ep["primes"][worker]
            q = [source["tokens"][i] for i in source["question"]]
            yield owner, relation, dict(new,tokens=before+q,question=list(range(len(before),len(before)+len(q))))


def run():
    eps=draw(ASSETS,CORPUS,64)
    old=json.loads((SIZE/"split.json").read_text())
    assert [ep["request"] for ep in eps[:48]]==old["requests"]
    seen_spans, seen_ids=set(),set()
    for ep in eps:
        target=ep["target"]
        spans={tuple(p["tokens"][:40]) for p in [*ep["donors"],*ep["primes"],target]}
        spans.add(tuple(target["tokens"][target["start"]:target["start"]+ep["length"]]))
        assert not seen_spans.intersection(spans) and not seen_ids.intersection(ep["question_ids"])
        seen_spans.update(spans)
        seen_ids.update(ep["question_ids"])
        if ep in eps[32:]:
            keys={token_id(p) for _,_,p in prompts(ep)}
            assert len(keys)==6 and not keys.intersection(map(token_id,ep["primes"]))
    WORK.mkdir(exist_ok=True)
    hashes={}
    for fname, rows in (("train",eps[32:48]),("episodes",eps[48:64])):
        path=WORK/(fname+".jsonl")
        path.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
        hashes[fname]=digest(path)
    assert hashes["train"]==old["hashes"]["episodes"]
    write(OUT/"split.json", dict(hashes=hashes, protocol=digest(OUT/"protocol.md"),
          train=[e["family"] for e in eps[32:48]], holdout=[e["family"] for e in eps[48:64]]))


if __name__=="__main__":
    run()
