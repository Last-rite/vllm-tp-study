"""Pin the independent new-question replication and its five prompts per article."""
import hashlib
import json
from pathlib import Path

from analysis.kv_context_overlap import token_id, write
from analysis.kv_exact_run_inputs import draw
from analysis.kv_frozen_overlap_inputs import ASSETS, CORPUS, OUT as DISCOVERY, targets
from analysis.kv_history_sweep import digest

OUT = Path("results/kv/overlap_replication")
WORK = Path("../kv-overlap-replication-work")


def new_targets(ep):
    return [(condition, prompt) for condition, prompt in targets(ep) if condition["relation"] == "new"]


def pin():
    original = json.loads((DISCOVERY/"split.json").read_text())
    count = 112
    while True:
        eps = draw(ASSETS, CORPUS, count)
        previous = "".join(json.dumps(ep, sort_keys=True) + "\n" for ep in eps[64:80])
        assert hashlib.sha256(previous.encode()).hexdigest() == original["episodes"]
        seen, ids, selected, skipped = set(), set(), [], []
        for i, ep in enumerate(eps):
            t = ep["target"]
            spans = {tuple(p["tokens"][:40]) for p in [*ep["primes"], *ep["donors"], t]}
            spans.add(tuple(t["tokens"][t["start"]:t["start"] + ep["length"]]))
            if seen & spans or ids.intersection(ep["question_ids"]):
                assert i >= 80
                skipped.append(ep["family"])
                continue
            seen.update(spans)
            ids.update(ep["question_ids"])
            if i >= 80:
                prompts = new_targets(ep)
                assert len({token_id(p) for _, p in prompts}) == len(prompts) == 5
                assert not {token_id(p) for _, p in prompts}.intersection(token_id(p) for p in ep["primes"])
                selected.append(ep)
            if len(selected) == 32:
                break
        if len(selected) == 32:
            break
        count += 32 - len(selected)
    WORK.mkdir(exist_ok=True)
    path = WORK/"episodes.jsonl"
    content = "".join(json.dumps(ep, sort_keys=True) + "\n" for ep in selected)
    if path.exists():
        assert path.read_text() == content
    else:
        path.write_text(content)
    split = dict(holdout=[ep["family"] for ep in selected], skipped=skipped, episodes=digest(path),
                 protocol=digest(OUT/"protocol.md"), fits=original["fits"],
                 discovery_report=digest(DISCOVERY/"report.json"))
    if (OUT/"split.json").exists():
        assert json.loads((OUT/"split.json").read_text()) == split
    else:
        write(OUT/"split.json", split)


if __name__ == "__main__":
    pin()
