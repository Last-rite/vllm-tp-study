"""Generate six controlled target requests in each of the eight unused SQuAD articles."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from analysis.kv_e1_episodes import make_episodes


def variants(ep, owner, extra):
    target = ep["target"]
    other = ep["primes"][1-owner]
    questions = {"new": target, "repeat": other}
    start = target["start"]
    prefix = target["tokens"][:start]
    passage_and_header = target["tokens"][start:target["question"][0]]
    prefixes = {"novel": prefix, "recurrent": ep["primes"][owner]["tokens"][:start],
                "extended": extra + prefix}
    for label, context in prefixes.items():
        for kind, source in questions.items():
            q = [source["tokens"][i] for i in source["question"]]
            before = context + passage_and_header
            prompt = {"tokens": before + q, "start": len(context),
                      "question": list(range(len(before), len(before)+len(q)))}
            if any(prompt["tokens"] == p["tokens"] for p in ep["primes"]):
                raise ValueError("exact replay of a priming request")
            yield f"{label}_{kind}", prompt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    a = p.parse_args()
    path = a.assets/"dev-v1.1.json"
    tok = Tokenizer.from_file(str(a.assets/"tokenizer.json"))
    articles = {item["title"]:item for item in json.loads(path.read_text())["data"]}
    for i,ep in enumerate(make_episodes(path,tok, first=40,stop=48)):
        ep["split"] = "fresh"
        extra = []
        source = ep["target"]
        passage = source["tokens"][source["start"]:source["start"]+ep["length"]]
        for para in articles[ep["family"]]["paragraphs"]:
            tokens = tok.encode(para["context"],add_special_tokens=False).ids
            if tokens != passage:
                extra.extend(tokens)
            if len(extra) >= 128:
                break
        assert len(extra)>=128
        ep["variants"] = dict(variants(ep,i%2,extra[:128]))
        ep["recurrent_prime_worker"] = "AB"[i%2]
        print(json.dumps(ep,sort_keys=True))


if __name__ == "__main__":
    main()
