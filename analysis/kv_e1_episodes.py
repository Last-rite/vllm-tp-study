"""Build a family-disjoint CPU mechanism pilot. All token indices refer to the rendered prompt."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from tokenizers import Tokenizer

SQUAD_SHA = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
SEED = 20261201


def make_episodes(path, tokenizer, *, first=0, stop=40):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SQUAD_SHA:
        raise ValueError("expected the pinned SQuAD 1.1 development release")
    articles = sorted(json.loads(path.read_text())["data"], key=lambda a: a["title"])
    random.Random(SEED).shuffle(articles)
    # Split family IDs before choosing any passages, contexts or questions.
    for index, article in enumerate(articles[first:stop], start=first):
        split = "train" if index < 24 else "validation" if index < 32 else "test"
        rng = random.Random(f'{SEED}-{article["title"]}')
        paras = list(article["paragraphs"])
        rng.shuffle(paras)
        for para in paras:
            qas = list({q["question"]: q for q in para["qas"]}.values())
            passage = tokenizer.encode(para["context"], add_special_tokens=False).ids
            if 48 <= len(passage) <= 224 and len(qas) >= 3:
                break
        else:
            raise ValueError(f'no eligible passage in {article["title"]}')
        contexts = []
        for item in paras:
            if item["context"] == para["context"]:
                continue
            ids = tokenizer.encode(item["context"], add_special_tokens=False).ids
            if len(ids) >= 40 and ids[:40] not in contexts:
                contexts.append(ids[:40])
        if len(contexts) < 5:
            raise ValueError(f'five distinct contexts required in {article["title"]}')
        rng.shuffle(contexts)
        rng.shuffle(qas)
        sep = tokenizer.encode("\n\n", add_special_tokens=False).ids
        header = tokenizer.encode("\n\nQuestion:", add_special_tokens=False).ids
        def prompt(context, qa=None):
            tokens = context + sep + passage
            positions = []
            if qa:
                question = tokenizer.encode(" " + qa["question"], add_special_tokens=False).ids
                tokens += header + question
                positions = list(range(len(tokens)-len(question), len(tokens)))
            return {"tokens": tokens, "start": len(context)+len(sep), "question": positions}
        yield {"family": article["title"], "split": split, "request": qas[2]["id"],
               "length": len(passage), "question_ids": [q["id"] for q in qas[:3]],
               "answers": [a["text"] for a in qas[2]["answers"]],
               "donors": [prompt(c) for c in contexts[:2]],
               "primes": [prompt(c, q) for c, q in zip(contexts[2:4], qas[:2])],
               "target": prompt(contexts[4], qas[2])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(a.assets / "tokenizer.json"))
    for episode in make_episodes(a.assets / "dev-v1.1.json", tok):
        print(json.dumps(episode, sort_keys=True))


if __name__ == "__main__":
    main()
