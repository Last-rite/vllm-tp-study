"""Generate held-out article prompts from the pinned SQuAD 1.1 training release."""
import argparse
import json
import random
from pathlib import Path

from tokenizers import Tokenizer

from analysis.kv_e1_episodes import SQUAD_SHA, article_episode
from analysis.kv_e1_oracle import digest

TRAIN_SHA = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
SEED = 20261203


def draw(assets, corpus, count=16):
    dev = assets/"dev-v1.1.json"
    if digest(corpus) != TRAIN_SHA or digest(dev) != SQUAD_SHA:
        raise ValueError("unexpected SQuAD release")
    development = json.loads(dev.read_text())["data"]
    old_titles = {a["title"].casefold() for a in development}
    old_text = {p["context"] for a in development for p in a["paragraphs"]}
    old_ids = {q["id"] for a in development for p in a["paragraphs"] for q in p["qas"]}
    unseen = sorted((a for a in json.loads(corpus.read_text())["data"] if a["title"].casefold() not in old_titles),
                    key=lambda a: a["title"])
    random.Random(SEED).shuffle(unseen)
    tokenizer = Tokenizer.from_file(str(assets/"tokenizer.json"))
    episodes = []
    for article in unseen:
        if any(p["context"] in old_text for p in article["paragraphs"]):
            continue
        try:
            ep = article_episode(article, tokenizer, "test")
        except ValueError as error:
            if str(error).startswith(("five distinct contexts required", "no eligible passage")):
                continue
            raise
        if set(ep["question_ids"]) & old_ids:
            raise ValueError("reused question")
        ep["owner"] = len(episodes) % 2
        episodes.append(ep)
        if len(episodes) == count:
            break
    if len({ep["family"] for ep in episodes}) != count:
        raise ValueError(f"expected {count} independent families")
    return episodes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    for row in draw(args.assets, args.corpus):
        print(json.dumps(row, sort_keys=True))
