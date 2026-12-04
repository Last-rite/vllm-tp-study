"""Article-level split audit and local-only four-choice answer join for SCROLLS."""

from hashlib import sha256
import json
import re
import unicodedata
from zipfile import ZipFile

from analysis.kv_cache_residency import digest
from analysis.kv_scrolls_input_screen import HASHES, WORK, split_source


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def records(split):
    assert split in ("train", "validation")
    path = WORK / "quality.zip"
    assert digest(path) == HASHES["quality"]
    with ZipFile(path) as z, z.open(f"quality/{split}.jsonl") as fh:
        yield from map(json.loads, fh)


def articles(split):
    bodies, requests = {}, {}
    for row in records(split):
        doc, start = split_source("quality", row)
        text = row["input"][start:]
        assert row["id"] not in requests
        requests[row["id"]] = doc
        if doc not in bodies or len(text) < len(bodies[doc]):
            bodies[doc] = text
    for row in records(split):
        assert row["input"].endswith(bodies[requests[row["id"]]])
    return bodies, requests


def audit_split():
    train, trids = articles("train")
    valid, vids = articles("validation")

    def body_hash(body):
        return sha256(normalized(body).encode()).hexdigest()

    hashes = {body_hash(s) for s in train.values()}
    shared_id = set(train) & set(valid)
    shared_text = {doc for doc, body in valid.items() if body_hash(body) in hashes}
    shared_req = set(trids) & set(vids)
    excluded = shared_id | shared_text | {vids[r] for r in shared_req}
    return excluded, dict(
        archive=HASHES["quality"],
        train_articles=len(train),
        validation_articles=len(valid),
        train_requests=len(trids),
        validation_requests=len(vids),
        shared_article_ids=sorted(shared_id),
        shared_article_bodies=sorted(shared_text),
        shared_requests=sorted(shared_req),
        excluded_articles=sorted(excluded),
        validation_requests_in_excluded_articles=sum(
            d in excluded for d in vids.values()
        ),
    )


def answers(split, ids):
    bodies, request_map = articles(split)
    labels = {}
    for row in records(split):
        rid = row["id"]
        if rid not in ids:
            continue
        header = row["input"][: -len(bodies[request_map[rid]])]
        parts = re.split(r"\n[ \t]+\(([ABCD])\)[ \t]+", header)
        assert parts[1::2] == list("ABCD"), rid
        options = [normalized(s) for s in parts[2::2]]
        target = normalized(row["output"])
        assert options.count(target) == 1, (rid, "ambiguous or unmatched gold")
        labels[rid] = options.index(target)
    assert set(labels) == ids
    return labels
