"""Screen real QASPER questions under controlled layouts, arrivals and cache residency."""

from array import array
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from tokenizers import Tokenizer

from analysis.kv_cache_residency import BLOCK, Event, digest
from analysis.kv_chronological_history import TOKENIZER
from analysis.kv_joint_finish import options
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_overnight_screen import atomic_json, fingerprint
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_recurrence_replay import Cluster, PRIMARY, order_and_clock

WORK = Path("../kv-qasper-work")
OUT = Path("results/kv/shared_papers")
PROTOCOL = OUT / "protocol.md"
DESIGN = OUT / "development-priors.json"
FRAME = OUT / "development-cases.json"
STAGE = "qasper-development-priors"
ARCHIVE = WORK / "train-dev.tgz"
ARCHIVE_SHA = "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"
SEEDS = (10219, 23509, 37991)
PANELS = ("question-first", "stable-note", "switched-note")


def corpus():
    assert digest(ARCHIVE) == ARCHIVE_SHA
    assert (
        digest(TOKENIZER)
        == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    )
    tok = Tokenizer.from_file(str(TOKENIZER))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    sources, seen, inventories = {}, set(), {}
    with tarfile.open(ARCHIVE) as archive:
        for split in ("train", "dev"):
            data = json.load(archive.extractfile(f"qasper-{split}-v0.3.json"))
            papers = []
            counts = Counter(papers=len(data))
            for pid, raw in sorted(data.items()):
                body = "\n\n".join(
                    p for sec in raw["full_text"] for p in sec["paragraphs"] if p
                )
                h = sha256(" ".join(body.split()).encode()).hexdigest()
                counts["source_questions"] += len(raw["qas"])
                if not body or h in seen:
                    counts["empty_or_duplicate_paper"] += 1
                    continue
                seen.add(h)
                qs = []
                used = set()
                for q in raw["qas"]:
                    ids = encode(q["question"].strip())[:112]
                    if ids and tuple(ids) not in used:
                        qs.append((q["question_id"], ids))
                        used.add(tuple(ids))
                ids = encode(body)
                counts["distinct_questions"] += len(qs)
                for N in (4096, 8192):
                    if len(ids) >= N:
                        counts[f"papers_ge_{N}"] += 1
                        counts[f"questions_ge_{N}"] += len(qs)
                        counts[f"papers_ge_{N}_five_questions"] += len(qs) >= 5
                papers.append(
                    dict(
                        paper=pid,
                        body=ids,
                        questions=qs,
                        unit=h,
                        note_a=encode(raw["title"] + "\n" + raw["abstract"])[:96],
                        note_b=ids[-96:],
                    )
                )
            sources[split], inventories[split] = papers, dict(counts)
    return sources, inventories, encode("\n\nPaper:\n"), encode("\n\nAnswer:")


def view(p, index, N, layout, sep, cue, note=None):
    q = p["questions"][index][1]
    front = q + sep
    if note:
        front += p["note_" + note] + sep
    if layout == "document-first":
        tokens = p["body"][: N - len(q) - len(cue)] + q + cue
        start = 0
    else:
        assert layout == "question-first"
        start = len(front)
        tokens = front + p["body"][: N - start - len(cue)] + cue
    n = N - 256
    assert (
        len(tokens) == N
        and start + n <= N - 32
        and tokens[start : start + n] == p["body"][:n]
    )
    return dict(tokens=tokens, start=start, unit=token_hash(p["body"][:n]))


def event(v, p, N, block_ids):
    raw = array("I", v["tokens"]).tobytes()
    blocks = []
    parent = 0
    for pos in range(0, len(raw), BLOCK * 4):
        key = (parent, raw[pos : pos + BLOCK * 4])
        parent = block_ids.setdefault(key, len(block_ids) + 1)
        blocks.append(parent)
    return Event(
        p["paper"],
        "qasper",
        N,
        tuple(blocks),
        token_hash(v["tokens"]),
        v["unit"],
        N - 256 + 32,
        True,
    )


def table(papers, N, layout, sep, cue):
    tracks, block_ids = [], {}
    for p in papers:
        if len(p["body"]) < N or not p["questions"]:
            continue
        events = [
            event(view(p, j, N, layout, sep, cue), p, N, block_ids)
            for j in range(len(p["questions"]))
        ]
        tracks.append(dict(unit=p["unit"], paper=p["paper"], ids=events))
    return tracks


def replay(tracks, width, seed):
    order, ts = order_and_clock(tracks, width, seed)
    c = Cluster(PRIMARY)
    counts = Counter(
        arrivals=len(order), papers=len(tracks), ordinary=0, any_prior=0, dual_prior=0
    )
    papers, any_prior, dual = set(), set(), set()
    for ix, ((i, j), arr) in enumerate(zip(order, ts, strict=True)):
        t = tracks[i]
        e = t["ids"][j]
        ds, _, pre, _ = options(c, e, ix, arr)
        if max(pre):
            counts["ordinary"] += 1
        elif any(ds):
            counts["any_prior"] += 1
            any_prior.add(e.prompt)
            papers.add(t["paper"])
            if all(ds) and ds[0]["origin"] != ds[1]["origin"]:
                counts["dual_prior"] += 1
                dual.add((t["paper"], e.prompt))
        c.dispatch(e, ix, arr)
    return dict(
        width=width,
        seed=seed,
        **counts,
        any_papers=len(papers),
        dual_papers=len({p for p, _ in dual}),
        dual_targets=sorted(dual),
        any_targets=sorted(any_prior),
    )


def prepare(papers, sep, cue):
    pool = [p for p in papers if len(p["questions"]) >= 5 and len(p["body"]) >= 4096]
    pool.sort(key=lambda p: fingerprint("qasper-development-prior-v1", p["paper"]))
    assert len(pool) >= 24
    cases, prior, past_hash, target_hash = [], [], set(), set()
    for i, p in enumerate(pool[:24]):
        panel = PANELS[i % 3]
        notes = (
            [None] * 5
            if panel == PANELS[0]
            else ["a", "b", "a", "a", "a" if panel == "stable-note" else "b"]
        )
        v = [
            view(p, j, 4096, "question-first", sep, cue, note)
            for j, note in enumerate(notes)
        ]
        hashes = [token_hash(x["tokens"]) for x in v]
        assert len(set(hashes)) == 5
        assert len({tuple(x["tokens"][:BLOCK]) for x in v}) == 5
        tag = p["paper"]
        # Publish views only to the local staging store. The prior-only device packet
        # is assembled with origin and previous hashes and never includes the focal view.
        atomic_json(
            WORK / "views" / (tag + ".json.gz"),
            dict(views=dict(zip(hashes, v, strict=True))),
        )
        past_hash.update(hashes[:4])
        target_hash.add(hashes[-1])
        ds = []
        for w in range(2):
            d = dict(
                prior=fingerprint(hashes[w], hashes[w + 2], 3840),
                tag=tag,
                origin=hashes[w],
                last=hashes[w + 2],
                length=3840,
            )
            prior.append(d)
            ds.append(d)
        cases.append(
            dict(
                id=fingerprint(tag, hashes[4]),
                paper=tag,
                tag=tag,
                panel=panel,
                ordinal=i,
                target=hashes[4],
                length=3840,
                ds=ds,
                questions=[q[0] for q in p["questions"][:5]],
            )
        )
    assert past_hash.isdisjoint(target_hash)
    keep(FRAME, dict(protocol=digest(PROTOCOL), archive=ARCHIVE_SHA, rows=cases))
    keep(DESIGN, dict(frame=digest(FRAME), rows=prior))
    save_packet(STAGE, DESIGN, prior, True, stream=WORK / "views", publication=OUT)
    print(
        "Prior-only packet:",
        len(cases),
        "papers,",
        len(prior),
        "earlier verifications",
        flush=True,
    )


def census(sources, inventories, sep, cue):
    results = []
    for split, papers in sources.items():
        for N in (4096, 8192):
            for layout in ("question-first", "document-first"):
                tracks = table(papers, N, layout, sep, cue)
                for w in (1, 4, 16, 64):
                    cells = [replay(tracks, w, s) for s in SEEDS]
                    counts = {
                        k: len(
                            {
                                tuple(v) if isinstance(v, (tuple, list)) else v
                                for cell in cells
                                for v in cell[k]
                            }
                        )
                        for k in ("any_targets", "dual_targets")
                    }
                    dual_papers = {p for cell in cells for p, _ in cell["dual_targets"]}
                    for cell in cells:
                        del cell["any_targets"], cell["dual_targets"]
                    results.append(
                        dict(
                            split=split,
                            N=N,
                            layout=layout,
                            width=w,
                            cells=cells,
                            unique_targets_across_seeds=counts,
                            unique_dual_papers=len(dual_papers),
                        )
                    )
                print(split, N, layout, len(tracks), flush=True)
    atomic_json(
        OUT / "census.json",
        dict(
            protocol=digest(PROTOCOL),
            archive=ARCHIVE_SHA,
            inventory=inventories,
            results=results,
        ),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "census"))
    mode = ap.parse_args().mode
    sources, inventories, sep, cue = corpus()
    if mode == "prepare":
        prepare(sources["train"], sep, cue)
    else:
        census(sources, inventories, sep, cue)
