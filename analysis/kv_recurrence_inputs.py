"""Prepare controlled equal-length targets using released software prompts, before any target pricing."""

from array import array
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from analysis.kv_cache_residency import BLOCK, digest, read
from analysis.kv_long_agent_external import matching
from analysis.kv_natural_tool_stream_inputs import ROOT as STREAM
from analysis.kv_overnight_screen import (
    OUT as OLD,
    PRIVATE,
    atomic_json,
    fingerprint,
    private_rows,
)

OUT = Path("results/kv/recurrence_sweep")
WORK = PRIVATE / "recurrence-sweep"
PROTOCOL = OUT / "protocol.md"
DESIGN = OUT / "inputs.json"
PACKET = WORK / "controlled.json.gz"
N = 4096


def tags():
    a = read(OLD / "natural-tool-path-design.json")["segments"]
    b = read(OLD / "natural-persistence-design.json")["segments"]
    return a + b


def exclusions():
    c = read(OLD / "long-agent-cohort.json")
    training = {r["repo"] for r in c["rows"] if r["id"] in set(c["development"])}
    reserve = {r["repo"] for r in matching()[0][352:]}
    target = set()
    for name in (
        "natural-high-reuse-population",
        "natural-executor-calibration-design",
        "natural-high-reuse-design",
        "natural-anchor-service-design",
        "natural-recurring-mode-target-design",
        "natural-calibrated-mode-design",
        "natural-output-quality-design",
    ):
        for r in read(OLD / (name + ".json"))["rows"]:
            target.update(r[k] for k in ("origin", "target") if k in r)
    c = read(OLD / "natural-high-reuse-forecast-predictions.json")
    target.update(r["prior"] for r in c["rows"])
    # Quality/decision-loss cases identify repositories and full prompt hashes separately.
    from analysis.kv_natural_decision_loss import data

    quality_ids = {
        r["id"] for r in read(OLD / "natural-output-quality-design.json")["rows"]
    }
    for r in data():
        if r["id"] in quality_ids:
            target.update(token_hash(r["views"][w]["tokens"]) for w in "ABZ")
    return training | reserve, target


def token_hash(tokens):
    return sha256(array("I", tokens).tobytes()).hexdigest()


def prepare():
    excluded, old_prompts = exclusions()
    candidates = defaultdict(list)
    sources = {}
    original_units = set()
    for tag in tags():
        f = STREAM / (tag + ".json.gz")
        summary = read(OLD / ("natural-tool-segment-" + tag + ".json"))
        assert digest(f) == summary["private"]
        sources[tag] = digest(f)
        d = private_rows(f)
        original_units.update(d["units"])
        by = defaultdict(dict)
        for i in d["orders"]["8"]:
            name, n, blocks, prompt, unit, size = d["records"][i]
            repo = name.rsplit("-", 1)[0]
            if (
                n != N
                or repo in excluded
                or prompt in old_prompts
                or unit not in d["units"]
            ):
                continue
            by[repo, unit].setdefault(blocks[0], prompt)
        for (repo, unit), views in by.items():
            if len(views) >= 4:
                candidates[repo].append(
                    (
                        fingerprint("recurrence-unit-v1", repo, unit, tag),
                        tag,
                        unit,
                        list(views.values())[:8],
                    )
                )
    tracks = []
    assigned = set()
    used_prompts = set()
    for repo in sorted(
        candidates, key=lambda r: fingerprint("recurrence-repository-v1", r)
    ):
        used = 0
        for _, tag, unit, ids in sorted(candidates[repo]):
            if unit in assigned or used_prompts.intersection(ids):
                continue
            assigned.add(unit)
            used_prompts.update(ids)
            used += 1
            tracks.append(dict(repo=repo, tag=tag, unit=unit, ids=ids))
            if used == 3:
                break
    assert len(tracks) >= 2
    views = {}
    for t in sorted({r["tag"] for r in tracks}):
        d = private_rows(STREAM / (t + ".json.gz"))
        for r in tracks:
            if r["tag"] == t:
                for h in r["ids"]:
                    views[h] = d["views"][h]
    # Global radix block IDs include the entire prefix, including across source segments.
    blocks = {}
    events = {}
    fresh_units = set()

    def add(h, tokens, kind, span, size):
        assert token_hash(tokens) == h and len(tokens) == N and h not in events
        par = 0
        prefix = []
        for j in range(0, N, BLOCK):
            par = blocks.setdefault(
                (par, tuple(tokens[j : j + BLOCK])), len(blocks) + 1
            )
            prefix.append(par)
        events[h] = dict(blocks=prefix, kind=kind, unit=span, size=size)

    for idx, tr in enumerate(tracks):
        ids = tr["ids"]
        origin = views[ids[0]]["tokens"]
        sz = N - views[ids[0]]["start"]
        tr["targets"] = []
        tr["size"] = sz
        other = [
            h for j, x in enumerate(tracks) if x["repo"] != tr["repo"] for h in x["ids"]
        ]
        assert other
        for j, h in enumerate(ids):
            tok = views[h]["tokens"]
            assert token_hash(tok[-sz:]) == tr["unit"] and views[h]["start"] == N - sz
            add(h, tok, "setup" if j < 2 else "changed", tr["unit"], sz)
            if j < 2:
                continue
            for attempt in range(100):
                salt = int(fingerprint("unrelated-excerpt-v1", h, attempt), 16)
                source = views[other[salt % len(other)]]["tokens"]
                pos = (salt // len(other)) % (N - sz + 1)
                replacement = source[pos : pos + sz]
                fresh = tok[:-sz] + replacement
                exact = origin[:-32] + replacement[-32:]
                u = token_hash(replacement)
                ff = token_hash(fresh)
                ee = token_hash(exact)
                if (
                    u not in original_units | fresh_units
                    and replacement[-32:-16] != origin[-32:-16]
                    and ff != ee
                    and all(
                        key not in events and key not in used_prompts
                        for key in [ff, ee]
                    )
                ):
                    break
            else:
                raise ValueError("could not construct distinct equal-length controls")
            assert (
                fresh[:-sz] == tok[:-sz]
                and exact[:-32] == origin[:-32]
                and exact[-32:] == fresh[-32:]
            )
            fresh_units.add(u)
            # Edited exact/fresh tool rows cannot match this or any other focal unit.
            add(ff, fresh, "fresh", None, 0)
            add(ee, exact, "exact", None, 0)
            tr["targets"].append(dict(changed=h, fresh=ff, exact=ee))
        assert len({events[h]["blocks"][0] for h in ids}) == len(ids)
        for target in tr["targets"]:
            assert (
                events[target["exact"]]["blocks"][:254]
                == events[ids[0]]["blocks"][:254]
            )
            assert (
                events[target["exact"]]["blocks"][254] != events[ids[0]]["blocks"][254]
            )
    packet = dict(tracks=tracks, events=events, views=views)
    atomic_json(PACKET, packet)
    design = dict(
        protocol=digest(PROTOCOL),
        packet=digest(PACKET),
        sources=sources,
        tracks=tracks,
        repositories=len({r["repo"] for r in tracks}),
        num_tracks=len(tracks),
        setup=2 * len(tracks),
        focal=sum(len(r["targets"]) for r in tracks),
        excluded_repositories=len(excluded),
        excluded_measured_prompts=len(old_prompts),
    )
    atomic_json(DESIGN, design)
    print(
        {k: design[k] for k in ("repositories", "num_tracks", "setup", "focal")},
        flush=True,
    )


if __name__ == "__main__":
    prepare()
