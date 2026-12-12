"""Render sealed, complete four-issue groups for the new live OpenHands pilot."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq
from analysis.kv_cache_residency import read
from analysis.kv_local_mode_transfer import LOCK, predict
from analysis.kv_openhands_history_ablation import inputs
from analysis.kv_openhands_replay import blocks, key
from analysis.kv_scale_render import one_file
from analysis.kv_selective_work import TAU
from analysis.kv_trust_inputs import similarity
from prepare_e1 import assets, stage_receiver
from trace_input import groups, requests

HERE = Path(__file__).resolve().parent


def roster():
    excluded = set(
        read(Path("results/kv/openhands_fresh_cpu/coverage.json"))["excluded_issues"]
    )
    eligible = []
    for group_id, group in enumerate(groups()):
        issues = sorted(issue for issue, _ in group["runs"])
        if (
            len(issues) == 4
            and not excluded.intersection(issues)
            and any(group["events"])
        ):
            h = hashlib.sha256(
                ("/".join(["dec12-openhands-load-v1", *issues])).encode()
            ).digest()
            eligible.append((h, group_id, group))
    return [(i, g) for _, i, g in sorted(eligible)]


def recurring_targets(group):
    # Select on source geometry alone, prior to any routing or device results.
    seen = defaultdict(set)
    count = 0
    for row, event in zip(group["clock"], group["events"], strict=True):
        if event is not None and event[2] is not None:
            span, context, _ = event[2]
            prior = seen[row["issue"], span]
            count += any(r != row["record"] and ctx != context for r, ctx in prior)
            prior.add((row["record"], context))
    return count


def build_group(group, group_id, shards, tokenizer, views, model):
    states = requests(group)
    want = defaultdict(set)
    for r, t in states:
        want[r].add(t)
    base = 0
    for path in shards:
        end = base + pq.ParquetFile(path).metadata.num_rows
        one_file(
            (path, base, {r: ts for r, ts in want.items() if base <= r < end}, set()),
            views,
            tokenizer_dir=tokenizer,
        )
        base = end
    stored = {}
    for rec, turns in want.items():
        with np.load(views / f"{rec}.npz", allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            for t in turns:
                stored[rec, t] = z[str(t)], meta[str(t)]
    slot = {
        r: (issue, j % 2)
        for issue, runs in group["runs"]
        for j, (r, _) in enumerate(runs)
    }
    prev, block_ids, members = {}, {}, defaultdict(list)
    rows = []
    for row in group["clock"]:
        rid = row["record"], row["turn"]
        if rid not in states:
            continue
        ev, span = states[rid]
        ids, meta = stored[rid]
        blob = ids.astype("<u4", copy=False).tobytes()
        # Replay IDs depend on insertion order. This is the original arrival order.
        chain = blocks(blob, block_ids)
        assert (
            len(ids) == ev.length
            and tuple(chain) == ev.blocks
            and meta["issue"] == ev.task
        )
        start = meta["start"]
        donor_key = ctx = None
        if start is not None:
            donor_key = key(blob[4 * start : 4 * (start + 2048)]).hex()
            ctx = key(blob[: 4 * start]).hex()
            assert span == ((ev.task, donor_key), ctx, start)
            donor_key = ev.task + "/" + donor_key
        else:
            assert span is None
        idx = len(rows)
        stream = slot[rid[0]]
        rows.append(
            dict(
                id="%s/%s" % rid,
                issue=ev.task,
                tick=row["t"],
                predecessor=prev.get(stream),
                tokens=ids.tolist(),
                blocks=list(chain),
                start=start,
                key=donor_key,
                context=ctx,
            )
        )
        prev[stream] = idx
        if donor_key is not None:
            members[donor_key].append(idx)
    # Prepare token-only features on the workstation. At dispatch only tuples identified by
    # completed same-worker entries are addressable. No verifier, timing or placement labels.
    gains = {}
    for siblings in members.values():
        for o in siblings:
            ori = rows[o]
            origin = dict(
                tokens=ori["tokens"][: ori["start"] + 2048], start=ori["start"]
            )
            for t in siblings:
                target = rows[t]
                if target["context"] == ori["context"]:
                    continue
                for prior in [-1] + [
                    p
                    for p in siblings
                    if p not in (o, t) and rows[p]["context"] != ori["context"]
                ]:
                    last = origin if prior == -1 else rows[prior]
                    vec = inputs(2048, origin, last, target, 0.0)["previous"]
                    x = np.r_[vec, 0, len(target["tokens"]), 0, len(last["tokens"])]
                    gains[f"{o},{prior},{t}"] = [
                        predict(model, x),
                        similarity(origin, target),
                    ]
    return dict(group=group_id, rows=rows, gains=gains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--enriched",
        type=int,
        default=4,
        help="extra hash-ordered groups with at least four recurrent targets",
    )
    parser.add_argument(
        "--groups",
        type=int,
        default=4,
        help="evaluation groups following the two calibration groups",
    )
    args = parser.parse_args()
    if args.out.exists() or args.groups < 1 or args.enriched < 0:
        parser.error("choose a new --out and at least one evaluation group")
    plan = roster()
    if args.groups + 2 > len(plan):
        parser.error("requested more than the available groups")
    natural = plan[2 : 2 + args.groups]
    extra = [
        pair for pair in plan[2 + args.groups :] if recurring_targets(pair[1]) >= 4
    ][: args.enriched]
    if len(extra) != args.enriched:
        parser.error("fewer eligible mechanism groups than requested")
    selected = (
        [("cal", i, g) for i, g in plan[:2]]
        + [("natural", i, g) for i, g in natural]
        + [("mechanism", i, g) for i, g in extra]
    )
    ds, tok = assets(args.assets, args.fetch)
    model = read(LOCK)["models"]["text"]
    slopes = np.array(model["beta"]) / model["scale"]
    stage = args.out
    stage.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage.parent) as scratch:
        scratch = Path(scratch)
        views = scratch / "views"
        views.mkdir()
        dest = scratch / "stage"
        dest.mkdir()
        stage_receiver(dest)
        for name in ("openhands_live.py", "openhands_worker.py"):
            shutil.copyfile(HERE / name, dest / name)
        manifest = []
        for part, i, g in selected:
            packet = build_group(g, i, ds, tok, views, model)
            packet.update(
                tau=TAU,
                split=part,
                ordinary_beta=read(Path("results/kv/four_arm/decisions.json"))[
                    "ordinary_beta"
                ],
                slopes=[slopes[-4] - slopes[-3], slopes[-2] - slopes[-1]],
            )
            name = f"{part}-{i}.json.gz"
            payload = json.dumps(
                packet, separators=(",", ":"), allow_nan=False
            ).encode()
            (dest / name).write_bytes(gzip.compress(payload, mtime=0))
            manifest.append(
                dict(
                    file=name,
                    group=i,
                    split=part,
                    turns=len(packet["rows"]),
                    recurrent_targets=recurring_targets(g),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    issues=[x[0] for x in g["runs"]],
                )
            )
        issue_list = [i for item in manifest for i in item["issues"]]
        assert len(set(issue_list)) == len(issue_list)
        (dest / "groups.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dest.rename(stage)
    print([(r["file"], r["turns"]) for r in manifest])


if __name__ == "__main__":
    main()
