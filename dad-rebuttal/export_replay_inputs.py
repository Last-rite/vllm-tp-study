"""Export token-free evidence from the original study workspace. Run from the repo root."""

from hashlib import sha256
from pathlib import Path
import gzip
import json
import heapq

import numpy as np
from analysis.kv_cache_residency import Event, PrefixCache
from analysis.kv_openhands_replay import Sidecar, blocks, key

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
WORK = Path("../kv-four-arm-work")
FRESH = WORK / "openhands-fresh-cpu"


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def line(data):
    return (json.dumps(data, separators=(",", ":")) + "\n").encode()


def extract(group, source, selected, dispatch, refs):
    views = {}
    for rec in {e["record"] for e in group}:
        with np.load(FRESH / "views" / f"{rec}.npz", allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            views[rec] = {
                int(t): (m["start"], z[t]) for t, m in meta.items() if not m["oversize"]
            }
    parents, events, index = [], [], {}
    bank = Sidecar(2048)
    caches = [PrefixCache(32768) for _ in range(2)]
    pending = []
    for i, e in enumerate(group):
        r, t, issue, w = (e[k] for k in ("record", "turn", "issue", "w"))
        while pending and pending[0][0] <= e["t"]:
            _, _, worker, prior, ob = heapq.heappop(pending)
            caches[worker].dense_completion(prior)
            bank.finish(ob, worker)
        if t not in views[r]:
            events.append(None)
            continue
        start, ids = views[r][t]
        blob = ids.tobytes()
        chain = blocks(blob, index)
        event = Event(issue, "native", len(ids), chain, (r, t), None, 0, True)
        span = (
            None
            if start is None
            else (
                (issue, key(blob[4 * start : 4 * (start + 2048)])),
                key(blob[: 4 * start]),
                start,
            )
        )
        events.append(
            [
                len(ids),
                chain[-1] if chain else 0,
                None if span is None else [span[0][1].hex(), span[1].hex(), start],
            ]
        )
        pre = [16 * c.match(event) for c in caches]
        rid = f"{r}/{t}"
        if rid in selected:
            mode, row = selected[rid]
            ref = dispatch.get(rid)
            native = ref["native"] if ref else pre.index(max(pre))
            assert row["prompt"] == len(ids) and row["prefix"] == pre[native] == max(
                pre
            )
            if ref:
                assert (
                    pre == [v["prefix"] for v in ref["workers"]]
                    and ref["tokens"] == ids.tolist()
                )
            donor = None
            if mode == "verify":
                stored = ref["workers"][native]["origin"]
                src = group[bank.workers[native][span[0]][2]]
                sr, st = src["record"], src["turn"]
                pos, original = views[sr][st]
                cut = original[: pos + 2048]
                assert (
                    src["done"] <= e["t"]
                    and src["w"] == native
                    and src["issue"] == issue
                )
                assert pos == stored["start"] and stored["tokens"] == cut.tolist()
                assert np.array_equal(ids[start : start + 2048], cut[pos:])
                donor = dict(
                    id=f"{sr}/{st}", start=pos, sha256=sha256(cut.tobytes()).hexdigest()
                )
            refs[rid] = dict(
                native=native,
                unlogged_tie=ref is None and pre[0] == pre[1],
                prefixes=pre,
                start=start,
                sha256=sha256(blob).hexdigest(),
                donor=donor,
            )
        ob = bank.inspect(span, pre, w, i, r)
        heapq.heappush(pending, (e["done"], i, w, event, ob))
    for (parent, _), node in index.items():
        if parent != node - 1:
            parents.append([node, parent])
    return dict(clock=group, runs=source, parents=parents, events=events)


def main():
    groups = read(FRESH / "clock.json.gz")
    issues = read(Path("results/kv/openhands_loops/full-source.json"))["issues"]
    dispatch = {r["id"]: r for r in read(WORK / "openhands-final/dispatch.json.gz")}
    panel = read(HERE / "baseline_timing_panel.json")
    selected = {r["id"]: (s["mode"], r) for s in panel for r in s["sample"]}
    refs = {}
    with (
        (INPUT / "trace.jsonl.gz").open("wb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as out,
    ):
        for i, group in enumerate(groups):
            runs = []
            for issue in issues[4 * i : 4 * i + 4]:
                with np.load(
                    Path("../kv-openhands-work/issues") / (issue + ".npz"),
                    allow_pickle=False,
                ) as archive:
                    records = json.loads(str(archive["meta"]))
                runs.append([issue, [[r["record"], len(r["turns"])] for r in records]])
            out.write(line(extract(group, runs, selected, dispatch, refs)))
    assert (
        len(refs) == len(selected) == 192
        and sum(r["donor"] is not None for r in refs.values()) == 50
    )
    (INPUT / "baseline_states.json").write_text(
        json.dumps(refs, indent=2, sort_keys=True) + "\n"
    )
    masks = {}
    for name in ("contract", "quality"):
        features = read(WORK / (name + "-validation") / "features.json.gz")
        masks[name] = {
            str(f["i"]): sum((d is not None) << w for w, d in enumerate(f["donors"]))
            for f in features
            if f["n"] == 2048
        }
    (INPUT / "document_donors.json").write_bytes(line(masks))


if __name__ == "__main__":
    main()
