"""Live Local vs Joint on recorded OpenHands turns, two job-local FIFO replicas."""

import argparse
import asyncio
from collections import OrderedDict
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import tempfile
from time import perf_counter_ns as now

from openhands_worker import Pages, worker


def read_packet(root, entry):
    data = gzip.decompress((root / entry["file"]).read_bytes())
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Packet hash mismatch for group {entry['group']}")
    return json.loads(data)


class Index:
    def __init__(self):
        from dynamo._core import SelectionService
        import zmq

        self.svc = SelectionService(indexer_threads=1)
        self.ctx = zmq.Context()
        self.tmp = tempfile.TemporaryDirectory()
        self.pubs, self.seq = [], [0, 0]

    async def start(self):
        import zmq

        for w in (0, 1):
            ep = "ipc://" + str(Path(self.tmp.name) / str(w))
            sock = self.ctx.socket(zmq.XPUB)
            self.pubs.append(sock)
            sock.setsockopt(zmq.LINGER, 0)
            sock.bind(ep)
            await self.svc.upsert_worker(
                dict(
                    worker_id=w + 1,
                    block_size=16,
                    endpoint=f"worker-{w}",
                    kv_events_endpoints={0: ep},
                )
            )
            if not await asyncio.to_thread(
                sock.poll, 4000, zmq.POLLIN
            ) or not sock.recv().startswith(b"\x01"):
                raise RuntimeError("Dynamo KV subscription failed")

    def publish(self, w, row, first, removed):
        try:
            import msgpack
        except ImportError:
            from pip._vendor import msgpack
        ids = row["blocks"]
        events = []
        if removed:
            events.append(dict(type="BlockRemoved", block_hashes=removed, medium="GPU"))
        if first < len(ids):
            events.append(
                dict(
                    type="BlockStored",
                    block_hashes=ids[first:],
                    parent_block_hash=ids[first - 1] if first else None,
                    token_ids=row["tokens"][16 * first : 16 * len(ids)],
                    block_size=16,
                    medium="GPU",
                )
            )
        if events:
            self.pubs[w].send_multipart(
                [
                    b"",
                    self.seq[w].to_bytes(8, "big"),
                    msgpack.packb([0.0, events, 0], use_bin_type=True),
                ]
            )
            self.seq[w] += 1

    async def native(self, row, prefixes):
        # Reserve a last token for logits even when the full prompt is block-aligned.
        query = dict(token_ids=row["tokens"][:-1])
        deadline = now() + 2_000_000_000
        while True:
            snap = await self.svc.overlap_scores(query)
            indexed = {
                r["worker_id"] - 1: 16 * r["device_blocks"] for r in snap["workers"]
            }
            if [indexed.get(w, 0) for w in (0, 1)] == prefixes:
                return (await self.svc.select(query))["worker_id"] - 1
            if now() > deadline:
                raise RuntimeError(
                    f"prefix index diverged: {indexed}, expected {prefixes}"
                )
            await asyncio.sleep(0.0002)

    def close(self):
        self.svc.shutdown()
        for s in self.pubs:
            s.close()
        self.ctx.term()
        self.tmp.cleanup()


def actions(packet, i, prefixes, banks, native):
    row = packet["rows"][i]
    n = len(row["tokens"])
    eligible, gains, sims = [None, None], [None, None], [0.0, 0.0]
    for w in (0, 1):
        entry = banks[w].get(row["key"])
        if entry is None or prefixes[w] > row["start"]:
            continue
        o, prev, last_pre = entry
        if packet["rows"][o]["context"] == row["context"]:
            continue
        g, sim = packet["gains"][f"{o},{prev},{i}"]
        a, b = packet["slopes"]
        eligible[w], gains[w], sims[w] = o, g + a * prefixes[w] + b * last_pre, sim
    local = 2 * native + int(gains[native] is not None and gains[native] > 0)
    if all(g is None for g in gains):
        return local, local, eligible
    a, b, c = packet["ordinary_beta"]
    costs = [a + b * (n - p) / 1000 + c * (n - p) * (n + p) / 1e6 for p in prefixes]
    opts = [(costs[w], 0, w != native, w) for w in (0, 1)]
    opts.extend(
        (costs[w] - g, 1, w != native, w) for w, g in enumerate(gains) if g is not None
    )
    _, v, _, w = min(opts)
    if v and all(g is not None for g in gains):
        net = [g - (cost - min(costs)) for cost, g in zip(costs, gains)]
        if min(net) > 0 and abs(net[0] - net[1]) <= 1e-9 and sims[0] != sims[1]:
            w = int(sims[1] > sims[0])
    return local, 2 * w + v, eligible


def receive(q, expected, n):
    messages = []
    for _ in range(n):
        m = q.get(timeout=150)
        messages.append(m)
        if m["type"] != expected:
            raise RuntimeError(m)
    if {m["rank"] for m in messages} != {0, 1}:
        raise RuntimeError("duplicate worker response")
    return messages


async def block(packet, arm, rate, qs, out):
    rows = packet["rows"]
    for q in qs:
        q.put(("reset", rows))
    receive(out, "reset", 2)
    ix = Index()
    try:
        await ix.start()
        caches, banks = [Pages(), Pages()], [OrderedDict(), OrderedDict()]
        audit = {}
        complete = {}
        pending = list(range(len(rows)))
        commits = 0
        ts0, ticks = now(), [r["tick"] for r in rows]
        offsets = [
            round(
                (t - ticks[0])
                * 1e9
                * (len(rows) - 1)
                / max(1, ticks[-1] - ticks[0])
                / rate
            )
            if rate
            else 0
            for t in ticks
        ]
        while commits < len(rows):
            try:
                while True:
                    m = out.get_nowait()
                    if m["type"] == "error":
                        raise RuntimeError(m["detail"])
                    i, w = m["i"], m["rank"]
                    r, log = rows[i], audit[i]
                    if m["type"] == "token":
                        # Timestamp before bookkeeping/reservation release.
                        log["received"] = complete[i] = now() - ts0
                        log.update(
                            begin=m["begin"] - ts0,
                            end=m["end"] - ts0,
                            prefix_used=m["prefix_used"],
                            verified=m["verified"],
                            accepted=m["accepted"],
                            token=m["token"],
                        )
                        await ix.svc.free_reservation(str(i))
                    elif m["type"] == "commit":
                        if not m["verified"]:
                            first, gone = caches[w].write(r["blocks"])
                            if (first, gone) != (m["first"], m["removed"]):
                                raise RuntimeError("device and dispatcher LRU disagree")
                            ix.publish(w, r, first, gone)
                        k = r["key"]
                        if k is not None:
                            if k not in banks[w]:
                                banks[w][k] = [i, -1, 0]
                                if len(banks[w]) > 16:
                                    banks[w].popitem(last=False)
                            elif m["verified"]:
                                banks[w][k][1:] = [i, m["prefix"]]
                            banks[w].move_to_end(k)
                        log["evicted_blocks"] = len(m["removed"])
                        log["commit"] = m["done"] - ts0
                        commits += 1
                    else:
                        raise RuntimeError(m)
            except Empty:
                pass
            sent_one = False
            for i in pending:
                r = rows[i]
                if offsets[i] > now() - ts0:
                    break
                pred = r["predecessor"]
                if pred is not None and pred not in complete:
                    continue
                ready = max(offsets[i], complete.get(pred, 0))
                t0 = now()
                prefixes = [p.match(r) for p in caches]
                native = await ix.native(r, prefixes)
                local, joint, donors = actions(packet, i, prefixes, banks, native)
                a = local if arm == "local" else joint
                w = a // 2
                await ix.svc.create_reservation(
                    dict(
                        selection_id=str(i),
                        worker_id=w + 1,
                        dp_rank=0,
                        token_ids=r["tokens"],
                    )
                )
                sent = now() - ts0
                audit[i] = dict(
                    id=r["id"],
                    issue=r["issue"],
                    predecessor=pred,
                    scheduled=offsets[i],
                    ready=ready,
                    sent=sent,
                    worker=w,
                    native=native,
                    local=local,
                    joint=joint,
                    action=a,
                    donors=donors,
                    prefixes=prefixes,
                    dispatch_ns=ts0 + sent - t0,
                )
                qs[w].put(("run", i, prefixes[w], donors[w] if a % 2 else None))
                pending.remove(i)
                sent_one = True
                break
            if not sent_one:
                await asyncio.sleep(0.0002)
        return dict(
            group=packet["group"],
            arm=arm,
            rate=rate,
            rows=[audit[i] for i in range(len(rows))],
        )
    finally:
        ix.close()


async def run(a):
    import statistics

    root = a.stage.resolve()
    manifest = json.loads((root / "groups.json").read_text())
    cal, ev = (
        [r for r in manifest if r["split"] == part] for part in ("cal", a.cohort)
    )
    warm_packet = read_packet(root, cal[0])
    warm = next(r["tokens"] for r in warm_packet["rows"] if len(r["tokens"]) >= 2200)
    sim = a.cpu_sim
    result = dict(
        simulation=sim,
        job=os.getenv("SLURM_JOB_ID"),
        blocks=[],
        finished=False,
        index=a.index,
        cohort=(a.cohort if a.calibration else "cal"),
        manifest_sha256=hashlib.sha256((root / "groups.json").read_bytes()).hexdigest(),
    )
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.calibration:
        ref = json.loads(a.calibration.read_text())
        assert (
            ref["finished"]
            and ref["simulation"] == sim
            and ref["manifest_sha256"] == result["manifest_sha256"]
        )
        capacity = ref["capacity_rps"]
        record = ev[a.index]
        packet = read_packet(root, record)
        plan = []
        for load in (0.5, 0.9) if (a.index // 2) % 2 == 0 else (0.9, 0.5):
            order = (
                ("local", "joint")
                if (a.index % 2 == 0) == (load == 0.5)
                else ("joint", "local")
            )
            plan.extend((packet, arm, load * capacity, load) for arm in order)
    else:
        plan = [(read_packet(root, r), "local", 0.0, 0.0) for r in cal]

    def save():
        tmp = a.out.with_suffix(".partial.tmp")
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
        tmp.replace(a.out)

    ctx = mp.get_context("spawn")
    qs, out = [ctx.Queue() for _ in range(2)], ctx.Queue()
    dev = [] if sim else os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if not sim and len(dev) != 2:
        raise ValueError("two allocated H100s required")
    ps = []
    try:
        for w in (0, 1):
            if not sim:
                os.environ["CUDA_VISIBLE_DEVICES"] = dev[w]
            p = ctx.Process(
                target=worker, args=(w, qs[w], out, sim, warm, warm_packet["tau"])
            )
            p.start()
            ps.append(p)
        if not sim:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(dev)
        result["workers"] = receive(out, "ready", 2)
        assert len({r["uuid"] for r in result["workers"]}) == 2
        for packet, arm, rate, load in plan:
            b = await block(packet, arm, rate, qs, out)
            b["load"] = load
            result["blocks"].append(b)
            save()
        if not a.calibration:
            rates = [
                len(b["rows"])
                * 1e9
                / (
                    max(r["received"] for r in b["rows"])
                    - min(r["sent"] for r in b["rows"])
                )
                for b in result["blocks"]
            ]
            result["capacity_rps"] = statistics.mean(rates)
            result["calibration_rates"] = rates
        result["finished"] = True
        save()
    finally:
        for q in qs:
            q.put(None)
        for p in ps:
            p.join(5)
            if p.is_alive():
                p.terminate()
                p.join()
    print("Complete:", a.out, "CPU fixture" if sim else "H100", len(plan), "blocks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--cohort", choices=("natural", "mechanism"), default="natural")
    p.add_argument("--index", type=int, default=0)
    p.add_argument(
        "--cpu-sim",
        action="store_true",
        help="exercise the actual dispatcher with zero GPU service; never a latency result",
    )
    args = p.parse_args()
    if args.index < 0:
        p.error("index must be nonnegative")
    asyncio.run(run(args))
