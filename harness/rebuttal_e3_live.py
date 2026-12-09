"""Rebuttal E3: job-local live dispatcher with an open-loop client and two GPU workers.

There is no network listener and no outside client. The parent process is both the client and the
dispatcher. It releases requests on a fixed Poisson schedule, asks the in-process Dynamo 1.6
SelectionService for its choice (load tracked by reservations), applies the arm's rule and sends the
request to exactly one worker through a process queue.

Each worker is one H100 running one request at a time, FIFO:
- ordinary prefill: `kv_cumulative_prefix.forward`;
- verified prefill: `kv_scale_receiver.verified`, the historical receiver used by E1.
It returns the first generated token. After an ordinary prefill of a span candidate, the worker
stores that request's 2,048-token span KV in an LRU donor bank of 16 slots. A verified request
refreshes the entry and becomes its `last` view. Donor writes become visible to the dispatcher only
when the worker reports them (completion-visible).

Arms (decision at arrival; no arm sees the current request's verifier or service outcome):
- local   Dynamo worker; verify there if it holds a donor with frozen predicted gain > 0.
- joint   submitted joint rule: kv_joint_finish.choose(gap=0, gains, native) plus the frozen
          similarity tie rule.
- qjoint  argmin over actions of Q_w + O(n) - g_w * verify, ties to ordinary, then the native worker.
- qord    argmin over workers of Q_w + O(n), ties to native, then local's mode rule on that worker.
Q_w is the predicted outstanding work on worker w: reserved at dispatch and removed at completion,
with the running request's elapsed time subtracted. O(n) is the nonnegative calibrated ordinary
service model from the calibration job.

  python rebuttal_e3_live.py              # inside the two-H100 job; reads packet.json.gz
  python rebuttal_e3_live.py --cpu-sim    # workstation dry run with simulated service times
"""
import asyncio
from collections import OrderedDict
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import sys
import time
import traceback

SLOTS = 16


def now_ns():
    return time.perf_counter_ns()


# ----------------------------------------------------------------------------------------- workers
def worker(rank, inbox, outbox, sim):
    try:
        reqs = load_packet()["requests"]
        tau = load_packet()["tau"]
        n_span = load_packet()["span"]
        if sim:
            model = None
            service = sim_service
        else:
            import torch
            from transformers import DynamicCache
            from kv_executor import load_hf, layer_kv
            from kv_cumulative_prefix import forward
            from kv_packed_prefill import FIRST_UPPER
            from kv_scale_receiver import verified
            torch.cuda.set_device(0)
            model, _ = load_hf("model", "cuda", "bfloat16")
            assert "H100" in torch.cuda.get_device_name(0)
            empty = lambda: DynamicCache(config=model.config)  # noqa: E731
        bank = OrderedDict()   # key -> dict(kv, probe, origin, last)
        uuid = None if sim else str(torch.cuda.get_device_properties(0).uuid)
        # Same as the E1 receiver (card_work is @torch.inference_mode): no autograd state.
        import contextlib
        with contextlib.nullcontext() if sim else torch.inference_mode():
            outbox.put(dict(type="ready", rank=rank, uuid=uuid))
            while True:
                msg = inbox.get()
                if msg is None:
                    break
                if msg[0] == "reset":
                    bank.clear()
                    if not sim:
                        torch.cuda.empty_cache()
                    outbox.put(dict(type="reset", rank=rank))
                    continue
                _, tag, rid, verify = msg
                r = reqs[rid]
                begin = now_ns()
                entry = bank.get(r["key"]) if verify else None
                evicted_before_run = bool(verify and entry is None)
                accepted = None
                if sim:
                    time.sleep(service(r, entry is not None) / 1000)
                    token = 0
                    cache = None
                elif entry is not None:
                    e = dict(tokens=r["tokens"], start=r["start"], length=n_span)
                    origin = dict(start=entry["origin_start"])
                    lg, cache, scores = verified(model, e, origin, (entry["kv"], entry["probe"]), empty(), tau)
                    token = int(lg.argmax())
                    torch.cuda.synchronize()
                    accepted = int((scores <= tau).sum())
                else:
                    lg, cache = forward(model, r["tokens"])
                    token = int(lg.argmax())
                    torch.cuda.synchronize()
                end = now_ns()
                outbox.put(dict(type="finish", rank=rank, tag=tag, rid=rid, start=begin, end=end, token=token,
                                verified=entry is not None, evicted_before_run=evicted_before_run, accepted=accepted))
                # completion-visible donor bank update (after the first token is returned)
                update = None
                if r["key"] is not None:
                    if entry is not None:
                        entry["last"] = rid
                        bank.move_to_end(r["key"])
                        update = dict(op="use", key=r["key"], last=rid)
                    elif r["key"] in bank:
                        bank.move_to_end(r["key"])
                        update = dict(op="touch", key=r["key"])
                    else:
                        s = r["start"]
                        if sim:
                            kv = probe = None
                        else:
                            span = slice(s, s + n_span)
                            kv = {}
                            for i in range(FIRST_UPPER, len(model.model.layers)):
                                k, v = layer_kv(cache, i)
                                kv[i] = k[0, :, span, :].clone(), v[0, :, span, :].clone()
                            _, pv = layer_kv(cache, FIRST_UPPER - 1)
                            probe = pv[0, :, span, :].float().clone()
                        bank[r["key"]] = dict(kv=kv, probe=probe, origin=rid, origin_start=s, last=None)
                        gone = None
                        if len(bank) > SLOTS:
                            gone, _ = bank.popitem(last=False)
                        update = dict(op="insert", key=r["key"], origin=rid, evicted=gone)
                del cache
                outbox.put(dict(type="bank", rank=rank, tag=tag, rid=rid, update=update, done=now_ns()))
    except BaseException:
        outbox.put(dict(type="error", rank=rank, detail=traceback.format_exc()))
        raise


def sim_service(r, verify):
    n = len(r["tokens"])
    ms = 6 + 0.028 * n + 1.2e-6 * n * n
    return ms - (0.55 * ms if verify else 0)


_PACKET = None


def load_packet():
    global _PACKET
    if _PACKET is None:
        with gzip.open("packet.json.gz", "rt") as f:
            _PACKET = json.load(f)
    return _PACKET


# --------------------------------------------------------------------------------------- dispatcher
def choose(gap, gains, parity):
    """Verbatim analysis.kv_joint_finish.choose."""
    waits = (max(0.0, -gap), max(0.0, gap))
    options = [(waits[w], 0, w != parity, w) for w in range(2)]
    options.extend((waits[w] - v, 1, w != parity, w) for w, v in enumerate(gains) if v is not None)
    _, verify, _, rank = min(options)
    return 2 * rank + verify


def joint_rule(gains, sims, native):
    """Context-only B of kv_shared_paper_confirm.ranking with gap = 0."""
    a = choose(0.0, gains, native)
    if a % 2 and all(g is not None for g in gains):
        net = list(gains)
        if min(net) > 0 and abs(net[0] - net[1]) <= 1e-9 and sims[0] != sims[1]:
            return 1 if sims[0] > sims[1] else 3
    return a


class Block:
    def __init__(self, spec, packet, svc, inboxes, outbox, origin_ns):
        self.spec, self.packet, self.svc = spec, packet, svc
        self.inboxes, self.outbox = inboxes, outbox
        self.reqs = packet["requests"]
        self.local = packet["local"]           # rid -> [doc, index in doc]
        self.tables = packet["tables"]         # doc -> {gain, sim, members}
        self.fit = packet["service_fit"]
        self.banks = [OrderedDict(), OrderedDict()]   # key -> [origin rid, last rid or None]
        self.out = [OrderedDict(), OrderedDict()]     # rid -> [predicted ms, dispatched ns]
        self.running_since = [None, None]
        self.rows = {}
        self.origin = origin_ns
        self.errors = []

    def O(self, n):
        a, b, c = self.fit
        return a + b * n + c * n * n

    def queue(self, w, t):
        total, first = 0.0, True
        for rid, (pred, sent) in self.out[w].items():
            if first and self.running_since[w] is not None:
                total += max(0.0, pred - (t - self.running_since[w]) / 1e6)
            else:
                total += pred
            first = False
        return total

    def gains(self, rid):
        doc, k = self.local[rid]
        tab = self.tables[doc]
        g, s, d = [None, None], [0.0, 0.0], [None, None]
        key = self.reqs[rid]["key"]
        if key is None:
            return g, s, d
        for w in (0, 1):
            ent = self.banks[w].get(key)
            if ent is None:
                continue
            if self.local[ent[0]][0] != doc:   # identical span text in another contract: no table entry
                continue
            o = self.local[ent[0]][1]
            p = -1 if ent[1] is None else self.local[ent[1]][1]
            v = tab["gain"][o][p + 1][k]
            if v is None:        # same-request or mismatched span: not a usable donor
                continue
            g[w], s[w], d[w] = v, tab["sim"][o][k], ent
        return g, s, d

    async def decide(self, rid, arm):
        tokens = self.reqs[rid]["tokens"]
        t0 = now_ns()
        sel = await self.svc.select(dict(token_ids=tokens))
        native = sel["worker_id"] - 1
        t1 = now_ns()
        g, s, d = self.gains(rid)
        n = len(tokens)
        q = [self.queue(w, t1) for w in (0, 1)]
        if arm == "local":
            w, v = native, int(g[native] is not None and g[native] > 0)
        elif arm == "joint":
            a = joint_rule(g, s, native)
            w, v = a // 2, a % 2
        elif arm == "qjoint":
            opts = [(q[w] + self.O(n), 0, w != native, w) for w in (0, 1)]
            opts += [(q[w] + self.O(n) - g[w], 1, w != native, w) for w in (0, 1) if g[w] is not None]
            _, v, _, w = min(opts)
        elif arm == "qord":
            _, _, w = min((q[w] + self.O(n), w != native, w) for w in (0, 1))
            v = int(g[w] is not None and g[w] > 0)
        else:
            raise ValueError(arm)
        pred = self.O(n) - (max(g[w], 0.0) if v else 0.0)
        sid = f"{self.spec['label']}/{rid}"
        await self.svc.create_reservation(dict(selection_id=sid, worker_id=w + 1, token_ids=tokens, dp_rank=0))
        t2 = now_ns()
        return w, v, dict(native=native, gains=g, queue_ms=q, predicted_ms=pred, sid=sid,
                          dynamo_ns=t1 - t0, decide_ns=t2 - t1, donors=[e is not None for e in d])

    async def consume(self, msg):
        rx = now_ns()
        if msg["type"] == "error":
            raise RuntimeError(msg["detail"])
        if msg.get("tag") != self.spec["label"]:
            raise RuntimeError(f"stray message {msg}")
        w, rid = msg["rank"], msg["rid"]
        if msg["type"] == "finish":
            row = self.rows[rid]
            first = next(iter(self.out[w]))
            assert first == rid, (first, rid)
            self.out[w].pop(rid)
            self.running_since[w] = rx if self.out[w] else None
            row.update(worker_start=msg["start"] - self.origin, worker_end=msg["end"] - self.origin,
                       received=rx - self.origin, token=msg["token"], verified=msg["verified"],
                       evicted_before_run=msg["evicted_before_run"], accepted=msg["accepted"])
            await self.svc.prefill_complete(row["sid"])
            await self.svc.free_reservation(row["sid"])
        elif msg["type"] == "bank":
            u = msg["update"]
            self.rows[rid]["bank_done"] = msg["done"] - self.origin
            if u is None:
                return
            b = self.banks[w]
            if u["op"] == "insert":
                b[u["key"]] = [u["origin"], None]
                if u["evicted"] is not None:
                    b.pop(u["evicted"])
            elif u["op"] == "use":
                b[u["key"]][1] = u["last"]
                b.move_to_end(u["key"])
            else:
                b.move_to_end(u["key"])

    def pending(self):
        return sum(len(o) for o in self.out) + sum("bank_done" not in r for r in self.rows.values())

    async def run(self):
        spec = self.spec
        start = now_ns()
        self.origin = start
        for i, (rid, offset) in enumerate(zip(spec["stream"], spec["arrival_ns"])):
            due = start + offset
            while True:
                try:
                    await self.consume(self.outbox.get_nowait())
                    continue
                except Empty:
                    pass
                if now_ns() >= due:
                    break
                await asyncio.sleep(0.0002)
            released = now_ns()
            w, v, info = await self.decide(rid, spec["arm"])
            self.out[w][rid] = [info["predicted_ms"], now_ns()]
            if self.running_since[w] is None:
                self.running_since[w] = now_ns()
            sent = now_ns()
            self.rows[rid] = dict(i=i, rid=rid, scheduled=offset, released=released - start, sent=sent - start,
                                  worker=w, verify=v, **info)
            self.inboxes[w].put(("run", spec["label"], rid, v))
        deadline = time.monotonic() + spec.get("drain_s", 60)
        while self.pending():
            if time.monotonic() > deadline:
                break
            try:
                await self.consume(self.outbox.get(timeout=0.05))
            except Empty:
                pass
        return dict(label=spec["label"], arm=spec["arm"], seed=spec.get("seed"), load=spec.get("load"),
                    rate=spec.get("rate"), requests=len(spec["stream"]), completed=sum("received" in r for r in self.rows.values()),
                    unfinished=self.pending(), rows=[self.rows[r] for r in spec["stream"] if r in self.rows])


async def serial_service(packet, inboxes, outbox, spec):
    """Calibration: each worker runs its list strictly one at a time (no queue) with ordinary prefill."""
    rows = []
    lists = spec["per_worker"]
    for j in range(max(map(len, lists))):
        sent = []
        for w in (0, 1):
            if j < len(lists[w]):
                inboxes[w].put(("run", spec["label"], lists[w][j], 0))
                sent.append(w)
        got = 0
        while got < 2 * len(sent):
            m = outbox.get(timeout=60)
            if m["type"] == "error":
                raise RuntimeError(m["detail"])
            if m["type"] == "finish":
                rows.append(dict(rid=m["rid"], worker=m["rank"], ms=(m["end"] - m["start"]) / 1e6,
                                 tokens=len(packet["requests"][m["rid"]]["tokens"])))
            got += 1
    return dict(label=spec["label"], kind="serial", rows=rows)


async def acks(outbox):
    got = 0
    while got < 2:
        m = outbox.get(timeout=60)
        if m["type"] == "error":
            raise RuntimeError(m["detail"])
        got += m["type"] == "reset"


async def warm(steps, inboxes, outbox):
    """Untimed warm-up on calibration-contract requests through the measured code path: per worker,
    ordinary prefills (which fill the donor bank) followed by verified prefills from that bank.
    The parent sends each step only after the previous step's bank update, so donors are visible."""
    rows = []
    for rid, verify in steps:
        for w in (0, 1):
            inboxes[w].put(("run", "warm", rid, verify))
        got = 0
        while got < 4:
            m = outbox.get(timeout=60)
            if m["type"] == "error":
                raise RuntimeError(m["detail"])
            if m["type"] == "finish":
                assert m["verified"] == bool(verify), m
                rows.append(dict(rid=rid, worker=m["rank"], verified=m["verified"], ms=(m["end"] - m["start"]) / 1e6))
            got += 1
    return rows


async def parent(sim):
    packet = load_packet()
    if Path("dynamo.tgz").exists() and not Path("dynamo").exists():
        import tarfile
        with tarfile.open("dynamo.tgz") as t:
            t.extractall(".", filter="data")
    sys.path.insert(0, os.getcwd())
    from dynamo._core import SelectionService
    ctx = mp.get_context("spawn")
    inboxes = [ctx.Queue() for _ in range(2)]
    outbox = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(i, inboxes[i], outbox, sim)) for i in range(2)]
    if not sim:
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        assert len(devices) == 2
    for i, p in enumerate(procs):
        if not sim:
            os.environ["CUDA_VISIBLE_DEVICES"] = devices[i]
        p.start()
    if not sim:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    result = dict(job=os.environ.get("SLURM_JOB_ID"), design=packet["design"], workers=[], blocks=[], skipped=[])
    t_start = time.monotonic()
    budget = packet["budget_s"]
    try:
        for _ in range(2):
            m = outbox.get(timeout=240)
            if m["type"] != "ready":
                raise RuntimeError(m)
            result["workers"].append(m)
        result["load_s"] = time.monotonic() - t_start
        if packet.get("warm"):
            result["warm"] = await warm(packet["warm"], inboxes, outbox)
            for q in inboxes:
                q.put(("reset",))
            await acks(outbox)
        for spec in packet["blocks"]:
            if time.monotonic() - t_start + spec["estimate_s"] > budget:
                result["skipped"].append(spec["label"])
                continue
            svc = SelectionService(indexer_threads=1)
            for w in (1, 2):
                await svc.upsert_worker(dict(worker_id=w, block_size=16, endpoint=f"e3-{w}",
                                             kv_events_endpoints={0: f"ipc:///tmp/e3-unused-{os.getpid()}-{w}"}))
            t0 = time.monotonic()
            if spec.get("kind") == "serial":
                res = await serial_service(packet, inboxes, outbox, spec)
            else:
                res = await Block(spec, packet, svc, inboxes, outbox, now_ns()).run()
            res["wall_s"] = time.monotonic() - t0
            svc.shutdown()
            for q in inboxes:
                q.put(("reset",))
            await acks(outbox)
            result["blocks"].append(res)
            save(result)
            print("block", spec["label"], res.get("completed", len(res["rows"])), f"{res['wall_s']:.1f}s", flush=True)
    finally:
        for q in inboxes:
            q.put(None)
        for p in procs:
            p.join(timeout=20)
            if p.is_alive():
                p.terminate()
                p.join()
        result["total_s"] = time.monotonic() - t_start
        save(result)


def save(result):
    p = Path("live-result.json")
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(p)


if __name__ == "__main__":
    asyncio.run(parent("--cpu-sim" in sys.argv))
