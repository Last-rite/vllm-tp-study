"""One FIFO worker. Only ordinary model output is eligible for the exact prefix store."""

from collections import OrderedDict
from time import perf_counter_ns as now
import traceback


class Pages:
    def __init__(self, capacity=2048):
        self.capacity = capacity
        self.lru = OrderedDict()
        self.free = list(reversed(range(capacity)))
        self.layers = []

    def match(self, row):
        for i, b in enumerate(row["blocks"][: (len(row["tokens"]) - 1) // 16]):
            if b not in self.lru:
                return i * 16
        return ((len(row["tokens"]) - 1) // 16) * 16

    def write(self, blocks, cache=None):
        assert len(blocks) <= self.capacity
        old = set(self.lru)
        incoming = set(blocks)
        count = max(0, len(old | incoming) - self.capacity)
        removed = [b for b in self.lru if b not in incoming][:count]
        for b in removed:
            self.free.append(self.lru.pop(b))
        first = next((i for i, b in enumerate(blocks) if b not in old), len(blocks))
        assert all(b not in old for b in blocks[first:])
        slots = []
        for b in blocks[first:]:
            self.lru[b] = self.free.pop()
            slots.append(self.lru[b])
        for b in reversed(blocks):
            self.lru.move_to_end(b)
        if cache is not None and slots:
            import torch
            from kv_executor import layer_kv

            device = layer_kv(cache, 0)[0].device
            ix = torch.tensor(slots, device=device, dtype=torch.long)
            for i in range(len(cache.layers)):
                kv = layer_kv(cache, i)
                if i == len(self.layers):
                    self.layers.append(
                        [
                            v.new_empty((self.capacity, v.size(1), 16, v.size(3)))
                            for v in kv
                        ]
                    )
                for v, bank in zip(kv, self.layers[i]):
                    segment = v[0, :, first * 16 : len(blocks) * 16, :].reshape(
                        v.size(1), len(slots), 16, v.size(3)
                    )
                    bank.index_copy_(0, ix, segment.transpose(0, 1))
        return first, removed

    def prefix(self, model, blocks):
        import torch
        from transformers import DynamicCache

        c = DynamicCache(config=model.config)
        if blocks:
            ix = torch.tensor(
                [self.lru[b] for b in blocks], device=model.device, dtype=torch.long
            )
            for i, banks in enumerate(self.layers):
                kv = [
                    bank.index_select(0, ix)
                    .transpose(0, 1)
                    .reshape(1, bank.size(1), -1, bank.size(3))
                    for bank in banks
                ]
                c.update(*kv, i)
        return c


def capture(cache, start):
    from kv_executor import layer_kv
    from kv_packed_prefill import FIRST_UPPER

    span = slice(start, start + 2048)
    tiles = {
        i: tuple(v[0, :, span, :].clone() for v in layer_kv(cache, i))
        for i in range(FIRST_UPPER, len(cache.layers))
    }
    probe = layer_kv(cache, FIRST_UPPER - 1)[1][0, :, span, :].float().clone()
    return tiles, probe


def qualify_worker(model, sample, tau):
    from kv_cumulative_prefix import forward
    from kv_matched_prefix_service import qualify
    from kv_stock_decode_repeat import math_decode
    from kv_scale_receiver import verified
    import torch

    # Untimed, disjoint warm/qualification fixture. Exercise real page gather, split
    # prefill, packed all-fresh and adaptive verification on both devices.
    ids = sample[:2200]
    assert len(ids) >= 2112
    state = dict(tokens=ids, start=32, length=2048)
    ref, prefix, _, _ = qualify(model, state, dict(prefix=16), decode=math_decode)
    if not ref["passed"]:
        raise RuntimeError(f"forced-fresh control failed: {ref}")
    pages = Pages(8)
    pages.write([1], prefix)
    gathered = pages.prefix(model, [1])
    from kv_executor import layer_kv

    for i in range(len(prefix.layers)):
        assert all(
            torch.equal(x, y)
            for x, y in zip(layer_kv(prefix, i), layer_kv(gathered, i))
        )
    _, ordinary = forward(model, ids)
    donor = capture(ordinary, state["start"])
    del ordinary
    lg, cache, scores = verified(model, state, state, donor, gathered, tau)
    assert (
        cache.get_seq_length() == len(ids)
        and len(scores) == 2048
        and torch.isfinite(lg).all()
    )
    forward(model, ids[16:], gathered)
    if model.device.type == "cuda":
        torch.cuda.synchronize()


def worker(rank, inbox, outbox, sim, warm, tau):
    import contextlib

    try:
        model = None
        uuid = f"cpu-fixture-{rank}"
        if not sim:
            import torch
            from kv_executor import load_hf
            from kv_cumulative_prefix import forward
            from kv_scale_receiver import verified

            if (
                torch.cuda.device_count() != 1
                or "H100" not in torch.cuda.get_device_name(0)
            ):
                raise RuntimeError("worker needs one visible H100")
            model, _ = load_hf("model", "cuda", "bfloat16")
            uuid = str(torch.cuda.get_device_properties(0).uuid)
        with contextlib.nullcontext() if sim else torch.inference_mode():
            if not sim:
                qualify_worker(model, warm, tau)
            outbox.put(
                dict(
                    type="ready",
                    rank=rank,
                    uuid=uuid,
                    forced_fresh_and_pages_passed=None if sim else True,
                )
            )
            while True:
                msg = inbox.get()
                if msg is None:
                    break
                if msg[0] == "reset":
                    pages, donors, rows = Pages(), OrderedDict(), msg[1]
                    outbox.put(dict(type="reset", rank=rank))
                    continue
                _, i, promised, expected = msg
                row = rows[i]
                begin = now()
                pre = min(promised, pages.match(row))
                key = row["key"]
                resident = donors.get(key)
                use = (
                    expected is not None
                    and resident is not None
                    and resident[0] == expected
                )
                if use:
                    donor = rows[expected]
                    assert donor["context"] != row["context"] and pre <= row["start"]
                    assert (
                        row["tokens"][row["start"] : row["start"] + 2048]
                        == donor["tokens"][donor["start"] : donor["start"] + 2048]
                    )
                if sim:
                    cache, token, accepted = None, None, None
                else:
                    prefix = pages.prefix(model, row["blocks"][: pre // 16])
                    if use:
                        lg, cache, scores = verified(
                            model,
                            dict(row, length=2048),
                            donor,
                            resident[1],
                            prefix,
                            tau,
                        )
                        accepted = int((scores <= tau).sum())
                    else:
                        lg, cache = forward(model, row["tokens"][pre:], prefix)
                        accepted = None
                    token = int(lg.argmax())
                    assert cache.get_seq_length() == len(row["tokens"])
                end = now()
                outbox.put(
                    dict(
                        type="token",
                        rank=rank,
                        i=i,
                        begin=begin,
                        end=end,
                        token=token,
                        prefix_used=pre,
                        verified=use,
                        accepted=accepted,
                    )
                )
                first, removed = (
                    (len(row["blocks"]), [])
                    if use
                    else pages.write(row["blocks"], cache)
                )
                if key is not None:
                    if key not in donors:
                        donors[key] = (i, None if sim else capture(cache, row["start"]))
                        if len(donors) > 16:
                            donors.popitem(last=False)
                    donors.move_to_end(key)
                if not sim:
                    torch.cuda.synchronize()
                    del lg, cache, prefix
                outbox.put(
                    dict(
                        type="commit",
                        rank=rank,
                        i=i,
                        prefix=pre,
                        verified=use,
                        first=first,
                        removed=removed,
                        done=now(),
                    )
                )
    except BaseException:
        outbox.put(dict(type="error", detail=traceback.format_exc()))
        raise
