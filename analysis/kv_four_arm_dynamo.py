"""Read a frozen prefix snapshot with the upstream in-process Dynamo selector."""

import asyncio
from pathlib import Path
import tempfile
import time

from dynamo._core import SelectionService
import zmq

try:
    import msgpack
except ImportError:
    from pip._vendor import msgpack


async def choose(tokens, prefixes, *, busy_worker=None):
    if len(prefixes) != 2 or any(p % 16 or not 0 <= p <= len(tokens) for p in prefixes):
        raise ValueError("invalid two-worker block-aligned snapshot")
    with tempfile.TemporaryDirectory() as directory, zmq.Context() as ctx:
        pubs = []
        service = SelectionService(indexer_threads=1)
        try:
            for worker, size in enumerate(prefixes):
                endpoint = "ipc://" + str(Path(directory) / str(worker))
                sock = ctx.socket(zmq.XPUB)
                sock.setsockopt(zmq.LINGER, 0)
                sock.bind(endpoint)
                pubs.append(sock)
                await service.upsert_worker(
                    dict(
                        worker_id=worker + 1,
                        block_size=16,
                        endpoint=f"fixture-{worker}",
                        kv_events_endpoints={0: endpoint},
                    )
                )
                if not await asyncio.to_thread(sock.poll, 4000, zmq.POLLIN):
                    raise RuntimeError("KV subscription did not arrive")
                assert sock.recv().startswith(b"\x01")
                if size:
                    event = dict(
                        type="BlockStored",
                        block_hashes=list(range(1, 1 + size // 16)),
                        parent_block_hash=None,
                        token_ids=tokens[:size],
                        block_size=16,
                        medium="GPU",
                    )
                    sock.send_multipart(
                        [
                            b"",
                            (0).to_bytes(8, "big"),
                            msgpack.packb([0.0, [event], 0], use_bin_type=True),
                        ]
                    )
            request = dict(token_ids=tokens)
            deadline = time.monotonic() + 4
            while True:
                overlap = await service.overlap_scores(request)
                indexed = {
                    r["worker_id"]: r["device_blocks"] * overlap["block_size"]
                    for r in overlap["workers"]
                }
                hits = [indexed.get(w, 0) for w in (1, 2)]
                if hits == list(prefixes):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"incorrect indexed prefixes {overlap!r}")
                await asyncio.sleep(0.015)
            if busy_worker is not None:
                await service.create_reservation(
                    dict(
                        selection_id="busy",
                        worker_id=busy_worker + 1,
                        token_ids=[90001] * (2 * len(tokens)),
                        dp_rank=0,
                    )
                )
            loads = service.loads()
            decision = await service.select(request)
            return dict(
                worker=decision["worker_id"] - 1,
                observed=hits,
                decision=decision,
                loads=loads,
            )
        finally:
            service.shutdown()
            for sock in pubs:
                sock.close()


if __name__ == "__main__":
    for hot in (0, 1):
        shape = [32, 32]
        shape[hot] = 160
        for busy in (None, hot):
            result = asyncio.run(choose(list(range(256)), shape, busy_worker=busy))
            print(shape, busy, result["worker"], flush=True)
            assert result["worker"] == (hot if busy is None else 1 - hot)
