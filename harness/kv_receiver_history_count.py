"""Read a completed prior's actual fast-receiver mask without benchmarking extra arms."""

import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import torch
import kv_executor as ref
from kv_anchor_attention import anchor_attention
from kv_packed_prefill import FIRST_UPPER, packed_prefill, prepare_reference


@torch.inference_mode()
def main():
    with gzip.open("probe.json.gz", "rt") as f:
        d = json.load(f)
    prepare_reference()
    model, _ = ref.load_hf("model", "cuda", "bfloat16")
    helper = ref.Reference(model, FIRST_UPPER)
    assert "H100" in torch.cuda.get_device_name()
    results = []
    for row in d["cases"]:
        old, new, n = row["origin"], row["target"], row["length"]
        a, b = old["start"], new["start"]
        ids = new["tokens"]
        N = len(ids)
        assert old["tokens"][a : a + n] == ids[b : b + n]
        positions = list(range(a, a + n))
        cached, values = helper.donor_kv(
            dict(
                matched=positions,
                donors={"D": dict(tokens=old["tokens"], map={p: p for p in positions})},
            ),
            "D",
        )
        delta = torch.full((n,), b - a, dtype=torch.long, device=model.device)
        adjusted = {
            k: (ref.rerotate(model, x, delta), v) for k, (x, v) in cached.items()
        }
        case = dict(
            tokens=ids, matched=list(range(b, b + n)), anchors=list(range(N - 32, N))
        )
        with anchor_attention(model):
            _, cache, _, _, scores = packed_prefill(
                model, case, (adjusted, values), d["tau"], forced=None
            )
        assert cache.get_seq_length() == N
        flags = scores.cpu().numpy() > d["tau"]
        results.append(
            dict(
                id=row["id"],
                n=n,
                N=N,
                failed=int(flags.sum()),
                mask=sha256(
                    np.packbits(flags, bitorder="little").tobytes()
                ).hexdigest(),
            )
        )
    Path("receiver-counts.json").write_text(
        json.dumps(
            dict(job=os.environ["SLURM_JOB_ID"], design=d["design"], rows=results),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
