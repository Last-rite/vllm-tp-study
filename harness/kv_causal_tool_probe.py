"""Collect calibration and historical verifier rows with the packed executor's eager attention."""
import gzip
import json
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
import transformers
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3Model, Qwen3RotaryEmbedding

import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER, prepare_reference


@torch.inference_mode()
def main():
    assert os.environ["SLURM_JOB_ID"] and "H100" in torch.cuda.get_device_name()
    assert torch.__version__ == "2.13.0+cu129" and transformers.__version__ == "5.19.0"
    prepare_reference()
    cfg = Qwen3Config.from_pretrained("model", local_files_only=True)
    cfg.layer_types = cfg.layer_types[:FIRST_UPPER]
    cfg.num_hidden_layers = FIRST_UPPER
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3Model(cfg)
    model.rotary_emb = Qwen3RotaryEmbedding(cfg)
    model.norm = torch.nn.Identity()
    with safe_open("model/model-00001-of-00005.safetensors", framework="pt", device="cpu") as f:
        weights = {k:f.get_tensor("model."+k) for k in model.state_dict()}
    assert all(w.dtype == torch.bfloat16 for w in weights.values())
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval().to("cuda")

    def signature(view, length):
        n = len(view["tokens"])
        ref.H.capture_layer = FIRST_UPPER-1
        ref.H.anchors = list(range(n-32,n))
        assert view["start"] + length == ref.H.anchors[0]
        model(input_ids=torch.tensor([view["tokens"]], device="cuda"), use_cache=True)
        sl = slice(view["start"], view["start"]+length)
        cap = ref.H.captured
        ref.H.captured = {}
        return cap["v"][:,sl].contiguous(), cap["att"][:,sl].contiguous()

    with gzip.open("probe.json.gz","rt") as f:
        episodes = json.load(f)
    rows = {}
    for i, e in enumerate(episodes):
        views = e["views"]
        training = e["split"] == "train"
        assert set(views) == ({"A","B","A2","B2","Z"} if training else {"A","B","A2","B2"})
        current = signature(views["Z"],e["length"]) if training else None
        for w in "AB":
            donor, _ = signature(views[w],e["length"])
            prime = signature(views[w+"2"],e["length"])
            for name, sig in (("prior",prime),("target",current)):
                if sig is None:
                    continue
                v, att = sig
                heads, kv = att.shape[0], v.shape[0]
                grouped = att.reshape(kv,heads//kv,-1).sum(1)
                score = (grouped * (v-donor).abs().sum(-1)).sum(0) / heads
                assert torch.isfinite(score).all()
                rows[e["task"]+"/"+name+w] = score.cpu().numpy()
        if (i+1)%20 == 0:
            print("collected", i+1, flush=True)
    assert not Path("scores.npz").exists()
    np.savez_compressed("scores.npz", **rows)
    print("verifier arrays",len(rows),"job",os.environ["SLURM_JOB_ID"])


if __name__ == "__main__":
    main()
