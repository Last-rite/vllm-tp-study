"""Use the teammate's unmodified attention capture and pinned N44 framework versions."""
import sys
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3Model, Qwen3RotaryEmbedding

from kv_chronological_pilot import run
from kvreuse_probe import Hooks, patch_qwen3


class ReferenceProbe:
    def __init__(self, path, device):
        assert torch.__version__=="2.13.0+cu129" and transformers.__version__=="5.19.0"
        patch_qwen3()
        cfg=Qwen3Config.from_pretrained(str(Path(path).parent),local_files_only=True)
        cfg.layer_types=cfg.layer_types[:5]
        cfg.num_hidden_layers=5
        cfg._attn_implementation="sdpa"
        with torch.device("meta"):
            model=Qwen3Model(cfg)
        model.rotary_emb=Qwen3RotaryEmbedding(cfg)
        model.norm=torch.nn.Identity()   # downstream of the last capture
        with safe_open(path,framework="pt",device="cpu") as f:
            weights={k:f.get_tensor("model."+k) for k in model.state_dict()}
        assert all(w.dtype==torch.bfloat16 for w in weights.values())
        model.load_state_dict(weights,strict=True,assign=True)
        self.model=model.eval().to(device)
        Hooks.capture_layer=4
        self.device=device

    @torch.inference_mode()
    def signature(self,p,length):
        Hooks.anchors=p["question"][-32:] or [len(p["tokens"])-1]
        self.model(input_ids=torch.tensor([p["tokens"]],device=self.device),use_cache=False)
        sl=slice(p["start"],p["start"]+length)
        v=Hooks.captured["v"][:,sl].float()
        att=Hooks.captured["att"][:,sl].float() if p["question"] else None
        return v,att


if __name__=="__main__":
    run(Path(sys.argv[1]),ReferenceProbe)
