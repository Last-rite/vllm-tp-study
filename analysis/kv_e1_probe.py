"""CPU reference for E1. Run prepare, freeze predictions, then reveal held-out outcomes."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3RotaryEmbedding

SHARD = "model-00001-of-00005.safetensors"
SHARD_SHA = "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Probe:
    def __init__(self, assets):
        if sha(assets / SHARD) != SHARD_SHA:
            raise ValueError("checkpoint digest mismatch")
        cfg = Qwen3Config.from_json_file(assets / "config.json")
        cfg.num_hidden_layers = 5
        cfg.layer_types = cfg.layer_types[:5]
        cfg._attn_implementation = "eager"
        with torch.device("meta"):
            self.model = Qwen3Model(cfg)
        self.model.rotary_emb = Qwen3RotaryEmbedding(cfg, device="cpu")
        # The final model norm is downstream of the measured attention and V.
        self.model.norm = torch.nn.Identity()
        with safe_open(assets / SHARD, framework="pt", device="cpu") as f:
            weights = {k: f.get_tensor("model." + k) for k in self.model.state_dict()}
        self.model.load_state_dict(weights, assign=True, strict=True)
        self.model.eval()

    @torch.inference_mode()
    def signature(self, prompt, length):
        result = self.model(torch.tensor([prompt["tokens"]]), use_cache=True, output_attentions=True)
        start = prompt["start"]
        # Raw layer-five V is cached in [batch, KV head, source, width] order.
        values = result.past_key_values.layers[4].values[0, :, start:start+length].transpose(0, 1).float()
        anchors = prompt["question"][-32:]
        if not anchors:
            return values, None
        full = result.attentions[4][0, :, anchors].float()
        if (full.sum(-1) - 1).abs().max() > 0.005:
            raise ValueError("attention normalization failed")
        for j, pos in enumerate(anchors):
            if full[:, j, pos+1:].count_nonzero():
                raise ValueError("causal attention check failed")
        return values, full.mean(1)[:, start:start+length].T


def measure(target, donor, attention):
    delta = target - donor
    head_l1 = delta.abs().sum(-1).repeat_interleave(4, dim=1)
    score = (attention * head_l1).mean(1)
    return torch.stack((score, delta.square().mean((1, 2)), delta.abs().mean((1, 2))), dim=1).numpy()


def collect(probe, ep, stage, out, controls=False):
    length = ep["length"]
    if stage == "prepare":
        donor = torch.stack([probe.signature(p, length)[0] for p in ep["donors"]])
        prior = []
        for p, values in zip(ep["primes"], donor, strict=True):
            fresh, attn = probe.signature(p, length)
            prior.append(measure(fresh, values, attn))
        data = {"prior": np.stack(prior)}
        if ep["split"] != "train":
            data["donor"] = donor.numpy()
            return data
    else:
        with np.load(out / (ep["request"] + ".prepare.npz")) as old:
            donor = torch.from_numpy(old["donor"])
        data = {}
    fresh, attention = probe.signature(ep["target"], length)
    if controls:
        target = ep["target"]
        other = ep["primes"][0]
        q = [other["tokens"][i] for i in other["question"]]
        start_q = target["question"][0]
        altered = dict(target, tokens=target["tokens"][:start_q] + q,
                       question=list(range(start_q, start_q+len(q))))
        changed_v, changed_a = probe.signature(altered, length)
        data["controls"] = np.array([
            abs(measure(fresh, fresh, attention)).max(),
            float((changed_v - fresh).abs().max()),
            float((changed_a - attention).abs().max()),
            float((donor[0]-donor[1]).abs().max()),
        ])
    data["outcome"] = np.stack([measure(fresh, d, attention) for d in donor])
    if not np.isfinite(data["outcome"]).all():
        raise ValueError("nonfinite verifier output")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "reveal"])
    p.add_argument("assets", type=Path)
    p.add_argument("episodes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    identity = {"episodes": sha(args.episodes), "probe": sha(Path(__file__)),
                "shard": SHARD_SHA, "torch": str(torch.__version__), "threads": args.threads,
                "config": sha(args.assets / "config.json")}
    manifest = args.out / "probe_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("use a fresh directory for changed inputs or software")
    manifest.write_text(json.dumps(identity, indent=2) + "\n")
    episodes = [json.loads(line) for line in args.episodes.read_text().splitlines()]
    if args.stage == "reveal":
        seal = json.loads((args.out / "freeze.json").read_text())
        if seal["episodes"] != identity["episodes"] or seal["predictions"] != sha(args.out / "predictions.jsonl"):
            raise ValueError("frozen prediction digest mismatch")
        episodes = [e for e in episodes if e["split"] != "train"]
    probe = Probe(args.assets)
    for i, ep in enumerate(episodes):
        final = args.out / f'{ep["request"]}.{args.stage}.npz'
        if final.exists():
            continue
        data = collect(probe, ep, args.stage, args.out, controls=i == 0 and args.stage == "prepare")
        with tempfile.NamedTemporaryFile(dir=args.out, suffix=".npz", delete=False) as tmp:
            np.savez_compressed(tmp, **data)
        os.replace(tmp.name, final)
        print(i+1, ep["split"], ep["family"], ep["length"], flush=True)


if __name__ == "__main__":
    main()
