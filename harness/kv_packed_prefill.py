"""Pack upper-layer query/MLP rows while retaining all causal key/value positions."""
import torch
from transformers import DynamicCache

import kv_executor as reference

FIRST_UPPER = 5


def prepare_reference():
    # The local CPU environment predates Transformers' named attention lookup.
    from transformers.models.qwen3 import modeling_qwen3 as qwen
    api = qwen.ALL_ATTENTION_FUNCTIONS
    if not hasattr(api, "get_interface"):
        api.get_interface = lambda name, default: api.get(name, default)
    reference.patch_qwen3()


class DonorCache:
    """Supply fresh or substituted K/V to attention and keep a normal cache for decode."""
    def __init__(self, model, length, donor, cache=None):
        self.cache = DynamicCache(config=model.config) if cache is None else cache
        self.length = length
        self.donor = donor
        self.kept = None

    def select(self, kept, reused, donor_indices):
        self.kept = kept
        self.reused = reused
        self.donor_indices = donor_indices

    def update(self, keys, values, layer, *args, **kwargs):
        if self.kept is not None and self.reused.numel():
            k0, v0 = self.donor[layer]
            def assemble(fresh, cached):
                full = fresh.new_empty((1, fresh.shape[1], self.length, fresh.shape[3]))
                full.index_copy_(2, self.kept, fresh)
                full[0].index_copy_(1, self.reused, cached.index_select(1, self.donor_indices))
                return full
            keys, values = assemble(keys, k0), assemble(values, v0)
        return self.cache.update(keys, values, layer)


@torch.inference_mode()
def packed_prefill(model, case, donor, threshold, forced=None, inspect=False, events=None, prefix_cache=None):
    """Run one target through the probe and upper blocks, returning next logits and decode cache."""
    if events:
        events["start"].record()
    kv, donor_probe = donor
    device = model.device
    token_ids = torch.tensor([case["tokens"]], device=device)
    n = token_ids.shape[1]
    positions = torch.arange(n, device=device)
    matched = torch.tensor(case["matched"], dtype=torch.long, device=device)
    prefix = 0 if prefix_cache is None else prefix_cache.get_seq_length()
    if prefix:
        assert prefix <= min(case["matched"]) and prefix <= min(case["anchors"]) and prefix < n
    fresh_positions = positions[prefix:]
    h = model.model.embed_tokens(token_ids[:, prefix:])
    rope = model.model.rotary_emb(h, fresh_positions[None])
    mask = h.new_zeros(n - prefix, n)
    mask.masked_fill_(positions[None, :] > fresh_positions[:, None], torch.finfo(h.dtype).min)
    mask = mask[None, None]
    cache = DonorCache(model, n - prefix, kv, prefix_cache)
    observed = {}
    handles = []
    if inspect:
        for i, layer in enumerate(model.model.layers):
            def record(label):
                def hook(module, args):
                    observed[label] = args[0].shape[1]
                return hook
            for name, module in (("q", layer.self_attn.q_proj), ("mlp", layer.mlp)):
                handles.append(module.register_forward_pre_hook(record(f"{i}/{name}")))
    try:
        reference.H.capture_layer = FIRST_UPPER-1 if forced is None else None
        reference.H.anchors = [a - prefix for a in case["anchors"]]
        reference.H.record = None
        scores = None
        for i, layer in enumerate(model.model.layers):
            if i == FIRST_UPPER:
                if events:
                    events["probe"].record()
                if forced is None:
                    att = reference.H.captured["att"][:, matched]
                    v = reference.H.captured["v"][:, matched]
                    heads, count = att.shape
                    grouped = att.reshape(v.shape[0], heads//v.shape[0], count).sum(1)
                    scores = ((v - donor_probe).abs().sum(-1) * grouped).sum(0) / heads
                    reusable = scores <= threshold
                else:
                    keep_mask = torch.zeros(n, device=device, dtype=torch.bool)
                    keep_mask[torch.tensor(forced, device=device, dtype=torch.long)] = True
                    reusable = ~keep_mask[matched]
                donor_indices = reusable.nonzero().flatten()
                reused = matched[donor_indices]
                keep_mask = torch.ones(n, device=device, dtype=torch.bool)
                keep_mask[reused] = False
                fresh_positions = positions[prefix:][keep_mask[prefix:]]
                if reused.numel():
                    suffix_rows = fresh_positions - prefix if prefix else fresh_positions
                    h = h.index_select(1, suffix_rows)
                    rope = tuple(z.index_select(1, suffix_rows) for z in rope)
                    mask = mask.index_select(2, suffix_rows)
                    cache.select(suffix_rows, reused - prefix if prefix else reused, donor_indices)
                reference.H.capture_layer = None
                if inspect:
                    sample = list(range(len(fresh_positions))) if n <= 8 else sorted({0, len(fresh_positions)//2, len(fresh_positions)-1})
                    reference.H.record = {FIRST_UPPER:sample}
                    reference.H.attn = {}
                if events:
                    events["selected"].record()
            h = layer(h, attention_mask=mask, position_embeddings=rope, past_key_values=cache,
                      position_ids=fresh_positions[None], use_cache=True)
            if isinstance(h, tuple):
                h = h[0]
        logits = model.lm_head(model.model.norm(h[:, -1:]))[0, 0].float()
        if inspect:
            prob = reference.H.attn[FIRST_UPPER]
            checks = {}
            logical = fresh_positions.tolist()
            for j, idx in enumerate(sample):
                q = logical[idx]
                checks[q] = {"future_max":float(prob[j, q+1:].max()) if q+1<n else 0.}
                if n <= 8:
                    checks[q]["visible_keys"] = prob[j].nonzero().flatten().tolist()
            observed["key_checks"] = checks
        if events:
            events["end"].record()
        return logits, cache.cache, fresh_positions, observed, scores
    finally:
        reference.H.capture_layer = None
        reference.H.captured = {}
        reference.H.record = None
        reference.H.attn = {}
        for handle in handles:
            handle.remove()
