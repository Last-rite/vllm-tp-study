"""SDPA prefill with a verifier observing only the requested anchor rows."""
from contextlib import contextmanager

import torch
from transformers.models.qwen3 import modeling_qwen3 as qwen

import kv_executor as reference


def verifier_anchor_weights(module, query, key, mask, anchors, scale):
    """Eager-equivalent causal weights for a subset of logical queries. Inputs use BHND layout."""
    grouped_key = qwen.repeat_kv(key, module.num_key_value_groups)
    logits = torch.matmul(query.index_select(2, anchors), grouped_key.transpose(2, 3)) * scale
    logits = logits + mask.index_select(2, anchors)[..., :key.shape[2]]
    return logits.softmax(dim=-1, dtype=torch.float32).to(query.dtype)


@contextmanager
def anchor_attention(model):
    registry = qwen.ALL_ATTENTION_FUNCTIONS
    original = model.config._attn_implementation
    sdpa = registry['sdpa']
    key = 'kv_anchor_sdpa_prefill'
    assert key not in registry and original == 'eager'

    def forward(module, query, keys, values, attention_mask, dropout=0.0, scaling=None, **kw):
        # Only used in one unpadded prefill with no previous cache or sliding window.
        assert not kw.get('sliding_window') and dropout == 0 and query.shape[0] == 1
        assert attention_mask.shape[-2:] == (query.shape[2], keys.shape[2])
        if reference.H.capture_layer == module.layer_idx:
            assert query.shape[2] == keys.shape[2]
            anchors = torch.as_tensor(reference.H.anchors, dtype=torch.long, device=query.device)
            att = verifier_anchor_weights(module, query, keys, attention_mask, anchors, scaling)
            reference.H.captured = dict(v=values[0].float(), att=att[0].float().mean(1))
        dense = query.shape[2] == keys.shape[2]
        return sdpa(module, query, keys, values, None if dense else attention_mask,
                    dropout=dropout, scaling=scaling, is_causal=dense)

    registry[key] = forward
    try:
        model.config._attn_implementation = key
        yield
    finally:
        model.config._attn_implementation = original
        del registry[key]
