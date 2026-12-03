"""Switch only the upper-block attention implementation after the verifier has run."""
from contextlib import contextmanager
from kv_packed_prefill import FIRST_UPPER

@contextmanager
def sdpa_upper(model):
    cfg=model.config
    if cfg._attn_implementation!='eager':
        raise ValueError('verifier requires the original eager lower blocks')
    upper=model.model.layers[FIRST_UPPER]
    if upper.self_attn.config is not cfg:
        raise ValueError('unexpected independent attention configuration')
    def switch(_module,_args):
        cfg._attn_implementation='sdpa'
    hook=upper.register_forward_pre_hook(switch)
    try:
        yield
    finally:
        hook.remove()
        cfg._attn_implementation='eager'
