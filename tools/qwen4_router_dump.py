#!/usr/bin/env python3
"""Dump per-layer MoE router top-k and inputs for a Qwen4 prompt."""
import sys
from pathlib import Path
sys.path.insert(0, "/Users/insightos/workspace/qwen4-local/engines/mlx-lm-pr/mlx-lm-refs-pull-2141-head")
import mlx.core as mx
from mlx_lm import load
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.qwen4_exp.layers import image_positions

root = "/Users/insightos/workspace/qwen4-local/models/mlx-4bit"
out = Path("tests/qwen4/model_seq4")
model, tok = load(root)
m = model.model
ids = mx.array([[1000, 1001, 1002, 1003]], dtype=mx.int32)
h = m.embed_tokens(ids)
h = mx.tile(h, (1, 1, m.hc))
caches = model.make_cache()
ac = caches[m.first_attention]
mask = create_attention_mask(h, cache=ac[0] if ac is not None else None)
conv_mask = create_ssm_mask(h, cache=caches[m.first_linear])
positions = image_positions(None, m.position_state(caches), ac[0].offset if ac is not None else 0, length=h.shape[1], block=m.block)

routers = []
inputs = []
for i, layer in enumerate(m.layers):
    if layer.ple is not None:
        h = h + layer.ple(h, ids, caches[i], mask=conv_mask)
    x, inject = layer.attn_hyper_connection(h)
    if layer.layer_type == "linear_attention":
        x = layer.linear_attn(x, conv_mask, caches[i])
    else:
        x = layer.self_attn(x, mask, caches[i], positions)
    h = h + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)
    x, inject = layer.mlp_hyper_connection(h)
    logits = layer.mlp.gate(x.astype(mx.float32))
    idx = mx.argpartition(-logits, layer.mlp.top_k - 1, axis=-1)[..., : layer.mlp.top_k]
    mx.eval(idx, x)
    routers.append(idx.reshape(-1).astype(mx.int32))
    inputs.append(x)
    h = h + (layer.mlp(x)[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)
    mx.eval(h)
    print(i, flush=True)

mx.save_safetensors(str(out / "router_idx.safetensors"), {"idx": mx.stack(routers)})
mx.save_safetensors(str(out / "mlp_input.safetensors"), {"x": mx.stack(inputs)})
print("saved", len(routers))
