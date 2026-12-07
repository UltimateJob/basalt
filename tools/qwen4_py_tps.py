#!/usr/bin/env python3
"""Time the Python Qwen4 model decode path for parity with the native port."""
import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path("/Users/insightos/workspace/basalt")
PR = "/Users/insightos/workspace/qwen4-local/engines/mlx-lm-pr/mlx-lm-refs-pull-2141-head"
sys.path.insert(0, PR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/insightos/workspace/qwen4-local/models/mlx-4bit")
    ap.add_argument("--input", default=str(ROOT / "tests/qwen4/model_seq4/input.safetensors"))
    ap.add_argument("--steps", type=int, default=11)
    ap.add_argument("--per-layer-eval", action="store_true")
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
    from mlx_lm.models.qwen4_exp.layers import image_positions

    model, _ = load(args.model)
    ids = mx.load(args.input)["ids"]
    cache = model.make_cache()
    t0 = time.time()
    logits = model(ids, cache=cache)
    mx.eval(logits)
    print(f"prefill {time.time()-t0:.3f}s")

    prompt_len = ids.shape[1]
    tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(tok)
    times = []
    for step in range(args.steps - 1):
        t = time.time()
        if args.per_layer_eval:
            m = model.model
            h = m.embed_tokens(tok[None])
            h = mx.tile(h, (1, 1, m.hc))
            ac = cache[m.first_attention]
            mask = create_attention_mask(h, cache=ac[0])
            conv_mask = create_ssm_mask(h, cache=cache[m.first_linear])
            positions = image_positions(None, m.position_state(cache), ac[0].offset, length=h.shape[1], block=m.block)
            layer_times = []
            for i, (layer, c) in enumerate(zip(m.layers, cache, strict=True)):
                lt = time.time()
                h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=tok[None], positions=positions)
                mx.eval(h)
                layer_times.append(time.time() - lt)
            h = m.hyper_connection_mixer(h)
            logits = model.lm_head(h) if hasattr(model, "lm_head") else m.embed_tokens.as_linear(h)
            mx.eval(logits)
            if step == 0:
                print("layer_ms", [round(x*1000, 2) for x in layer_times])
                print("sum attn-ish", round(sum(layer_times)*1000, 2))
        else:
            logits = model(tok[None], cache=cache)
            mx.eval(logits)
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(tok)
        times.append(time.time() - t)
    print("steps", [round(x, 4) for x in times])
    print(f"mean {sum(times)/len(times)*1000:.2f} ms/token  {1/(sum(times)/len(times)):.1f} tok/s")


if __name__ == "__main__":
    main()