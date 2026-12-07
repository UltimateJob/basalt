#!/usr/bin/env python3
"""Extract one Qwen4 decoder layer and a reference forward for native tests.

Usage:
  python tools/qwen4_layer_bundle.py --layer 3 --out tests/qwen4/layer3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT = Path("/Users/insightos/workspace/qwen4-local")
MLX_LM = ROOT / "engines/mlx-lm-pr/mlx-lm-refs-pull-2141-head"
sys.path.insert(0, str(MLX_LM))

from mlx_lm.models.qwen4_exp.config import ModelArgs  # noqa: E402
from mlx_lm.models.qwen4_exp.layers import DecoderLayer  # noqa: E402
from mlx_lm.layers.attention import create_attention_mask  # noqa: E402
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/mlx-4bit"))
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--length", type=int, default=1)
    ap.add_argument("--dequantize", action="store_true")
    ap.add_argument("--decode-steps", type=int, default=1)
    ap.add_argument("--quantized-ple", action="store_true")
    ap.add_argument("--out", default="tests/qwen4/layer3")
    args = ap.parse_args()
    model_dir = Path(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    config = json.loads((model_dir / "config.json").read_text())
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    prefix = f"model.layers.{args.layer}."
    wanted = {k: v for k, v in weight_map.items() if k.startswith(prefix)}
    shards = sorted(set(wanted.values()))

    raw = {}
    for shard in shards:
        shard_weights = mx.load(str(model_dir / shard))
        for key, value in shard_weights.items():
            if key.startswith(prefix):
                raw[key[len(prefix):]] = value
        del shard_weights
        mx.clear_cache()

    group = config.get("quantization", {}).get("group_size", 64)
    bits = config.get("quantization", {}).get("bits", 4)
    layer_weights = {}
    if args.dequantize or args.quantized_ple:
        for key, value in raw.items():
            if key.endswith(".scales") or key.endswith(".biases"):
                continue
            if args.quantized_ple and "ple_embedding.ngram_embedding." in key:
                layer_weights[key] = value
                layer_weights[key[:-7] + ".scales"] = raw[key[:-7] + ".scales"]
                layer_weights[key[:-7] + ".biases"] = raw[key[:-7] + ".biases"]
                continue
            scales = raw.get(key[:-7] + ".scales")
            biases = raw.get(key[:-7] + ".biases")
            if scales is not None and biases is not None:
                value = mx.dequantize(
                    value, scales, biases,
                    group_size=group, bits=bits, mode="affine", dtype=mx.bfloat16,
                )
            layer_weights[key] = value
    else:
        layer_weights = raw
    del raw
    mx.clear_cache()

    mx.save_safetensors(str(out / "weights.safetensors"), layer_weights)

    qwen_args = ModelArgs.from_dict(config)
    layer = DecoderLayer(qwen_args.text, layer_idx=args.layer)
    if args.quantized_ple:
        nn.quantize(
            layer,
            group_size=group,
            bits=bits,
            class_predicate=lambda path, module: "ple_embedding.ngram_embedding." in path
            and hasattr(module, "to_quantized"),
        )
    elif not args.dequantize:
        nn.quantize(
            layer,
            group_size=group,
            bits=bits,
            class_predicate=lambda path, module: hasattr(module, "to_quantized")
            and not path.endswith("mlp.gate"),
        )
    layer.load_weights(list(layer_weights.items()))
    layer.eval()

    mx.random.seed(1234)
    hidden = mx.random.normal(
        (1, args.length, qwen_args.text.hidden_size * qwen_args.text.hc_count)
    ).astype(mx.bfloat16)
    ids = mx.array([[1000 + i for i in range(args.length)]], dtype=mx.int32)
    mask = create_attention_mask(hidden, cache=None)
    result = layer(hidden, mask=mask, conv_mask=None, cache=None, ids=ids, positions=None)
    mx.eval(result)
    mx.save_safetensors(
        str(out / "input.safetensors"),
        {"hidden": hidden, "ids": ids},
    )
    mx.save_safetensors(str(out / "expected.safetensors"), {"hidden": result})

    if qwen_args.text.layer_types[args.layer] == "full_attention":
        caches = CacheList(KVCache(), KVCache())
    else:
        caches = ArraysCache(4 if getattr(layer, "ple", None) is not None else 2)
    prefilled = layer(hidden, mask=mask, conv_mask=None, cache=caches, ids=ids, positions=None)
    mx.eval(prefilled)
    decoded = None
    decode_absmax = []
    for step in range(args.decode_steps):
        decode_hidden = mx.random.normal(
            (1, 1, qwen_args.text.hidden_size * qwen_args.text.hc_count)
        ).astype(mx.bfloat16)
        decode_ids = mx.array([[1000 + args.length + step]], dtype=mx.int32)
        decoded = layer(
            decode_hidden, mask=None, conv_mask=None, cache=caches,
            ids=decode_ids, positions=None,
        )
        mx.eval(decoded)
        decode_absmax.append(float(mx.abs(decoded.astype(mx.float32)).max()))
        suffix = "" if args.decode_steps == 1 else f"_{step}"
        mx.save_safetensors(
            str(out / f"decode_input{suffix}.safetensors"),
            {"hidden": decode_hidden, "ids": decode_ids},
        )
        mx.save_safetensors(
            str(out / f"decode_expected{suffix}.safetensors"), {"hidden": decoded})
    (out / "meta.json").write_text(json.dumps({
        "layer": args.layer,
        "layer_type": qwen_args.text.layer_types[args.layer],
        "hidden": qwen_args.text.hidden_size,
        "hc": qwen_args.text.hc_count,
        "weights": len(layer_weights),
        "length": args.length,
        "mask": str(mask),
        "decode_steps": args.decode_steps,
        "shards": shards,
        "expected_shape": list(result.shape),
        "expected_mean": float(result.astype(mx.float32).mean()),
        "expected_absmax": float(mx.abs(result.astype(mx.float32)).max()),
        "decode_absmax": decode_absmax,
    }, indent=2))
    print((out / "meta.json").read_text())


if __name__ == "__main__":
    main()
