#!/usr/bin/env python3
"""Audit a Qwen4 checkpoint before porting it into the C++ runtime.

Reads config.json, the safetensors index, and shard headers only; it does not
load the 35B weights into memory.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path


def next_prime(value: int) -> int:
    def is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        for d in range(3, int(math.isqrt(n)) + 1, 2):
            if n % d == 0:
                return False
        return True

    n = value + 1
    while not is_prime(n):
        n += 1
    return n


def nth_prime_after(start: int, count: int) -> int:
    n = start
    for _ in range(count):
        n = next_prime(n)
    return n


def read_header(path: Path) -> dict:
    with path.open("rb") as fh:
        size = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(size))


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else
                "/Users/insightos/workspace/qwen4-local/models/mlx-4bit")
    config = json.loads((root / "config.json").read_text())
    text = config["text_config"]
    quant = config.get("quantization") or text.get("quantization") or {}
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    layers = text["num_hidden_layers"]
    layer_types = text.get("layer_types") or [
        "full_attention" if (i + 1) % text.get("full_attention_interval", 4) == 0
        else "linear_attention" for i in range(layers)
    ]
    full = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    linear = [i for i, t in enumerate(layer_types) if t == "linear_attention"]

    shards = sorted(set(weight_map.values()))
    total_bytes = 0
    dtypes = Counter()
    for shard in shards:
        header = read_header(root / shard)
        total_bytes += (root / shard).stat().st_size
        for key, info in header.items():
            if key == "__metadata__":
                continue
            dtypes[info["dtype"]] += 1

    # Required tensor patterns, independent of layer index.
    required = []
    for i in range(layers):
        p = f"model.layers.{i}"
        if layer_types[i] == "full_attention":
            required += [
                f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.o_proj.weight",
                f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.k_norm.weight",
                f"{p}.self_attn.indexer.index_qk_proj.weight",
            ]
        else:
            required += [
                f"{p}.linear_attn.in_proj_qkv.weight", f"{p}.linear_attn.in_proj_z.weight",
                f"{p}.linear_attn.in_proj_b.weight", f"{p}.linear_attn.in_proj_a.weight",
                f"{p}.linear_attn.conv1d.weight", f"{p}.linear_attn.out_proj.weight",
                f"{p}.linear_attn.norm.weight", f"{p}.linear_attn.A_log",
                f"{p}.linear_attn.dt_bias",
            ]
        required += [
            f"{p}.mlp.gate.weight", f"{p}.mlp.switch_mlp.gate_proj.weight",
            f"{p}.mlp.switch_mlp.up_proj.weight", f"{p}.mlp.switch_mlp.down_proj.weight",
            f"{p}.mlp.shared_expert.gate_proj.weight",
            f"{p}.mlp.shared_expert.up_proj.weight",
            f"{p}.mlp.shared_expert.down_proj.weight",
            f"{p}.mlp.shared_expert_gate.weight",
            f"{p}.attn_hyper_connection.hc_norm.weight",
            f"{p}.mlp_hyper_connection.hc_norm.weight",
        ]

    missing = [k for k in required if k not in weight_map]

    ngram_heads = (text["ngram_size"] - 1) * text["heads_per_ngram"]
    head_dim = text["ple_embed_dim"] // ngram_heads
    rows = sum(
        nth_prime_after(text["ngram_vocab_size_base"] - 1, g + 1)
        for g in range(ngram_heads)
    )
    ple_params = rows * head_dim

    report = {
        "checkpoint": str(root),
        "tensors": len(weight_map),
        "shards": len(shards),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / 2**30, 2),
        "dtypes": dict(dtypes),
        "quantization": quant,
        "layers": layers,
        "full_attention_layers": full,
        "linear_attention_layers": linear,
        "hidden_size": text["hidden_size"],
        "attention_heads": text["num_attention_heads"],
        "kv_heads": text["num_key_value_heads"],
        "head_dim": text["head_dim"],
        "experts": text["num_experts"],
        "experts_per_tok": text["num_experts_per_tok"],
        "moe_intermediate": text["moe_intermediate_size"],
        "shared_expert_intermediate": text["shared_expert_intermediate_size"],
        "ple_layers": text.get("ple_layer_ids"),
        "ple_ngram_heads": ngram_heads,
        "ple_head_dim": head_dim,
        "ple_rows": rows,
        "ple_params": ple_params,
        "ple_4bit_gib": round(ple_params * 0.5 / 2**30, 2),
        "required_tensors": len(required),
        "missing_tensors": missing,
    }
    print(json.dumps(report, indent=2))
    if missing:
        raise SystemExit(f"{len(missing)} required tensors are missing")


if __name__ == "__main__":
    main()
