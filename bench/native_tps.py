#!/usr/bin/env python3
"""Compare Basalt Native against mlx-lm on the same weights and token IDs.

Usage:
  engines/mlx-venv/bin/python bench/native_tps.py \
      --model models/qwen2.5-0.5b-4bit --native build/basalt-native --runs 3
"""
from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from transformers import AutoTokenizer


def run_native(binary: str, model: str, ids: list[int], max_tokens: int, extra: str = "") -> dict:
    proc = subprocess.run(
        [binary, "--model", model, "--tokens", ",".join(map(str, ids)), "--max-tokens", str(max_tokens),
         *shlex.split(extra)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    n = data["generated"]
    data["decode_tps_n1"] = (n - 1) * 1000.0 / data["decode_ms"]
    data["total_tps"] = n * 1000.0 / (data["prefill_ms"] + data["decode_ms"])
    data["prompt_tps"] = data["prompt_tokens"] * 1000.0 / data["prefill_ms"]
    return data


def run_baseline(model, ids: list[int], max_tokens: int) -> dict:
    prompt = mx.array(ids)

    def once(n: int):
        t0 = time.perf_counter()
        gen = generate_step(prompt, model, max_tokens=n)
        out = []
        t1 = None
        for i, (token, _) in enumerate(gen):
            if i == 0:
                t1 = time.perf_counter()
            out.append(int(token))
        return out, t0, t1, time.perf_counter()

    once(4)
    out, t0, t1, t2 = once(max_tokens)
    prompt_tokens = len(ids)
    return {
        "ids": out,
        "generated": len(out),
        "prefill_ms": (t1 - t0) * 1000.0,
        "decode_ms": (t2 - t1) * 1000.0,
        "decode_tps_n1": (len(out) - 1) / (t2 - t1),
        "total_tps": len(out) / (t2 - t0),
        "prompt_tps": prompt_tokens / (t1 - t0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/qwen2.5-0.5b-4bit")
    parser.add_argument("--native", default="build/basalt-native")
    parser.add_argument("--native-args", default="")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default="benchmarks/native_tps.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    print("prompt ids:", ids)

    baseline_model, _ = load(args.model)
    baselines = [run_baseline(baseline_model, ids, args.max_tokens) for _ in range(args.runs)]
    natives = [run_native(args.native, args.model, ids, args.max_tokens, args.native_args) for _ in range(args.runs)]

    def avg(rows, key):
        return statistics.mean(row[key] for row in rows)

    result = {
        "model": args.model,
        "prompt": args.prompt,
        "prompt_tokens": len(ids),
        "max_tokens": args.max_tokens,
        "native": {
            "runs": natives,
            "decode_tps_n1": avg(natives, "decode_tps_n1"),
            "total_tps": avg(natives, "total_tps"),
            "prompt_tps": avg(natives, "prompt_tps"),
            "prefill_ms": avg(natives, "prefill_ms"),
        },
        "baseline": {
            "runs": baselines,
            "decode_tps_n1": avg(baselines, "decode_tps_n1"),
            "total_tps": avg(baselines, "total_tps"),
            "prompt_tps": avg(baselines, "prompt_tps"),
            "prefill_ms": avg(baselines, "prefill_ms"),
        },
    }
    native_ids = natives[0]["ids"]
    base_ids = baselines[0]["ids"]
    same = 0
    for a, b in zip(native_ids, base_ids):
        if a != b:
            break
        same += 1
    result["matching_prefix_tokens"] = same

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({
        "native": {k: round(v, 2) if isinstance(v, float) else v for k, v in result["native"].items() if k != "runs"},
        "baseline": {k: round(v, 2) if isinstance(v, float) else v for k, v in result["baseline"].items() if k != "runs"},
        "matching_prefix_tokens": same,
        "out": args.out,
    }, indent=2))


if __name__ == "__main__":
    main()