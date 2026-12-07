#!/usr/bin/env python3
"""Long-context prefill/decode comparison on identical token IDs.

The prompt is a repeated token sequence, so both runtimes see exactly the same
input and attention length. It is a cache/attention stress test, not a quality
test.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step


def run_native(binary: str, model: str, prompt: list[int], gen: int, context: int) -> dict:
    proc = subprocess.run(
        [
            binary,
            "--model",
            model,
            "--tokens",
            ",".join(map(str, prompt)),
            "--max-tokens",
            str(gen),
            "--context",
            str(context),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    data["decode_tps_n1"] = (data["generated"] - 1) * 1000.0 / data["decode_ms"]
    data["total_tps"] = data["generated"] * 1000.0 / (data["prefill_ms"] + data["decode_ms"])
    data["prompt_tps"] = data["prompt_tokens"] * 1000.0 / data["prefill_ms"]
    return data


def run_baseline(model, prompt: list[int], gen: int) -> dict:
    prompt_array = mx.array(prompt)
    t0 = time.perf_counter()
    it = generate_step(prompt_array, model, max_tokens=gen)
    out = []
    t1 = None
    for i, (token, _) in enumerate(it):
        if i == 0:
            t1 = time.perf_counter()
        out.append(int(token))
    t2 = time.perf_counter()
    return {
        "generated": len(out),
        "prefill_ms": (t1 - t0) * 1000.0,
        "decode_ms": (t2 - t1) * 1000.0,
        "decode_tps_n1": (len(out) - 1) / (t2 - t1),
        "total_tps": len(out) / (t2 - t0),
        "prompt_tps": len(prompt) / (t1 - t0),
        "ids": out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/qwen2.5-0.5b-4bit")
    parser.add_argument("--native", default="build/basalt-native")
    parser.add_argument("--token-id", type=int, default=9707)
    parser.add_argument("--contexts", default="1024,4096,8192,16384,32768")
    parser.add_argument("--gen", type=int, default=16)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out", default="benchmarks/native_context.json")
    args = parser.parse_args()

    contexts = [int(x) for x in args.contexts.split(",")]
    model, _ = load(args.model)
    # Compile both paths before the first measured length.
    run_baseline(model, [args.token_id] * 32, 4)

    rows = []
    for context in contexts:
        prompt = [args.token_id] * context
        native = [run_native(args.native, args.model, prompt, args.gen, context * 2)
                  for _ in range(args.runs)]
        baseline = [run_baseline(model, prompt, args.gen) for _ in range(args.runs)]
        npre = statistics.mean(r["prefill_ms"] for r in native)
        ndec = statistics.mean(r["decode_tps_n1"] for r in native)
        bpre = statistics.mean(r["prefill_ms"] for r in baseline)
        bdec = statistics.mean(r["decode_tps_n1"] for r in baseline)
        match = 0
        for a, b in zip(native[0]["ids"], baseline[0]["ids"]):
            if a != b:
                break
            match += 1
        row = {
            "context": context,
            "generated": args.gen,
            "native_prefill_ms": npre,
            "native_decode_tps": ndec,
            "baseline_prefill_ms": bpre,
            "baseline_decode_tps": bdec,
            "matching_prefix": match,
            "native": native,
            "baseline": baseline,
        }
        rows.append(row)
        print(
            f"{context:6d}  prefill {npre:8.1f} / {bpre:8.1f} ms  "
            f"decode {ndec:7.1f} / {bdec:7.1f} tok/s  match {match}/{args.gen}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "model": args.model,
        "token_id": args.token_id,
        "gen": args.gen,
        "rows": rows,
    }, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()