#!/usr/bin/env python3
"""Greedy decode reference with per-step logits for the Qwen4 port."""
import argparse
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("/Users/insightos/workspace/qwen4-local/models/mlx-4bit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--input", default=str(ROOT / "tests/qwen4/model_seq4/input.safetensors"))
    ap.add_argument("--out", default=str(ROOT / "tests/qwen4/model_seq4/decode_ref.safetensors"))
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--pr", default="/Users/insightos/workspace/qwen4-local/engines/mlx-lm-pr/mlx-lm-refs-pull-2141-head")
    args = ap.parse_args()
    if args.pr not in sys.path:
        sys.path.insert(0, args.pr)

    from mlx_lm import load
    from mlx_lm.generate import generate_step

    model, _ = load(args.model)
    ids = mx.load(args.input)["ids"].reshape(-1)
    mx.eval(ids)

    captured = []

    def capture(tokens, logits):
        captured.append((mx.array(logits, dtype=mx.float32), mx.array(tokens)))
        mx.eval(captured[-1])
        return logits

    step = generate_step(ids, model, max_tokens=args.steps,
                         logits_processors=[capture],
                         prompt_cache=model.make_cache())
    tokens = []
    for token, _ in step:
        tokens.append(int(token))
        if len(captured) >= args.steps:
            break

    logits = [c[0] for c in captured]
    out = {"logits": mx.stack(logits).reshape(len(logits), -1),
           "tokens": mx.array(tokens, dtype=mx.int32)}
    mx.save_safetensors(args.out, out)
    print("tokens", tokens)
    print("wrote", args.out, "steps", len(logits))


if __name__ == "__main__":
    main()