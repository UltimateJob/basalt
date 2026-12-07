# Basalt status — 2026-12-07

## Shipped and verified

### Dense native baseline (`v0.1.0-baseline`)

- Config-driven Qwen2.5 dense support: 0.5B and 1.5B
- MLX affine 4-bit safetensors, packed QKV / gate-up
- Batched causal prefill, pipelined decode
- Exact 128-token output match against mlx-lm on both models
- TPS harness: `bench/native_tps.py`, `bench/native_context.py`

Measured on M5 Pro:

| model | decode (Native / mlx-lm) | prefill (Native / mlx-lm) |
|---|---:|---:|
| Qwen2.5-0.5B-4bit | 435.7 / 426.2 tok/s | 3.4 / 9.0 ms |
| Qwen2.5-1.5B-4bit | 202.4 / 205.0 tok/s | 6.5 / 16.8 ms |

Long-context probe (0.5B): 8K decode 213 vs 264 tok/s; 16K 142 vs 193.
Paged/INT8 KV is still open.

### Studio and Agent

`studio/` runs a local chat UI and workspace agent with tool calls, approvals,
sessions and metrics. The agent path currently uses adapter backends, not the
native Qwen4 runtime.

### Qwen4 layer work

Layer-level C++ implementations are numerically aligned against Python
references with real checkpoint weights:

| component | layers validated | max abs diff |
|---|---|---:|
| full attention + KV decode | 3, 7 | 0.015–0.051 |
| GDN linear attention | 0, 4 | 0.019–0.061 |
| PLE n-gram | 1 | 0.023–0.038 |
| hyper-connection + MoE | all tested layers | included above |

Checkpoint audit: 2,604 tensors, 7 shards, 29.95 GiB, 40 layers
(30 GDN + 10 full attention), 256 experts/top-8, PLE 20.48B params.
All 740 required tensor patterns are present.

## Qwen4 full-model status: NOT accepted

A 40-layer C++ prefill/decode runner exists (`native/qwen4_model.cpp`), but the
full model does not match the Python reference:

- h0 exact
- h1 max 0.0238
- h20 max 0.234
- h40 max 2.24
- layer 0 router top-k already has 1/32 mismatch
- last-token logits top5 differ

Root cause is numerical accumulation, not a missing layer. The drift is enough
to flip MoE routing. Until router indices match, no quality or "better than
reference" claim is valid.

## Performance snapshot (Qwen4, 4-token prompt, 8 decode tokens)

| metric | Basalt C++ | reference engine | Python mlx-lm |
|---|---:|---:|---:|
| prefill (warm) | 0.97 s | 55 ms | ~62 ms |
| decode | 21.1 tok/s | 140.5 tok/s | 56.8 tok/s |

C++ decode profiling: graph construction ~1.2 ms/token, GPU eval ~46 ms/token.
The bottleneck is GPU kernels/ops. Reference engine uses its own kernels,
INT8 KV and DFlash2.

## Goal audit

| requirement | state |
|---|---|
| native dense engine baseline | done |
| Qwen4 all layers implemented | done at layer level |
| Qwen4 full model numerically correct | **not done** |
| Qwen4 TPS better than reference | **not done** (21.1 vs 140.5) |
| MXT / Strata comparison | not done |
| long-context QSA / DFlash2 | not done |

The objective is therefore **not complete**.

## Next concrete steps

1. Fix layer 0 hyper/router mismatch; then align router indices through layer 39.
2. Profile and reduce Qwen4 GPU eval time: fused hyper/GDN/MoE, prepacked weights.
3. Add async/pipelined decode, KV INT8/paged KV.
4. Add QSA selection and DFlash2 draft/speculative decode.
5. Only then run a formal quality + TPS comparison against the reference engine,
   MXT and Strata on identical weights, prompts and context.

## Reproduce

```bash
make
make native
make bench-native
make bench-native-1.5b
make bench-context
make qwen4-bundle
make qwen4-layer
make qwen4-gdn
make qwen4-model          # currently exits non-zero: logits not aligned
```