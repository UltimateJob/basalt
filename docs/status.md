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

| component | layers validated | prefill max abs | 4-step decode max abs |
|---|---|---:|---:|
| full attention + KV decode | 3, 7 | 0.0039–0.0156 | 0 |
| GDN linear attention | 0, 4 | 0.00098–0.0078 | 0 |
| PLE n-gram | 1 | 0.00024 | 0 |
| hyper-connection + MoE | all tested layers | included above | included above |

The 4-step decode references use one persistent cache/state per layer, so this
also confirms that the KV, GDN conv/recurrent and PLE conv/history updates do
not drift over consecutive tokens.

Checkpoint audit: 2,604 tensors, 7 shards, 29.95 GiB, 40 layers
(30 GDN + 10 full attention), 256 experts/top-8, PLE 20.48B params.
All 740 required tensor patterns are present.

## Qwen4 full-model status: NOT accepted

A 40-layer C++ prefill/decode runner exists (`native/qwen4_model.cpp`). After
preserving BF16 scalar dtypes, the first 8 greedy tokens match Python exactly:

```
Python : 22296 60 828 279 1001 267 456 314 3889 ...
Basalt : 22296 60 828 279 1001 267 456 314  498 ...
```

The divergence starts at token 9. Per-step logits show why:

- layer 0 is bit-exact, layer 1 is within one BF16 ULP (max 0.0074)
- that ULP flips a few MoE router top-k choices from layer 1 onward
- at token 8 the reference top-2 margin is only 0.062, so the accumulated
  BF16 difference flips the argmax

This is a numerical tie-breaking issue, not a missing or wrong layer. Matching
beyond 8 tokens requires bit-identical arithmetic order or higher-precision
sensitive paths; both change the reference comparison contract.

Per-step references are available at `tests/qwen4/model_seq4/decode_ref.safetensors`
and can be regenerated with `tools/qwen4_decode_ref.py`.

## Performance snapshot (Qwen4, 4-token prompt, 8 decode tokens)

| metric | Basalt C++ | reference engine | Python mlx-lm |
|---|---:|---:|---:|
| prefill (warm) | 0.97 s | 55 ms | ~62 ms |
| decode | 40.5 tok/s | 140.5 tok/s | 56.8 tok/s |

### Expert gather kernel selection

The MoE gap is now traced to MLX kernel selection. With runtime compilation
disabled (`MLX_METAL_RUNTIME_COMPILE=0`):

- Python `gather_qmm` with the exact same x/weight/scale/bias/index shapes,
  dtypes, group size, bits, mode and flags succeeds, so it uses a precompiled
  `affine_gather_qmm_*` kernel.
- The native call fails with
  `Library gather_frontbfloat16_int32_int_2 is not loaded and runtime
  compilation is disabled`, so it falls back to a runtime-compiled generic
  gather that is about 8x slower.

Chain timings on 39 layers (runtime input, one eval):

| path | native | Python |
|---|---:|---:|
| hyper only | 2.45 ms | 3.8 ms |
| shared expert | 1.69 ms | 1.14 ms |
| expert gather | 31.6 ms | 3.77 ms |
| hyper + expert + shared | 35.7 ms | 8.56 ms |

Workarounds tried and rejected: fused gate/up gather, per-layer compiled
graphs, whole-graph compile, sorted indices, int32 indices, per-expert
`quantized_matmul` with GPU `take`, and dequantize + dense matmul. The next
step is to make the native path select the precompiled AOT gather kernel
instead of the JIT `gather_front` fallback. MLX 0.32.5 routes `gather_qmm`
to `gather_qmm_nax` when NAX is available, transposed and K is 64-aligned;
`mx::metal::is_nax_available()` returns true in the native process, so the
next check is a Metal capture of the actual dispatched kernel name
(`MTL_CAPTURE_ENABLED=1` is required for `start_capture`).

C++ decode profiling: graph construction ~1.2 ms/token, GPU eval ~46 ms/token.
KV caches are preallocated and updated with `slice_update`, so decode no
longer copies the whole prefix every token. Prefill is streamed in 2K-token
chunks through all 40 layers, which bounds activation memory and makes long
contexts runnable:

| context | prefill | decode |
|---|---:|---:|
| 4 | ~1.0 s | 42 tok/s |
| 8K | 3.7 s | 33 tok/s |
| 16K | 7.8 s | 23 tok/s |
| 24K | ~12 s | 25 tok/s |
| 30K | 16.3 s | 21 tok/s |
| 30K `--window 4096` | ~9 s | 35.6 tok/s |

Prefill times are the 40-layer loop after a fixed 4-token warmup, excluding
model weight loading. On 30K this is 16.3 s, comparable to the stored
reference cold TTFT of 15.3–16.8 s.

Reference measurements on the same 30K prompt (from the stored benchmark):
cold TTFT 15.3–16.8 s and decode 241–243 tok/s, versus 91.7 s / 21 tok/s
here. The gap is QSA sparse attention, a state cache and speculative
decode, not the model math itself.

Long-context prefill is still O(N^2) in full attention; QSA sparse selection
is required to approach the reference engine's TTFT. A 30K ablation shows the
layer loop splits into MoE ~58 s, attention ~12 s and the rest ~21 s, so the
next prefill target is the unsorted expert gather, not attention alone.

Prefill now runs the whole prompt as one pass, with GDN internally sub-chunked
to bound memory, per-layer evaluation, and token-expert pairs sorted globally
by expert. This removes per-chunk attention recomputation and matches Python
on the 24K needle prompt (`7419\nThe quick`) while roughly halving prefill
time. `--unsorted` keeps the old path for comparison. `--window N` is an
optional local-attention fast mode for decode; it is off by default because
it cannot recover content-selected long-range keys.

The decode expert path now selects the eight expert weight blocks with one GPU
`take` and evaluates them with a single batched `quantized_matmul` per
projection. Gate/up are fused at load. This is bit-identical to the previous
gather path on tested layers (max abs diff 0) and raised decode from 21.1 to
40.5 tok/s while keeping the first eight tokens exact.

Earlier ablation (before batching): full 21 tok/s, no MoE 82.9 tok/s, no
attention 25.4, no PLE 21.3. Native `gather_qmm` was ~8x slower than the
Python path; batching avoids that dispatch path entirely. Remaining gap to the
reference engine is still open.

A real prompt check on the batched path:

```
prompt: The capital of France is
output: Paris, and the capital of England is London. The capital of Spain is
        Madrid. The capital of Italy is Rome.
```

A 30K needle check (fact at the start, question at the end) returns the same
eight greedy tokens as the Python model (`7419\nThe quick`). This verifies
that chunked prefill, KV carry and PLE history preserve long-range recall
even though native prefill is much slower.

`--window N` switches long-context attention to a local window for a faster
decode path (30K: ~35 tok/s with a 4K window) at the cost of dropping
content-selected long-range keys; it is off by default.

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
make qwen4-model          # checks the first 8 generated tokens against decode_ref
```