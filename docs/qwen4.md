# Qwen4-35B-A3B port plan

This is the next model family after the dense baseline. The checkpoint audit is
in `benchmarks/qwen4_audit.json`.

## Checkpoint facts

- 40 layers: **30 linear-attention (gated delta net) + 10 full attention**
  (layers 3, 7, 11, ..., 39)
- hidden 2048, 16 query heads, 2 KV heads, head_dim 256
- MoE: 256 experts, top-8, expert intermediate 512, shared expert 512
- PLE on layer 2: 16 n-gram tables, 160,003,086 rows, 20.48B params (~9.5 GiB at 4-bit)
- 2,604 tensors, 7 shards, 29.95 GiB total, 4-bit affine group 64
- Hyper-connections: 4 streams of hidden 2048 (8192-wide) on both attention and MLP
- QSA indexer on full-attention layers; DFlash2 draft is a separate model

All 740 pattern-required tensors are present; the audit reports no missing
patterns. The checkpoint is MLX quantized safetensors: U32 packed weights with
BF16 scales/biases.

## Layer recipe

A decoder layer is not a plain residual transformer:

1. optional PLE injection (layer 2): n-gram embedding -> key/value projections ->
   gated mix -> short conv -> add to the 4-stream hyper state
2. attention hyper-connection: RMSNorm over 8192, low-rank down/up mix,
   combine 4 streams into one, produce per-stream inject gates
3. attention: full attention (QSA indexer + KV cache) or GDN linear attention
   (conv state + recurrent state)
4. inject attention output back into all 4 streams
5. MLP hyper-connection -> MoE (router + top-8 switch GLU + shared expert)
6. inject MLP output back into all 4 streams

The model has no final norm; the final hyper-connection mixer combines the 4
streams.

## Port stages

### Stage 1: spec + loader (audit + layer bundle done)

- Audit tool: done (`tools/qwen4_audit.py`)
- Layer bundle extractor/reference: `tools/qwen4_layer_bundle.py`
- Next: C++ sharded safetensors loader with lazy per-shard `mx::load_safetensors`
- Manifest: layer type, tensor name, shard, dtype, shape; no 32 GiB preload

### Stage 2: full-attention layer + MoE + hyper-connection (single-token pass done)

- `q_proj` outputs query and gate (2 x 16 x 256)
- q/k RMSNorm; partial RoPE; KV cache (2 heads, 256 dim)
- output gate = sigmoid(gate)
- MoE: router logits -> top-8 -> softmax -> per-expert matmul (gather_qmm later);
  shared expert + sigmoid gate
- hyper-connection low-rank mix and inject
- Verification: Python layer 3 reference (dequantized weights, fixed input) vs
  C++ layer:
  - 1 token: **max_abs_diff 0.0163, mean_abs_diff 0.00189**
  - 8 tokens + causal mask + partial RoPE: **max_abs_diff 0.0507,
    mean_abs_diff 0.00302**
  - KV-cache decode (8 prefill + 1 decode): **max_abs_diff 0.0154,
    mean_abs_diff 0.00176**
  - BF16 output absmax 4.34; the prefill error is accumulated BF16 noise,
    not a shape/mask/RoPE failure. Test: `make qwen4-layer`.
- Layer 7 (same architecture, different weights) also passes.
- **Scalar dtype fix**: float32 scalar division/multiplication promoted BF16
  tensors to float32. Using dtype-matched scalars fixed it:
  - hyper normed/down/low/w/up/mixed/inject: **0**
  - GDN output: **0**
  - layer 0 decode: max 0.0078, mean 1.6e-5
  - layer 4 / PLE: max 0.0078
  - full attention layer 3/7: max 0.0078–0.0156
- C++ full model now matches the first **8 greedy tokens** exactly; divergence
  starts at token 9, from multi-step cache accumulation.

Remaining in Stage 2: QSA/long context, quantized-weight path, and the remaining
full-attention layers (11/15/.../39).

### Stage 3: GDN linear attention (layer 0 and 4 validated)

- in_proj_qkv / z / b / a, depthwise conv1d (kernel 4), q/k normalization
- `fast::gated_delta_update` with conv state and recurrent state
- gated RMSNorm + out_proj
- Verification against Python prefill/decode:
  - layer 0: prefill max 0.0192 / mean 0.0016; decode max 0.0214 / mean 0.0032
  - layer 4: prefill max 0.0351 / mean 0.0024; decode max 0.0607 / mean 0.0105
- The GDN path is BF16; decode recurrent state is float32 and accumulates
  slightly more error than the full-attention KV path. Test: `make qwen4-gdn`.

### Stage 4: PLE + n-gram table (layer 2 validated)

- 16 prime-sized embedding tables, 128-dim per head
- hash multipliers from vocab/ngram/seed; n-gram token shifting with EOS
- key/value projections, gated mixing, short conv, cache
- Verification against Python layer 1 prefill/decode (4-bit tables, row
  dequantize):
  - prefill: max 0.0379 / mean 0.00213
  - decode: max 0.0226 / mean 0.00208
- Test: `make qwen4-gdn` with `tests/qwen4/layer1_seq8`.

Remaining: QSA selection for long context, quantized linear path for the whole
checkpoint, and assembly of all 40 layers.

### Stage 5: assemble and verify (40 layers execute; not aligned yet)

- loader: 7 shards, 30GB, per-layer quantized weights; 4-token prefill
- all 40 layers + final hyper mixer + lm_head execute
- layer-boundary states vs Python:
  - h0 exact
  - h1 max 0.0238 / mean 0.00042
  - h10 max 0.0634 / mean 0.00473
  - h20 max 0.234 / mean 0.0120
  - h30 max 0.688 / mean 0.0356
  - h40 max 2.24 / mean 0.113
  - last-token logits top5 differ; top1 C++ 23352 vs Python 227213
- This is **not** an accepted model forward yet. The per-layer BF16/MoE
  numerical path accumulates until expert routing flips.
- Router diagnosis: layer 0 already has 1/32 top-k mismatches; MoE input
  max difference 0.019. Layer 0 hyper-connection `normed` and `down` are
  exact; `silu/sigmoid` on BF16 differ by 1–2 ULP, and that is enough to
  flip near-tied experts.
- C++/Python both run MLX on GPU, but the elementwise activation path still
  rounds differently (Python `nn.silu` / `mx.sigmoid` vs C++ ops). This is
  the current blocker, not a missing layer.
- Next: choose a single precision policy (match Python's activation kernels
  exactly, or run the correctness reference in float32) before performance work.
- Runner: `make qwen4-model` (prints final error and exit status);
  `./build/qwen4-model tests/qwen4/model_seq4 --debug` enables per-layer
  states/router comparisons.
- Performance note: the default path defers evaluation to the end of the 40
  layers; the debug path evaluates every layer. 4-token prefill: **1.5–2.1s**
  default vs 4.87s debug.
- Device/materialization: evaluating all 30GB of weights after load moved decode
  from 3.8 to 12.7 tok/s; removing compiled activations moved it back to 10.8.
  Setting the Metal wired limit to the recommended 55.66GB moved decode to
  **21.0 tok/s**. Python mlx-lm on the same 4-token prompt/8 tokens: **56.8 tok/s**.
- Reference engine, same Qwen4 4-bit weights, short prompt (35 prompt tokens):
  **TTFT 55 ms, decode 140.5 tok/s** (warm, int8 KV, DFlash2). This is the
  current target: our C++ is ~30x slower at prefill and ~6.7x slower at decode.
  The 4-token prefill is 1.63s cold; adding a warmup prefill before timing
  reduces the measured 40-layer prefill to **0.97s**, still ~18x the reference
  55ms. Per-token decode is ~47ms.
- Decode profiling: graph construction 8.2ms total for 7 tokens (~1.2ms/token);
  GPU eval 329ms (~47ms/token). The bottleneck is GPU kernels/ops, not Python
  or graph construction.
- Numerics are still not aligned; these timings are runtime data points, not a
  valid model-quality claim. The next performance work is pipeline/async decode,
  fused hyper/GDN/MoE, and expert/PLE residency.

### Stage 6: performance

- QSA selection for long context; dense fallback below the budget
- KV INT8 / paged KV after correctness
- MoE gather_qmm, expert residency/streaming
- hyper-connection fusion
- PLE row cache and optional SSD streaming
- target: match reference TTFT/TPS first, then improve multi-session throughput

## Non-negotiables

- Same tokenizer/chat template and token IDs as the reference harness
- Layer-boundary numerical comparison, not only final text
- No performance claim before logits/token parity on a fixed prompt
- No 35B TPS claim on a different prompt, context, or quantization
