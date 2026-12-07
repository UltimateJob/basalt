# Basalt Native — Architecture and Optimization Plan

Basalt 的目标不是再包一层 Python 服务，而是做一个 **Apple Silicon 原生的推理运行时**：
控制面、模型图、缓存、调度、内核全部可替换、可观测、可压测。

v0.1 先完成了一个最小但真实的 native 闭环：C++ 运行时 + MLX Metal 后端，
在 Qwen2.5-0.5B 4-bit 上跑 greedy decode，并与同权重的 mlx-lm 做同 token 对比。

## 1. v0.1 measured baseline

Hardware: M5 Pro / 64 GB. Model: Qwen2.5-0.5B-Instruct-4bit.
Prompt: `The capital of France is` (5 tokens), 128 generated tokens, greedy.

| metric | Basalt Native | mlx-lm | delta |
|---|---:|---:|---:|
| decode TPS | **435.7** | 426.2 | **+2.2%** |
| total TPS (incl. prefill) | **434.1** | 416.9 | **+4.1%** |
| prefill | **3.4 ms** | 9.0 ms | **2.7x faster** |
| prompt TPS | **1494.5** | 575.6 | **2.6x** |
| 128-token sequence | identical | identical | 128/128 |

A second dense model, Qwen2.5-1.5B-4bit (same harness, 128 tokens):

| metric | Basalt Native | mlx-lm | delta |
|---|---:|---:|---:|
| decode TPS | 202.4 | 205.0 | -1.3% |
| total TPS | **202.0** | 201.2 | **+0.4%** |
| prefill | **6.5 ms** | 16.8 ms | **2.6x** |
| prompt TPS | **793.5** | 298.0 | **2.66x** |
| 128-token sequence | identical | identical | 128/128 |

BF16 0.5B: 197.8 tok/s native vs 200.8 tok/s mlx-lm.
The 4-bit path is 2.2x faster than our BF16 path; quantization is the dominant TPS lever.
Model dimensions are passed as CLI flags today; a config loader is the next step.

This is a small dense model. It validates the runtime shape, not the 35B MoE path yet.

## 2. Where the reference runtime is still ahead

Based on its public runtime surface and observed memory/planning behavior, the main gaps are:

1. **Custom kernels and weight layouts**
   - fused QKV / gate-up, quantized GEMV/GEMM, MoE grouped GEMM
   - paged attention, linear-attention/GDN kernels, QSA/block-sparse attention
   - native weight images instead of per-token graph dispatch

2. **MoE and long-context machinery**
   - expert residency and SSD streaming
   - PLE/n-gram table streaming with row cache
   - KV INT8, state cache, SSD prefix/state cache

3. **Scheduler**
   - continuous batching, chunked prefill, decode lanes
   - request-level fairness, memory admission, preemption

4. **Speculative decoding**
   - draft model + tree verification, adaptive draft length

5. **General model loading**
   - MLX/GGUF/ModelOpt, vision towers, chat/tool templates

6. **Hardware specialization**
   - ANE prefill, M5 int8 activation paths, thermal-aware clocking

Basalt v0.1 intentionally starts below that ceiling: we use MLX's Metal kernels as a
replaceable backend, and win where the runtime layer matters (prefill batching,
pipelined decode, C++ control, observability). Custom kernels are the next layer.

## 3. Target architecture

```
┌──────────────────────────────────────────────────────────────┐
│ CLI · OpenAI-compatible API · Studio · Agent tools           │
├──────────────────────────────────────────────────────────────┤
│ Scheduler: continuous batch · chunked prefill · preemption    │
│            prefix router · priority · admission              │
├──────────────────────────────────────────────────────────────┤
│ Model graph: model spec · ops · graph capture · fusion        │
│              dense / MoE / linear attention / multimodal      │
├──────────────────────────────────────────────────────────────┤
│ Cache: KV pages · INT8 KV · state cache · prefix cache        │
│        SSD spill · snapshots                                 │
├──────────────────────────────────────────────────────────────┤
│ Kernels: RMSNorm+res · QKV · RoPE+append · paged attention   │
│          SwiGLU · MoE top-k/grouped GEMM · LM head           │
│          quantized 4/6/8-bit GEMV/GEMM                       │
├──────────────────────────────────────────────────────────────┤
│ Weight store: BF16/F16 · affine/K-quant · prepacked layouts  │
│               expert store · PLE/n-gram store                │
├──────────────────────────────────────────────────────────────┤
│ Metal runtime · unified memory · residency sets · heaps      │
└──────────────────────────────────────────────────────────────┘
```

### 3.1 Model spec / graph

- `ModelSpec`: config-driven dims, attention type per layer, MoE routing, vocab,
  rope, norm, quantization, vision.
- `Op` graph: shape-specialized and fused at load time; no Python in the hot path.
- Families: dense GQA, MoE, linear attention, sliding window, multimodal.
- v0.1 is a hand-written dense Qwen2 graph whose dimensions come from
  `config.json`; 0.5B and 1.5B are verified. v0.2 moves it to a generic
  spec interpreter.

### 3.2 Weight store and quantization

- Formats: BF16/F16, MLX affine 4/6/8-bit, GGUF K-quant, ModelOpt FP8/INT4.
- Prepack at load:
  - fuse Q/K/V and gate/up into one matrix
  - transpose into the layout the GEMV kernel wants
  - align row groups to 64/128 and page boundaries
  - keep norm/router in higher precision
- Separate "compute copy" and "storage copy"; mmap weights where possible.
- For 35B: expert weights resident/streamed; PLE table streamed with a row cache.

### 3.3 Kernel plan

Priority order by measured/expected impact:

1. quantized GEMV/GEMM (already the dominant cost)
2. fused RMSNorm + residual
3. fused RoPE + KV append
4. paged decode attention (GQA/MQA)
5. SwiGLU activation fusion
6. MoE top-k + grouped GEMM
7. LM head + sampling
8. linear-attention / GDN kernels
9. chunked prefill GEMM

Start with MLX kernels; replace one op at a time, keeping the same graph and tests.

### 3.4 Cache and memory

- KV pages: fixed-size blocks, copy-on-write, eviction by request priority.
- KV INT8 with per-token/head scales; keep first/last tokens higher precision.
- State cache: recurrent/linear-attention states keyed by prefix hash.
- Prefix cache: token-prefix -> KV pages, shared across agents/sessions.
- Memory planner: weights, experts, PLE, KV, scratch, UI budget; target <1 GB headroom.
- SSD spill for cold KV and expert/PLE pages; track per-token bytes.

### 3.5 Scheduler

- Continuous batching: prefill and decode in the same step budget.
- Chunked prefill: long prompts split into fixed token chunks; decode priority.
- Multi-agent fairness: per-session token budgets, tool-call stalls do not hold a slot.
- Prefix-aware routing: same system prompt/tools reuse KV/state.
- Admission control: reject/queue before memory pressure turns into swap.

### 3.6 Speculative decoding

- Draft model or DFlash2/MTP head; tree attention verification.
- Adaptive draft length from recent acceptance rate and thermal state.
- Cache draft states; fall back to plain decode on low acceptance.

### 3.7 Observability

Every request records: queue wait, prefill ms/tokens, TTFT, decode tokens/s,
accepted draft tokens, KV hit rate, expert hit rate, peak memory, thermal state.
Studio surfaces the same metrics; benchmarks use the same schema.

## 4. TPS optimization ladder

| step | change | expected effect |
|---|---|---|
| done | 4-bit weights + quantized matmul | 2.2x vs BF16 |
| done | fused QKV/gate-up + GQA SDPA | +4% decode |
| done | pipelined decode (`async_eval` before `item`) | +10% decode |
| done | batched prefill + causal SDPA | 7.5x prefill |
| next | layer-specialized weight structs, no per-token map/string lookup | +2–5% |
| next | custom quantized GEMV/GEMM with prepacked layouts | +10–25% |
| next | KV INT8 + paged attention at long context | long-context TPS |
| next | continuous batching | aggregate throughput |
| next | speculative decoding | 1.2–2x on accepted spans |
| later | ANE prefill / M5 int8 activations | TTFT, power |

Targets for the dense 0.5B 4-bit path:
- decode ≥ 520 tok/s, prefill ≥ 3 ms on the same prompt
- long-context 32K decode ≥ 70% of short-context TPS

Targets for a 35B-class MoE 4-bit model:
- first: correctness + stable memory at 32K
- then: match the reference runtime on cold TTFT and decode TPS
- then: beat it on multi-session throughput, cache reuse, and agent workloads

## 5. Benchmark protocol

Always report, separately:

- prefill tokens/s and TTFT (cold, unique nonce)
- decode tokens/s (after first token; exclude prefill)
- total tokens/s (end-to-end)
- prompt/generation tokens, cache hits, peak memory
- context lengths: 1K, 10K, 30K, 128K
- batch sizes: 1, 4, 8; multi-session agent workload
- exact token-prefix match against a reference implementation

Current harness: `bench/native_tps.py`.
It runs Basalt Native and mlx-lm on the same token IDs, reports all three TPS
numbers, and records the matching prefix length.

## 6. Near-term milestones

1. **Native v0.2 (dense)**
   - 3B and other dense families from the same spec loader
   - layer-specialized weights; remove per-token string/map work
   - KV INT8; 8K/32K decode
   - OpenAI server endpoint; Studio talks to Native

2. **Native v0.3 (MoE)**
   - Qwen4-35B-A3B: MoE routing, shared experts, linear-attention layers
   - expert residency/streaming; PLE table stream
   - 32K context correctness; cold TTFT/TPS vs reference runtime

3. **Native v0.4 (serving)**
   - continuous batching, chunked prefill, prefix/state cache
   - multi-agent scheduler; tool-call-aware slots
   - TPS comparison on the same 35B weights and the same workload

The rule for every step: same weights, same prompt IDs, same sampler, recorded
tokens/s and exact output comparison. No benchmark claim without a reproducible run.