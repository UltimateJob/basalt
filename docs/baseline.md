# Basalt v0.1.0-baseline

This tag is the first **dense-model runtime baseline**. It is a real C++/Metal
runtime, not a Python wrapper: model config is read from disk, weights are
prepacked, prefill is batched, and decode is pipelined.

## Baseline gates (all met)

- [x] Builds with `make native` on Apple Silicon
- [x] Reads `config.json` automatically; 0.5B and 1.5B run without dimension flags
- [x] Loads MLX affine 4-bit safetensors (packed uint32 + scales/biases)
- [x] Batched causal prefill
- [x] Pipelined single-token decode (`async_eval` before `item`)
- [x] GQA attention without K/V tiling
- [x] Reproducible 128-token greedy output, exact match against mlx-lm
- [x] TPS harness records decode, prefill, total, and matching prefix
- [x] Studio / Agent v0.1 still builds and runs on the adapter path

## Measured baseline

Hardware: M5 Pro / 64 GB. Prompt: `The capital of France is` (5 tokens),
128 generated tokens, greedy.

### Qwen2.5-0.5B-Instruct-4bit

| metric | Basalt Native | mlx-lm | delta |
|---|---:|---:|---:|
| decode TPS | **435.7** | 426.2 | **+2.2%** |
| total TPS | **434.1** | 416.9 | **+4.1%** |
| prefill | **3.4 ms** | 9.0 ms | **2.7x** |
| prompt TPS | **1494.5** | 575.6 | **2.6x** |
| exact prefix | 128/128 | 128/128 | exact |

### Qwen2.5-1.5B-Instruct-4bit

| metric | Basalt Native | mlx-lm | delta |
|---|---:|---:|---:|
| decode TPS | 202.4 | 205.0 | -1.3% |
| total TPS | **202.0** | 201.2 | **+0.4%** |
| prefill | **6.5 ms** | 16.8 ms | **2.6x** |
| prompt TPS | **793.5** | 298.0 | **2.66x** |
| exact prefix | 128/128 | 128/128 | exact |

The decode number is at parity (0.5B slightly ahead, 1.5B slightly behind);
the reliable win is prefill and total latency. At this scale decode is close to
memory bandwidth, so the next meaningful gains require specialized kernels,
batching, caching, and speculative decoding, not more Python removal.

## Reproduce

```bash
make native
make bench-native
make bench-native-1.5b
./build/basalt-native --version
```

Weights are not committed. Put them under:

```text
models/qwen2.5-0.5b-4bit/
models/qwen2.5-1.5b-4bit/
```

The config is read from `<model>/config.json`.

## What this baseline is not

- Not a 35B/MoE runtime yet. Qwen4-35B-A3B needs MoE routing, linear-attention
  layers, PLE/n-gram streaming, and DFlash2.
- Not custom Metal kernels yet. `libmlx` supplies the Metal backend; our code
  owns the model graph, weight prepacking, cache layout, and scheduling hooks.
- Not long-context yet. `--context` sets KV capacity, but prefill beyond a few
  thousand tokens needs chunked prefill and paged attention.
- Not a native tokenizer/HTTP server yet. The CLI takes token IDs; Studio uses
  its adapter path. Native OpenAI serving is the next milestone.

## Next

1. Layer-specialized weight structs; remove per-token string/map work.
2. Chunked prefill + paged KV + INT8 KV; 8K/32K context.
3. Native OpenAI server with tokenizer and streaming.
4. 35B MoE family: routing, linear attention, PLE streaming, DFlash2.
5. Continuous batching and prefix/state cache; compare multi-session TPS.

Every comparison must use the same weights, the same prompt token IDs, the same
sampler, and must record exact-prefix length. No TPS claim without that.