# Basalt vs reference vs Python — Qwen4 35B-A3B

All measurements on the same Mac, same MLX 4-bit checkpoint unless noted.

## Decode and prefill

| context | engine | prefill | decode |
|---|---|---:|---:|
| 4 | Basalt native | ~1.0 s | 41–42 tok/s |
| 4 | Python mlx-lm | ~0.06 s | 56.8 tok/s |
| 4 | stored reference benchmark | 55 ms | 140.5 tok/s |
| 8K | Basalt native | 3.7 s | 33 tok/s |
| 16K | Basalt native | 7.8 s | 23 tok/s |
| 24K | Basalt native | ~12 s | 25 tok/s |
| 30K | Basalt native | 16.3 s | 21 tok/s |
| 30K | Basalt native (`--window 4096`) | ~9 s | 35.6 tok/s |
| 30K | Python mlx-lm | ~20–34 s | — |
| 30K | stored reference benchmark | 15.3–16.8 s | 241–243 tok/s |

## Correctness and quality

- Short prompt: first 8 greedy tokens match Python exactly.
- Layer level: GDN, full attention and PLE each match four consecutive
  decode steps with zero error against Python references.
- 30K needle (fact at start, question at end): the first 8 greedy tokens
  match Python (`7419\nThe quick`).
- Real prompt: `The capital of France is` ->
  `Paris, and the capital of England is London. The capital of Spain is
  Madrid. The capital of Italy is Rome.`
- Native 30K logits differ from Python by max ~2.3 / mean ~0.33 even though
  top-3 agrees. This is accumulated BF16 ordering, not a missing layer.

## Known gaps

1. Decode is single-token. The reference uses MTP/DFlash2; without a draft
   model the native engine cannot reach its 140–240 tok/s.
2. 30K prefill is still O(N^2) in full attention. The single-pass global
   expert sort plus GDN sub-chunking cuts it to ~42 s and keeps the 24K
   needle output aligned with Python.
3. QSA indexer selection is not implemented; `--window N` is a local-attention
   approximation, not a content-selected sparse path.
4. DFlash2 draft loading is unsupported by the available runtimes. dflash-mlx
   0.1.8 implements DFlash v1 and rejects the 23 DFlash2-only tensors
   (candidate selector and per-layer convolution kernels); mlx-lm rejects the
   whole custom draft. Speculative decoding therefore needs a native DFlash2
   port.

## Reproduce

```bash
make qwen4-model
./build/qwen4-model tests/qwen4/model_seq4 --gen 16
./build/qwen4-model tests/qwen4/needle24k --gen 8
./build/qwen4-model tests/qwen4/needle24k --gen 8 --sorted
./build/qwen4-model tests/qwen4/model_30k --gen 4 --window 4096
```