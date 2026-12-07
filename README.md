# Basalt

A Metal-first inference engine for Apple Silicon.

Basalt 是一个面向 macOS / Apple Silicon 的底层大模型推理引擎实验，目标是做一个比通用运行时更贴近 Metal、统一内存和 MoE 稀疏激活的原生引擎。

## Why Basalt

- **短、好打命令**：`basalt`
- **底层、基石**：basalt 是火山岩，坚硬、低层，和 Metal 的“金属/岩浆”意象一致
- **独立命名**：和常见“水/流体”类工具名区分开，气质更偏底层
- **没有明显的大模型框架占位**：发布前仍需查 GitHub / 商标

备选名字：Keel、Ingot、Peregrine、Rill。

## Goals

- Apple Silicon 原生：Metal 内核 + 统一内存，不绕道 CUDA/CPU
- 量化权重友好：MLX affine、GGUF K-quant、混合精度
- MoE 友好：专家路由、专家驻留/流式、按 token 带宽优化
- 长上下文：INT8 KV、分页 KV、前缀/状态缓存
- 投机解码：DFlash2 / MTP / 草稿树验证
- 可观测：TTFT、decode TPS、内存、热状态、每 token 带宽
- OpenAI 兼容 API，便于本地应用直接接入

## Non-goals (v0)

- 跨平台（先只做 macOS / Apple Silicon）
- 训练
- 图形/多模态训练栈
- 一开始就支持所有模型家族

## Planned Architecture

```
┌──────────────────────────────────────────────┐
│ CLI / OpenAI-compatible server               │
├──────────────────────────────────────────────┤
│ Scheduler · request queue · continuous batch │
├──────────────────────────────────────────────┤
│ Graph / executor · KV cache · prefix cache   │
├──────────────────────────────────────────────┤
│ Metal kernels: GEMV/GEMM, attention, MoE,    │
│ quantized matvec, norm, rope, sampling       │
├──────────────────────────────────────────────┤
│ Memory planner · unified memory · SSD spill  │
├──────────────────────────────────────────────┤
│ Model loader: MLX / GGUF / safetensors       │
└──────────────────────────────────────────────┘
```

## Native v0.1 (done)

`native/` 是一个 C++20 + MLX Metal 后端的最小原生运行时，不是 Python 包装层：

- 直接读取模型目录的 `config.json`，自动加载 dense 维度
- 直接加载 MLX affine 4-bit safetensors（uint32 + scales/biases）
- 预打包 QKV / gate-up 权重
- GQA 直通 attention，不做 K/V 复制
- 整段 causal prefill + 单 token 流水线 decode（`async_eval`）
- 同权重、同 token IDs 与 mlx-lm 对比

结果（Qwen2.5-0.5B-4bit，M5 Pro，128 tokens）：

| metric | Basalt Native | mlx-lm | delta |
|---|---:|---:|---:|
| decode TPS | **435.7** | 426.2 | **+2.2%** |
| total TPS | **434.1** | 416.9 | **+4.1%** |
| prefill | **3.4 ms** | 9.0 ms | **2.7x** |
| prompt TPS | **1494.5** | 575.6 | **2.6x** |
| 输出一致性 | 128/128 | 128/128 | exact |

1.5B 4-bit（同 harness，128 tokens）：

| metric | Basalt Native | mlx-lm | delta |
|---|---:|---:|---:|
| decode TPS | 202.4 | 205.0 | -1.3% |
| total TPS | **202.0** | 201.2 | **+0.4%** |
| prefill | **6.5 ms** | 16.8 ms | **2.6x** |
| prompt TPS | **793.5** | 298.0 | **2.66x** |

### Qwen4-35B-A3B (MLX 4-bit, M5 Pro)

| context | prefill | decode |
|---|---:|---:|
| 4 | ~1.0 s | 42 tok/s |
| 8K | 3.7 s | 33 tok/s |
| 16K | 7.8 s | 23 tok/s |
| 24K | ~12 s | 25 tok/s |
| 30K | 16.3 s | 21 tok/s |

30K prefill is on par with the reference engine's stored cold TTFT
(15.3-16.8 s). Decode still needs DFlash2/MTP; the reference reports
241 tok/s at 30K. Quality checks (short 8-token prefix, 24K needle,
real prompt) pass. See `docs/status.md` and `docs/comparison.md`.
| 输出一致性 | 128/128 | 128/128 | exact |

BF16 0.5B：197.8 vs 200.8 tok/s。4-bit 是当前 TPS 的主要来源；模型变大后
decode 与基线接近，优势主要来自 C++ 控制面和批量 prefill。

长上下文探针（0.5B，64 token）：8K decode 213 vs 264 tok/s，16K 142 vs 193
tok/s；prefill 基本持平。paged/in-place KV 是下一步。

Qwen4 端口计划见 [docs/qwen4.md](docs/qwen4.md)。

35B MoE / 长上下文 / 自研 Metal 内核仍在路线图上，细节见
[docs/architecture.md](docs/architecture.md)；基线验收标准见
[docs/baseline.md](docs/baseline.md)。

## Stack (proposed)

- C++20 + Objective-C++ + Metal
- Makefile 起步，后续可切 CMake/Xcode
- Python 只用于评测和权重转换

## Studio (v0.1)

`studio/` 是本仓库自带的本地工作台：

- 模型选择、加载/停止、引擎状态轮询
- 流式对话、reasoning 折叠、token/TPS 指标
- Agent 模式：读取 workspace、按需搜索、写文件/执行命令需用户批准
- 会话历史保存在浏览器 localStorage
- 单页前端（原生 JS/CSS），由 FastAPI 同源托管

运行时通过可替换的后端适配器接入本地推理进程；Studio、Agent、SSE 协议和 UI
都是本仓库自己的实现，后续可以把适配器替换为 `src/` 里的原生 Metal 路径。

## Status

- Baseline tag：`v0.1.0-baseline`（dense 0.5B/1.5B 4-bit）
- Qwen4 审计：2,604 tensors / 40 layers / 30 linear + 10 full / MoE 256×top8 / PLE 20.48B
- Qwen4 layer 3/7：C++ full-attention + hyper-connection + MoE + KV decode 已与 Python 参考对齐（max 0.015–0.05）
- Qwen4 layer 0/4：C++ GDN 线性注意力 prefill/KV state 已对齐（max 0.019–0.061）
- Qwen4 layer 1：C++ PLE n-gram 表 prefill/decode 已对齐（max 0.023–0.038）
- Qwen4 40 层组装：可执行；标量 dtype 修复后前 8 个 greedy token 与 Python 一致，长 decode 仍有缓存累积偏差
- `basalt` CLI：可编译
- Basalt Native：0.5B dense 4-bit decode / prefill 可运行
- Studio：可运行（模型后端适配器：MLX / llama.cpp）
- 自研 Metal 内核、MoE、长上下文：下一阶段

## Build

```bash
make
./build/basalt
make native
```

## Benchmark

```bash
# 需要先准备 Qwen2.5-0.5B-Instruct-4bit 到 models/qwen2.5-0.5b-4bit
make bench-native
# 或
engines/mlx-venv/bin/python bench/native_tps.py \
  --model models/qwen2.5-0.5b-4bit --native build/basalt-native --runs 3
```

结果写入 `benchmarks/native_tps.json`。

## Run Studio

```bash
make studio
# Basalt Studio → http://127.0.0.1:19390
```

默认在工作区旁的 `qwen4-local` 中查找模型和运行时；可用环境变量覆盖：

```bash
BASALT_WORKSPACE=/path/to/project \
BASALT_MODEL_ROOT=/path/to/models \
BASALT_STUDIO_PORT=19390 \
make studio
```