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

## First milestone

在 M 系列 Mac 上加载 Qwen4-35B-A3B 的 MLX 4-bit 权重，完成单请求 greedy decode，并记录基线：

- 冷 TTFT（10K / 30K）
- decode TPS
- 常驻内存 / 专家内存
- 首个 token 的正确性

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

- `basalt` CLI：可编译
- Studio：可运行（模型后端适配器：MLX / llama.cpp）
- 原生 Metal 内核：下一阶段

## Build

```bash
make
./build/basalt
```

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