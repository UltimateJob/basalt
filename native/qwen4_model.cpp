// Qwen4-35B-A3B text-only prefill port. Loads the MLX 4-bit shards, dequantizes
// one decoder layer at a time, runs 40 layers, and compares last-token logits
// with a Python reference.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include <mlx/fast.h>
#include <mlx/io.h>
#include <mlx/mlx.h>
#include <mlx/memory.h>

namespace mx = mlx::core;
namespace {
constexpr int kHidden = 2048, kHC = 4, kHeads = 16, kKVHeads = 2, kHeadDim = 256;
constexpr int kExperts = 256, kTopK = 8, kMoeInter = 512, kSharedInter = 512;
constexpr int kLowRank = 256, kLayers = 40, kRotaryDim = 64;
constexpr float kRopeTheta = 10000000.0f, kEps = 1e-6f;
constexpr float kAttnScale = 1.0f / 16.0f;
constexpr int kKeyDim = 16 * 128, kValueDim = 32 * 128;
constexpr int kConvDim = 2 * kKeyDim + kValueDim, kConvKernel = 4;
constexpr int kPleDim = 2048, kPleHeads = 16, kPleHeadDim = 128, kPleConv = 9;
int g_window = 0;
int g_chunk = 0;
bool g_sorted = true;
constexpr int kEos = 248044, kVocab = 248320;
const int64_t kPleSizes[16] = {10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
const int64_t kPleMults[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};

struct Weights {
  std::unordered_map<std::string, mx::array> map;
  const mx::array& operator[](const std::string& name) const {
    auto it = map.find(name);
    if (it == map.end()) throw std::runtime_error("missing weight: " + name);
    return it->second;
  }
};
struct Hyper { mx::array mixed; mx::array inject; };
struct KVCache {
  mx::array keys;
  mx::array values;
  int offset = 0;
  int capacity = 0;
  KVCache() : keys(mx::zeros({1, kKVHeads, 0, kHeadDim}, mx::bfloat16)),
              values(mx::zeros({1, kKVHeads, 0, kHeadDim}, mx::bfloat16)) {}
};
struct GDNState {
  mx::array conv = mx::zeros({1, kConvKernel - 1, kConvDim}, mx::bfloat16);
  std::optional<mx::array> recurrent;
  mx::array ple_conv = mx::zeros({1, kPleConv, kHC * kHidden}, mx::bfloat16);
  int hist0 = kEos, hist1 = kEos;
};

mx::array linear(const mx::array& x, const mx::array& w) {
  return mx::matmul(x, mx::transpose(w));
}
mx::array linear_q(const Weights& w, const std::string& name, const mx::array& x) {
  auto qw = w.map.find(name + ".weight");
  if (qw == w.map.end()) throw std::runtime_error("missing weight: " + name);
  auto qs = w.map.find(name + ".scales");
  if (qs == w.map.end()) return mx::matmul(x, mx::transpose(qw->second));
  auto qb = w.map.find(name + ".biases");
  if (qb == w.map.end()) throw std::runtime_error("missing biases: " + name);
  return mx::quantized_matmul(x, qw->second, qs->second, qb->second,
                              true, 64, 4, "affine");
}
mx::array expert_linear(const Weights& w, const std::string& name, int expert,
                        const mx::array& x) {
  auto qw = mx::take(w[name + ".weight"], expert, 0);
  auto qs = mx::take(w[name + ".scales"], expert, 0);
  auto qb = mx::take(w[name + ".biases"], expert, 0);
  return mx::quantized_matmul(x, qw, qs, qb, true, 64, 4, "affine");
}
mx::array silu(const mx::array& x) { return mx::multiply(x, mx::sigmoid(x)); }

mx::array group_rms_norm(const mx::array& x, const mx::array& w, int group) {
  auto shape = x.shape();
  const int seq = shape[1];
  auto r = mx::reshape(x, {1, seq, shape[2] / group, group});
  r = mx::fast::rms_norm(r, std::nullopt, kEps);
  return mx::multiply(mx::reshape(r, shape), w);
}
mx::array rms_norm(const mx::array& x, const mx::array& w) {
  return mx::fast::rms_norm(x, w, kEps);
}

Hyper gated_residual(const mx::array& hyper, const Weights& w, const std::string& p) {
  const int seq = hyper.shape()[1];
  auto normed = group_rms_norm(hyper, w[p + ".hc_norm.weight"], kHidden);
  auto down = linear_q(w, p + ".input_mix_weight_down", normed);
  auto low = mx::multiply(mx::slice(down, {0, 0, 0}, {1, seq, kLowRank}),
                          mx::array(1.0f / kHC));
  auto up = linear_q(w, p + ".input_mix_weight_up", silu(low));
  auto gates = mx::reshape(mx::sigmoid(up), {1, seq, kHC, kHidden});
  auto streams = mx::reshape(normed, {1, seq, kHC, kHidden});
  auto mixed = mx::mean(mx::multiply(gates, streams), 2, false);
  auto inject = mx::slice(down, {0, 0, kLowRank}, {1, seq, kLowRank + kHC});
  inject = mx::multiply(
      mx::sigmoid(mx::divide(inject, mx::array(static_cast<float>(kHC), inject.dtype()))),
      mx::array(2.0f, inject.dtype()));
  return {mixed, inject};
}
mx::array inject_streams(const mx::array& h, const mx::array& x, const mx::array& inj) {
  const int seq = h.shape()[1];
  auto scaled = mx::multiply(mx::reshape(x, {1, seq, 1, kHidden}),
                             mx::reshape(inj, {1, seq, kHC, 1}));
  return mx::add(h, mx::reshape(scaled, {1, seq, kHC * kHidden}));
}

mx::array switch_glu(const mx::array& x, const mx::array& idx, const Weights& w) {
  const int seq = x.shape()[1];
  const int n = seq * kTopK;
  if (n >= 64 && g_sorted) {
    auto flat = mx::reshape(idx, {n});
    auto order = mx::argsort(flat, 0);
    auto inv = mx::argsort(order, 0);
    auto sidx = mx::astype(mx::take(flat, order, 0), mx::uint32);
    auto tokens = mx::floor_divide(order, mx::array(kTopK, mx::int32));
    auto x2 = mx::reshape(
        mx::take(mx::reshape(x, {1, seq, kHidden}), tokens, 1),
        {n, 1, kHidden});
    auto gu = mx::gather_qmm(
        x2, w["mlp.switch_mlp.gate_up_proj.weight"],
        w["mlp.switch_mlp.gate_up_proj.scales"],
        w["mlp.switch_mlp.gate_up_proj.biases"], std::nullopt, sidx, true,
        64, 4, "affine", std::nullopt, true);
    auto parts = mx::split(gu, 2, -1);
    auto act = mx::multiply(silu(parts[1]), parts[0]);
    auto down = mx::gather_qmm(
        act, w["mlp.switch_mlp.down_proj.weight"],
        w["mlp.switch_mlp.down_proj.scales"],
        w["mlp.switch_mlp.down_proj.biases"], std::nullopt, sidx, true,
        64, 4, "affine", std::nullopt, true);
    return mx::reshape(mx::take(down, inv, 0),
                       {1, seq, kTopK, kHidden});
  }
  auto x4 = mx::expand_dims(x, {-2, -3});
  auto gu = mx::gather_qmm(
      x4, w["mlp.switch_mlp.gate_up_proj.weight"], w["mlp.switch_mlp.gate_up_proj.scales"],
      w["mlp.switch_mlp.gate_up_proj.biases"], std::nullopt, idx, true, 64, 4, "affine");
  auto parts = mx::split(gu, 2, -1);
  auto act = mx::multiply(silu(parts[1]), parts[0]);
  auto down = mx::gather_qmm(
      act, w["mlp.switch_mlp.down_proj.weight"], w["mlp.switch_mlp.down_proj.scales"],
      w["mlp.switch_mlp.down_proj.biases"], std::nullopt, idx, true, 64, 4, "affine");
  return mx::reshape(down, {1, seq, kTopK, kHidden});
}

mx::array switch_glu_batched(const mx::array& x, const mx::array& idx,
                               const Weights& w) {
  auto flat = mx::flatten(idx);
  auto bmm = [&](const mx::array& xin, const std::string& b, bool expand) {
    auto wb = mx::take(w[b + ".weight"], flat, 0);
    auto sb = mx::take(w[b + ".scales"], flat, 0);
    auto bb = mx::take(w[b + ".biases"], flat, 0);
    auto xb = xin;
    if (expand) {
      const int k = xin.shape()[2];
      xb = mx::broadcast_to(mx::reshape(xin, {1, 1, k}), {kTopK, 1, k});
    }
    return mx::quantized_matmul(xb, wb, sb, bb, true, 64, 4, "affine");
  };
  auto gu = bmm(x, "mlp.switch_mlp.gate_up_proj", true);
  auto parts = mx::split(gu, 2, -1);
  auto act = mx::multiply(silu(parts[1]), parts[0]);
  auto down = bmm(act, "mlp.switch_mlp.down_proj", false);
  return mx::reshape(down, {1, 1, kTopK, kHidden});
}

mx::array moe(const mx::array& x, const Weights& w) {
  const int seq = x.shape()[1];
  auto logits = mx::astype(
      linear_q(w, "mlp.gate", mx::astype(x, mx::float32)), mx::float32);
  auto idx = mx::argpartition(mx::negative(logits), kTopK - 1, -1);
  idx = mx::slice(idx, {0, 0, 0}, {1, seq, kTopK});
  auto selected = mx::take_along_axis(logits, idx, -1);
  auto weight = mx::softmax(selected, -1);
  auto experts = seq == 1 ? switch_glu_batched(x, idx, w) : switch_glu(x, idx, w);
  auto out = mx::sum(
      mx::multiply(mx::astype(experts, mx::float32), mx::expand_dims(mx::astype(weight, mx::float32), -1)),
      2, false);
  auto sgu = linear_q(w, "mlp.shared_expert.gate_up_proj", x);
  auto sparts = mx::split(sgu, 2, -1);
  auto sact = mx::multiply(silu(sparts[0]), sparts[1]);
  auto sdown = linear_q(w, "mlp.shared_expert.down_proj", sact);
  auto sgate = mx::sigmoid(linear_q(w, "mlp.shared_expert_gate", x));
  auto experts_out = mx::astype(out, x.dtype());
  return mx::add(experts_out, mx::multiply(sgate, sdown));
}

mx::array full_attention(const mx::array& x, const Weights& w, KVCache& cache) {
  const int seq = x.shape()[1];
  auto qg = mx::reshape(linear_q(w, "self_attn.q_proj", x),
                        {1, seq, kHeads, 2 * kHeadDim});
  auto q = mx::slice(qg, {0, 0, 0, 0}, {1, seq, kHeads, kHeadDim});
  auto gate = mx::slice(qg, {0, 0, 0, kHeadDim}, {1, seq, kHeads, 2 * kHeadDim});
  q = mx::transpose(rms_norm(q, w["self_attn.q_norm.weight"]), {0, 2, 1, 3});
  auto kvpair = [&]() {
    if (seq == 1) {
      auto kv = linear_q(w, "self_attn.kv_proj", x);
      return std::make_pair(
          mx::reshape(mx::slice(kv, {0, 0, 0}, {1, 1, kKVHeads * kHeadDim}),
                      {1, 1, kKVHeads, kHeadDim}),
          mx::reshape(mx::slice(kv, {0, 0, kKVHeads * kHeadDim},
                                {1, 1, 2 * kKVHeads * kHeadDim}),
                      {1, 1, kKVHeads, kHeadDim}));
    }
    return std::make_pair(
        mx::reshape(linear_q(w, "self_attn.k_proj", x),
                    {1, seq, kKVHeads, kHeadDim}),
        mx::reshape(linear_q(w, "self_attn.v_proj", x),
                    {1, seq, kKVHeads, kHeadDim}));
  };
  auto [k, v] = kvpair();
  k = mx::transpose(rms_norm(k, w["self_attn.k_norm.weight"]), {0, 2, 1, 3});
  v = mx::transpose(v, {0, 2, 1, 3});
  q = mx::fast::rope(q, kRotaryDim, false, kRopeTheta, 1.0f, cache.offset);
  k = mx::fast::rope(k, kRotaryDim, false, kRopeTheta, 1.0f, cache.offset);
  if (cache.capacity < cache.offset + seq) {
    int cap = 4096;
    while (cap < cache.offset + seq) cap *= 2;
    auto keys = mx::zeros({1, kKVHeads, cap, kHeadDim}, mx::bfloat16);
    auto values = mx::zeros({1, kKVHeads, cap, kHeadDim}, mx::bfloat16);
    if (cache.capacity > 0) {
      keys = mx::slice_update(keys, mx::slice(cache.keys, {0, 0, 0, 0},
          {1, kKVHeads, cache.offset, kHeadDim}), {0, 0, 0, 0},
          {1, kKVHeads, cache.offset, kHeadDim});
      values = mx::slice_update(values, mx::slice(cache.values, {0, 0, 0, 0},
          {1, kKVHeads, cache.offset, kHeadDim}), {0, 0, 0, 0},
          {1, kKVHeads, cache.offset, kHeadDim});
    }
    cache.keys = keys;
    cache.values = values;
    cache.capacity = cap;
  }
  cache.keys = mx::slice_update(cache.keys, k, {0, 0, cache.offset, 0},
                                {1, kKVHeads, cache.offset + seq, kHeadDim});
  cache.values = mx::slice_update(cache.values, v, {0, 0, cache.offset, 0},
                                  {1, kKVHeads, cache.offset + seq, kHeadDim});
  cache.offset += seq;
  auto keys = mx::slice(cache.keys, {0, 0, 0, 0},
                        {1, kKVHeads, cache.offset, kHeadDim});
  auto values = mx::slice(cache.values, {0, 0, 0, 0},
                          {1, kKVHeads, cache.offset, kHeadDim});
  mx::array out = mx::zeros({1, kHeads, seq, kHeadDim}, q.dtype());
  if (seq > 256) {
    const int block = 256;
    const int base = cache.offset - seq;
    std::vector<mx::array> parts;
    for (int s0 = 0; s0 < seq; s0 += block) {
      const int s1 = std::min(seq, s0 + block);
      auto qb = mx::slice(q, {0, 0, s0, 0}, {1, kHeads, s1, kHeadDim});
      const int kv_end = base + s1;
      const int kv_start = (g_window > 0) ? std::max(0, kv_end - g_window) : 0;
      auto kb = mx::slice(cache.keys, {0, 0, kv_start, 0},
                          {1, kKVHeads, kv_end, kHeadDim});
      auto vb = mx::slice(cache.values, {0, 0, kv_start, 0},
                          {1, kKVHeads, kv_end, kHeadDim});
      parts.push_back(mx::fast::scaled_dot_product_attention(
          qb, kb, vb, kAttnScale, -1, "causal"));
    }
    out = mx::concatenate(parts, 2);
  } else {
    if (g_window > 0 && keys.shape()[2] > g_window) {
      const int start = keys.shape()[2] - g_window;
      keys = mx::slice(keys, {0, 0, start, 0},
                       {1, kKVHeads, keys.shape()[2], kHeadDim});
      values = mx::slice(values, {0, 0, start, 0},
                         {1, kKVHeads, values.shape()[2], kHeadDim});
    }
    out = mx::fast::scaled_dot_product_attention(
        q, keys, values, kAttnScale, -1, seq > 1 ? "causal" : "");
  }
  out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {1, seq, kHeads * kHeadDim});
  gate = mx::reshape(gate, {1, seq, kHeads * kHeadDim});
  return linear_q(w, "self_attn.o_proj", mx::multiply(out, mx::sigmoid(gate)));
}

mx::array gdn_core(const mx::array& x, const Weights& w, GDNState& state) {
  const int seq = x.shape()[1];
  auto proj = [&]() {
    if (seq == 1) {
      auto all = linear_q(w, "linear_attn.in_proj_all", x);
      return std::make_tuple(
          mx::slice(all, {0, 0, 0}, {1, 1, kConvDim}),
          mx::reshape(mx::slice(all, {0, 0, kConvDim},
                                {1, 1, kConvDim + 4096}), {1, 1, 32, 128}),
          mx::slice(all, {0, 0, kConvDim + 4096}, {1, 1, kConvDim + 4128}),
          mx::slice(all, {0, 0, kConvDim + 4128}, {1, 1, kConvDim + 4160}));
    }
    return std::make_tuple(
        linear_q(w, "linear_attn.in_proj_qkv", x),
        mx::reshape(linear_q(w, "linear_attn.in_proj_z", x), {1, seq, 32, 128}),
        linear_q(w, "linear_attn.in_proj_b", x),
        linear_q(w, "linear_attn.in_proj_a", x));
  };
  auto [mixed, z, b, a] = proj();
  auto conv_in = mx::concatenate({state.conv, mixed}, 1);
  auto conv = silu(mx::conv1d(conv_in, w["linear_attn.conv1d.weight"], 1, 0, 1, kConvDim));
  const int total = conv_in.shape()[1];
  state.conv = mx::slice(conv_in, {0, total - 3, 0}, {1, total, kConvDim});
  auto q = mx::reshape(mx::slice(conv, {0, 0, 0}, {1, seq, kKeyDim}), {1, seq, 16, 128});
  auto k = mx::reshape(mx::slice(conv, {0, 0, kKeyDim}, {1, seq, 2 * kKeyDim}), {1, seq, 16, 128});
  auto v = mx::reshape(mx::slice(conv, {0, 0, 2 * kKeyDim}, {1, seq, kConvDim}), {1, seq, 32, 128});
  const float inv = 1.0f / std::sqrt(128.0f);
  const float re = kEps * inv * inv;
  q = mx::multiply(mx::fast::rms_norm(q, std::nullopt, re), mx::array(inv * inv, q.dtype()));
  k = mx::multiply(mx::fast::rms_norm(k, std::nullopt, re), mx::array(inv, k.dtype()));
  auto g = mx::exp(mx::negative(mx::multiply(
      mx::exp(mx::astype(w["linear_attn.A_log"], mx::float32)),
      mx::logaddexp(mx::add(a, w["linear_attn.dt_bias"]), mx::zeros_like(a)))));
  auto beta = mx::sigmoid(b);
  auto result = mx::fast::gated_delta_update(q, k, v, g, beta, state.recurrent, std::nullopt);
  auto y = result[0];
  state.recurrent = result[1];
  y = mx::astype(mx::multiply(
      mx::fast::rms_norm(y, w["linear_attn.norm.weight"], kEps),
      mx::sigmoid(mx::astype(z, mx::float32))), mx::bfloat16);
  return linear_q(w, "linear_attn.out_proj", mx::reshape(y, {1, seq, kValueDim}));
}

mx::array gdn(const mx::array& x, const Weights& w, GDNState& state) {
  const int seq = x.shape()[1];
  if (seq <= 4096) return gdn_core(x, w, state);
  std::vector<mx::array> parts;
  for (int s0 = 0; s0 < seq; s0 += 4096) {
    const int s1 = std::min(seq, s0 + 4096);
    parts.push_back(gdn_core(
        mx::slice(x, {0, s0, 0}, {1, s1, x.shape()[2]}), w, state));
  }
  return mx::concatenate(parts, 1);
}

mx::array ple(const mx::array& hidden, const std::vector<int>& ids,
              const Weights& w, GDNState& state) {
  const int seq = hidden.shape()[1];
  std::vector<int> hist{state.hist0, state.hist1};
  hist.insert(hist.end(), ids.begin(), ids.end());
  std::vector<std::vector<int>> rows(kPleHeads, std::vector<int>(seq));
  for (int i = 0; i < seq; ++i) {
    int64_t t0 = hist[i + 2], t1 = hist[i + 1];
    int64_t t2 = (t1 == kEos) ? kEos : hist[i];
    int64_t mixed = t0 * kPleMults[0];
    mixed ^= t1 * kPleMults[1];
    for (int h = 0; h < 8; ++h) rows[h][i] = static_cast<int>(mixed % kPleSizes[h]);
    mixed ^= t2 * kPleMults[2];
    for (int h = 0; h < 8; ++h) rows[8 + h][i] = static_cast<int>(mixed % kPleSizes[8 + h]);
  }
  state.hist0 = hist[hist.size() - 2];
  state.hist1 = hist.back();
  std::vector<mx::array> parts;
  for (int h = 0; h < kPleHeads; ++h) {
    auto idx = mx::array(rows[h].begin(), mx::Shape{seq}, mx::int32);
    const std::string b = "ple.ple_embedding.ngram_embedding." + std::to_string(h);
    auto e = mx::dequantize(
        mx::take(w[b + ".weight"], idx, 0),
        mx::take(w[b + ".scales"], idx, 0),
        mx::take(w[b + ".biases"], idx, 0),
        64, 4, "affine", std::nullopt, mx::bfloat16);
    parts.push_back(mx::reshape(e, {1, seq, kPleHeadDim}));
  }
  auto emb = mx::concatenate(parts, 2);
  auto key = group_rms_norm(linear_q(w, "ple.key_proj", emb), w["ple.norm_key.weight"], kPleDim);
  auto value = linear_q(w, "ple.value_proj", emb);
  auto query = group_rms_norm(hidden, w["ple.norm_query.weight"], kPleDim);
  auto gate = mx::sum(mx::multiply(
      mx::reshape(key, {1, seq, kHC, kPleDim}),
      mx::reshape(query, {1, seq, kHC, kPleDim})), 3, true);
  gate = mx::multiply(gate, mx::array(1.0f / std::sqrt(static_cast<float>(kPleDim)), gate.dtype()));
  gate = mx::multiply(mx::sqrt(mx::maximum(mx::abs(gate), mx::array(1e-6f, gate.dtype()))), mx::sign(gate));
  auto gated = mx::reshape(
      mx::multiply(mx::sigmoid(gate), mx::reshape(value, {1, seq, 1, kPleDim})),
      {1, seq, kHC * kHidden});
  auto conv_in = mx::concatenate({state.ple_conv, gated}, 1);
  auto normed = group_rms_norm(conv_in, w["ple.norm_conv.weight"], kPleDim);
  auto conv = silu(mx::conv1d(normed, w["ple.conv1d.weight"], 1, 0, 3, kHC * kHidden));
  const int total = conv_in.shape()[1];
  state.ple_conv = mx::slice(conv_in, {0, total - kPleConv, 0}, {1, total, kHC * kHidden});
  return mx::add(gated, conv);
}

mx::array dequant(const mx::array& w, const mx::array& s, const mx::array& b) {
  return mx::dequantize(w, s, b, 64, 4, "affine", std::nullopt, mx::bfloat16);
}
Weights layer_weights(const std::unordered_map<std::string, mx::array>& all, int layer) {
  Weights out;
  const std::string prefix = "model.layers." + std::to_string(layer) + ".";
  for (const auto& [key, value] : all) {
    if (!key.starts_with(prefix)) continue;
    out.map.emplace(key.substr(prefix.size()), value);
  }
  return out;
}

void fuse_kv(std::unordered_map<std::string, mx::array>& all) {
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".self_attn.";
    if (all.find(p + "k_proj.weight") == all.end()) continue;
    for (const auto& suffix : {".weight", ".scales", ".biases"}) {
      std::vector<mx::array> parts;
      for (const auto& n : {"k_proj", "v_proj"}) {
        parts.push_back(all.at(p + n + suffix));
      }
      all.insert_or_assign(p + "kv_proj" + suffix,
                           mx::concatenate(parts, 0));
    }
  }
}

void fuse_gdn(std::unordered_map<std::string, mx::array>& all) {
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".linear_attn.";
    if (all.find(p + "in_proj_qkv.weight") == all.end()) continue;
    for (const auto& suffix : {".weight", ".scales", ".biases"}) {
      std::vector<mx::array> parts;
      for (const auto& n : {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"}) {
        parts.push_back(all.at(p + n + suffix));
      }
      all.insert_or_assign(p + "in_proj_all" + suffix,
                           mx::concatenate(parts, 0));
    }
  }
}

void fuse_moe(std::unordered_map<std::string, mx::array>& all) {
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".mlp.";
    for (const auto& suffix : {".weight", ".scales", ".biases"}) {
      auto up = all.find(p + "switch_mlp.up_proj" + suffix);
      auto gate = all.find(p + "switch_mlp.gate_proj" + suffix);
      if (up == all.end() || gate == all.end()) continue;
      all.insert_or_assign(p + "switch_mlp.gate_up_proj" + suffix,
                           mx::concatenate({up->second, gate->second}, 1));
      all.erase(up);
      all.erase(gate);
    }
    for (const auto& suffix : {".weight", ".scales", ".biases"}) {
      auto gate = all.find(p + "shared_expert.gate_proj" + suffix);
      auto up = all.find(p + "shared_expert.up_proj" + suffix);
      if (gate == all.end() || up == all.end()) continue;
      all.insert_or_assign(p + "shared_expert.gate_up_proj" + suffix,
                           mx::concatenate({gate->second, up->second}, 0));
      all.erase(gate);
      all.erase(up);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tests/qwen4/model_seq4";
  const bool debug = argc > 2 && std::string(argv[2]) == "--debug";
  int gen_tokens = 0;
  bool profile = false;
  bool ablate_moe = false, ablate_attn = false, ablate_ple = false;
  std::string dump_logits_path;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--gen" && i + 1 < argc) gen_tokens = std::stoi(argv[i + 1]);
    if (std::string(argv[i]) == "--profile") profile = true;
    if (std::string(argv[i]) == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[i + 1];
    if (std::string(argv[i]) == "--ablate-moe") ablate_moe = true;
    if (std::string(argv[i]) == "--ablate-attn") ablate_attn = true;
    if (std::string(argv[i]) == "--ablate-ple") ablate_ple = true;
    if (std::string(argv[i]) == "--window" && i + 1 < argc) g_window = std::stoi(argv[i + 1]);
    if (std::string(argv[i]) == "--unsorted") g_sorted = false;
    if (std::string(argv[i]) == "--sorted") g_sorted = true;
    if (std::string(argv[i]) == "--chunk" && i + 1 < argc) g_chunk = std::stoi(argv[i + 1]);
  }
  const std::string model_dir = "/Users/insightos/workspace/qwen4-local/models/mlx-4bit";
  try {
    std::unordered_map<std::string, mx::array> all;
    for (int i = 1; i <= 7; ++i) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "/model-%05d-of-00007.safetensors", i);
      auto shard = mx::load_safetensors(model_dir + buf);
      for (auto& [k, v] : shard.first) all.emplace(k, std::move(v));
      std::cerr << "loaded shard " << i << "\n";
    }
    fuse_kv(all);
    fuse_gdn(all);
    fuse_moe(all);
    {
      auto info = mx::device_info();
      auto it = info.find("max_recommended_working_set_size");
      if (it != info.end()) {
        size_t limit = std::get<size_t>(it->second);
        mx::set_wired_limit(limit);
        std::cerr << "wired_limit " << limit << "\n";
      }
      std::vector<mx::array> all_arrays;
      all_arrays.reserve(all.size());
      for (auto& [k, v] : all) all_arrays.push_back(v);
      mx::eval(all_arrays);
      std::cerr << "weights evaluated\n";
    }
    auto input = mx::load_safetensors(dir + "/input.safetensors");
    std::unordered_map<std::string, mx::array> empty_ref;
    auto load_optional = [&](const std::string& name) {
      auto path = dir + "/" + name;
      if (!std::ifstream(path).good()) return empty_ref;
      return mx::load_safetensors(path).first;
    };
    auto expected = std::make_pair(load_optional("expected_logits.safetensors"), empty_ref);
    auto layer_states = std::make_pair(load_optional("layer_states.safetensors"), empty_ref);
    auto route_ref = std::make_pair(load_optional("router_idx.safetensors"), empty_ref);
    auto mlp_ref = std::make_pair(load_optional("mlp_input.safetensors"), empty_ref);
    auto ids_t = input.first.at("ids");
    mx::eval(ids_t);
    const int seq = ids_t.shape()[1];
    std::vector<int> ids(seq);
    std::memcpy(ids.data(), ids_t.data<int>(), seq * sizeof(int));

    auto eq = all.at("model.embed_tokens.weight");
    auto es = all.at("model.embed_tokens.scales");
    auto eb = all.at("model.embed_tokens.biases");
    auto idx = mx::array(ids.begin(), mx::Shape{1, seq}, mx::int32);
    auto h = dequant(mx::take(eq, idx, 0), mx::take(es, idx, 0), mx::take(eb, idx, 0));
    h.eval();
    h = mx::concatenate({h, h, h, h}, 2);
    h.eval();
    auto compare_state = [&](int index, const mx::array& value) {
      auto it = layer_states.first.find("h" + std::to_string(index));
      if (it == layer_states.first.end()) return;
      auto d = mx::astype(mx::abs(mx::subtract(value, it->second)), mx::float32);
      auto md = mx::max(d, false); auto mn = mx::mean(d, false); mx::eval(md, mn);
      std::cerr << "state " << index << " max " << md.item<float>()
                << " mean " << mn.item<float>() << "\n";
    };
    if (debug) compare_state(0, h);





    std::vector<Weights> layer_ws;
    layer_ws.reserve(kLayers);
    for (int i = 0; i < kLayers; ++i) layer_ws.push_back(layer_weights(all, i));
    std::vector<KVCache> kv(kLayers);
    std::vector<GDNState> gd(kLayers);

    auto embed_ids = [&](const std::vector<int>& tokens) {
      auto idx = mx::array(tokens.begin(), mx::Shape{1, static_cast<int>(tokens.size())}, mx::int32);
      auto e = dequant(mx::take(eq, idx, 0), mx::take(es, idx, 0), mx::take(eb, idx, 0));
      return mx::concatenate({e, e, e, e}, 2);
    };

    // Warm the layer kernels and then reset caches before timing.
    {
      std::vector<int> warm_ids(ids.begin(), ids.begin() + std::min<int>(4, seq));
      auto wh = embed_ids(warm_ids);
      for (int layer = 0; layer < kLayers; ++layer) {
        auto& w = layer_ws[layer];
        if ((layer + 1) % 4 == 0) {
          auto& cache = kv[layer];
          auto ah = gated_residual(wh, w, "attn_hyper_connection");
          wh = inject_streams(wh, full_attention(ah.mixed, w, cache), ah.inject);
        } else {
          auto& state = gd[layer];
          if (layer == 1) wh = mx::add(wh, ple(wh, warm_ids, w, state));
          auto ah = gated_residual(wh, w, "attn_hyper_connection");
          wh = inject_streams(wh, gdn(ah.mixed, w, state), ah.inject);
        }
        auto mh = gated_residual(wh, w, "mlp_hyper_connection");
        wh = inject_streams(wh, moe(mh.mixed, w), mh.inject);
      }
      mx::eval(wh);
      kv.assign(kLayers, KVCache{});
      gd.assign(kLayers, GDNState{});
    }

    const auto t_start = std::chrono::steady_clock::now();
    const int chunk = g_chunk > 0 ? std::min(seq, g_chunk) : seq;
    for (int p0 = 0; p0 < seq; p0 += chunk) {
      const int p1 = std::min(seq, p0 + chunk);
      std::vector<int> chunk_ids(ids.begin() + p0, ids.begin() + p1);
      h = embed_ids(chunk_ids);
      for (int layer = 0; layer < kLayers; ++layer) {
        auto& w = layer_ws[layer];
        if (!ablate_attn) {
          if ((layer + 1) % 4 == 0) {
            auto& cache = kv[layer];
            auto ah = gated_residual(h, w, "attn_hyper_connection");
            h = inject_streams(h, full_attention(ah.mixed, w, cache), ah.inject);
          } else {
            auto& state = gd[layer];
            if (layer == 1 && !ablate_ple) h = mx::add(h, ple(h, chunk_ids, w, state));
            auto ah = gated_residual(h, w, "attn_hyper_connection");
            h = inject_streams(h, gdn(ah.mixed, w, state), ah.inject);
          }
        }
        if (!ablate_moe) {
          auto mh = gated_residual(h, w, "mlp_hyper_connection");
          h = inject_streams(h, moe(mh.mixed, w), mh.inject);
        }
      }
      if (p1 < seq) { mx::eval(h); mx::clear_cache(); }
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double layer_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    std::cerr << "prefill_layers_ms " << layer_ms << "\n";

    // Final hyper-connection mixer (use_combine=False), then lm_head.
    Weights mixer;
    for (const auto& [k, v] : all) {
      if (!k.starts_with("model.hyper_connection_mixer.")) continue;
      mixer.map.emplace(k.substr(std::string("model.hyper_connection_mixer.").size()), v);
    }
    auto final_h = [&](mx::array x) {
      const int n = x.shape()[1];
      auto normed = group_rms_norm(x, mixer["hc_norm.weight"], kHidden);
      auto down = linear_q(mixer, "input_mix_weight_down", normed);
      auto low = mx::divide(mx::slice(down, {0, 0, 0}, {1, n, kLowRank}),
                            mx::array(static_cast<float>(kHC)));
      auto up = linear_q(mixer, "input_mix_weight_up", silu(low));
      auto gates = mx::reshape(mx::sigmoid(up), {1, n, kHC, kHidden});
      auto streams = mx::reshape(normed, {1, n, kHC, kHidden});
      return mx::mean(mx::multiply(gates, streams), 2, false);
    };
    Weights all_w;
    all_w.map = all;
    auto make_logits = [&](const mx::array& x) {
      return mx::astype(linear_q(all_w, "lm_head", x), mx::float32);
    };

    const int hseq = h.shape()[1];
    h = final_h(mx::slice(h, {0, hseq - 1, 0}, {1, hseq, kHC * kHidden}));
    auto last = mx::astype(make_logits(h), mx::float32);
    mx::eval(last);

    std::vector<int> generated;
    if (gen_tokens > 0) {
      auto argmax_of = [](const mx::array& l) {
        auto a = mx::argmax(mx::reshape(l, {kVocab}), -1);
        mx::eval(a);
        return a.item<int>();
      };
      generated.push_back(argmax_of(last));
      std::vector<mx::array> step_logits;
      if (!dump_logits_path.empty()) step_logits.push_back(mx::reshape(last, {kVocab}));
      const auto g0 = std::chrono::steady_clock::now();
      double build_ms = 0.0, eval_ms = 0.0;
      for (int t = 1; t < gen_tokens; ++t) {
        const auto b0 = std::chrono::steady_clock::now();
        auto x = embed_ids({generated.back()});
        for (int layer = 0; layer < kLayers; ++layer) {
          auto& w = layer_ws[layer];
          const auto p0 = std::chrono::steady_clock::now();
          if ((layer + 1) % 4 == 0) {
            auto& cache = kv[layer];
            if (!ablate_attn) {
              auto ah = gated_residual(x, w, "attn_hyper_connection");
              x = inject_streams(x, full_attention(ah.mixed, w, cache), ah.inject);
            }
          } else {
            auto& state = gd[layer];
            if (layer == 1 && !ablate_ple) x = mx::add(x, ple(x, {generated.back()}, w, state));
            if (!ablate_attn) {
              auto ah = gated_residual(x, w, "attn_hyper_connection");
              x = inject_streams(x, gdn(ah.mixed, w, state), ah.inject);
            }
          }
          if (profile) mx::eval(x);
          const auto p1 = std::chrono::steady_clock::now();
          if (!ablate_moe) {
            auto mh = gated_residual(x, w, "mlp_hyper_connection");
            x = inject_streams(x, moe(mh.mixed, w), mh.inject);
          }
          if (profile) mx::eval(x);
          const auto p2 = std::chrono::steady_clock::now();
          if (profile && t == 1) {
            std::cerr << "profile layer " << layer
                      << " attn_ms " << std::chrono::duration<double, std::milli>(p1 - p0).count()
                      << " mlp_ms " << std::chrono::duration<double, std::milli>(p2 - p1).count()
                      << "\n";
          }
        }
        auto lg = make_logits(final_h(x));
        const auto b1 = std::chrono::steady_clock::now();
        mx::eval(lg);
        if (!dump_logits_path.empty()) step_logits.push_back(mx::astype(mx::reshape(lg, {kVocab}), mx::float32));
        const auto b2 = std::chrono::steady_clock::now();
        build_ms += std::chrono::duration<double, std::milli>(b1 - b0).count();
        eval_ms += std::chrono::duration<double, std::milli>(b2 - b1).count();
        generated.push_back(argmax_of(lg));
      }
      const auto g1 = std::chrono::steady_clock::now();
      const double dec_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
      std::cerr << "decode_ms " << dec_ms << " decode_tps "
                << (generated.size() - 1) * 1000.0 / dec_ms
                << " build_ms " << build_ms << " eval_ms " << eval_ms << "\n";
      std::cout << "generated";
      for (int t : generated) std::cout << " " << t;
      std::cout << "\n";
      {
        auto ref_path = dir + "/decode_ref.safetensors";
        if (std::ifstream(ref_path).good()) {
          auto ref = mx::load_safetensors(ref_path).first.at("tokens");
          mx::eval(ref);
          int n = std::min<int>(8, std::min(ref.size(), generated.size()));
          bool match = true;
          const int* rt = ref.data<int>();
          for (int i = 0; i < n; ++i) match = match && (rt[i] == generated[i]);
          std::cout << "prefix_match " << match << " checked " << n << "\n";
          if (!match) return 1;
        }
      }
      if (!dump_logits_path.empty()) {
        auto stacked = mx::stack(step_logits);
        auto toks = mx::array(generated.begin(), mx::Shape{static_cast<int>(generated.size())}, mx::int32);
        mx::eval(stacked, toks);
        mx::save_safetensors(dump_logits_path,
            std::unordered_map<std::string, mx::array>{{"logits", stacked}, {"tokens", toks}});
        std::cerr << "dumped " << step_logits.size() << " steps to " << dump_logits_path << "\n";
      }
    }
    if (expected.first.find("logits") == expected.first.end()) return 0;
    const auto& exp = expected.first.at("logits");
    auto exp_slice = exp;
    if (exp.ndim() == 3) {
      const int eseq = exp.shape()[1];
      exp_slice = mx::slice(exp, {0, eseq - 1, 0}, {1, eseq, kVocab});
    }
    auto expf = mx::astype(exp_slice, mx::float32);
    mx::eval(expf);
    auto diff = mx::astype(mx::abs(mx::subtract(last, expf)), mx::float32);
    auto md = mx::max(diff, false); auto mn = mx::mean(diff, false);
    mx::eval(md, mn);
    const float* d = last.data<float>();
    std::vector<int> top(kVocab); std::iota(top.begin(), top.end(), 0);
    std::partial_sort(top.begin(), top.begin() + 5, top.end(), [&](int a, int b){ return d[a] > d[b]; });
    std::cout << "max_abs_diff " << md.item<float>() << " mean_abs_diff " << mn.item<float>() << " top5";
    for (int i = 0; i < 5; ++i) std::cout << " " << top[i];
    std::cout << "\n";
    return md.item<float>() < 0.25f ? 0 : 1;
  } catch (const std::exception& exc) {
    std::cerr << "qwen4-model: " << exc.what() << "\n";
    return 1;
  }
}
