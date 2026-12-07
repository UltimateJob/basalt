// Qwen4 decoder-layer test: full attention + hyper-connections + MoE.
// Supports a short prefill sequence (causal mask + partial RoPE).
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include <mlx/fast.h>
#include <mlx/io.h>
#include <mlx/mlx.h>

namespace mx = mlx::core;

namespace {
constexpr int kHidden = 2048;
constexpr int kHC = 4;
constexpr int kHeads = 16;
constexpr int kKVHeads = 2;
constexpr int kHeadDim = 256;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kMoeInter = 512;
constexpr int kSharedInter = 512;
constexpr int kLowRank = 256;
constexpr int kRotaryDim = 64;  // head_dim 256 * partial_rotary_factor 0.25
constexpr float kRopeTheta = 10000000.0f;
constexpr float kEps = 1e-6f;
constexpr float kScale = 1.0f / 16.0f;

struct Weights {
  std::unordered_map<std::string, mx::array> map;
  const mx::array& operator[](const std::string& name) const {
    auto it = map.find(name);
    if (it == map.end()) throw std::runtime_error("missing weight: " + name);
    return it->second;
  }
};

mx::array linear(const mx::array& x, const mx::array& w) {
  return mx::matmul(x, mx::transpose(w));
}
auto silu_fn = mx::compile([](const std::vector<mx::array>& v) {
  auto x = v[0];
  return std::vector<mx::array>{mx::multiply(x, mx::sigmoid(x))};
}, true);
auto softplus_fn = mx::compile([](const std::vector<mx::array>& v) {
  auto x = v[0];
  return std::vector<mx::array>{mx::logaddexp(x, mx::zeros_like(x))};
}, true);
mx::array silu(const mx::array& x) { return silu_fn({x})[0]; }

mx::array group_rms_norm(
    const mx::array& x, const mx::array& weight, int group, float eps) {
  auto shape = x.shape();
  const int seq = shape[1];
  auto reshaped = mx::reshape(x, {1, seq, shape[2] / group, group});
  auto normed = mx::fast::rms_norm(reshaped, std::nullopt, eps);
  normed = mx::reshape(normed, shape);
  return mx::multiply(normed, weight);
}
mx::array rms_norm(const mx::array& x, const mx::array& weight) {
  return mx::fast::rms_norm(x, weight, kEps);
}

struct Hyper { mx::array mixed; mx::array inject; };

struct KVCache {
  mx::array keys = mx::zeros({1, kKVHeads, 0, kHeadDim}, mx::bfloat16);
  mx::array values = mx::zeros({1, kKVHeads, 0, kHeadDim}, mx::bfloat16);
  int offset = 0;
};

Hyper gated_residual(const mx::array& hyper, const Weights& w, const std::string& prefix) {
  const int seq = hyper.shape()[1];
  auto normed = group_rms_norm(hyper, w[prefix + ".hc_norm.weight"], kHidden, kEps);
  auto down = linear(normed, w[prefix + ".input_mix_weight_down.weight"]);
  auto low = mx::slice(down, {0, 0, 0}, {1, seq, kLowRank});
  low = mx::divide(low, mx::array(static_cast<float>(kHC), low.dtype()));
  auto up = linear(silu(low), w[prefix + ".input_mix_weight_up.weight"]);
  auto gates = mx::reshape(mx::sigmoid(up), {1, seq, kHC, kHidden});
  auto streams = mx::reshape(normed, {1, seq, kHC, kHidden});
  auto mixed = mx::mean(mx::multiply(gates, streams), 2, false);
  auto inject = mx::slice(down, {0, 0, kLowRank}, {1, seq, kLowRank + kHC});
  inject = mx::multiply(
      mx::sigmoid(mx::divide(inject, mx::array(static_cast<float>(kHC), inject.dtype()))), mx::array(2.0f, inject.dtype()));
  return {mixed, inject};
}

mx::array inject_streams(const mx::array& hyper, const mx::array& x, const mx::array& inject) {
  const int seq = hyper.shape()[1];
  auto scaled = mx::multiply(
      mx::reshape(x, {1, seq, 1, kHidden}), mx::reshape(inject, {1, seq, kHC, 1}));
  return mx::add(hyper, mx::reshape(scaled, {1, seq, kHC * kHidden}));
}

std::vector<int> top_k(const mx::array& logits, int k) {
  auto flat = mx::reshape(logits, {kExperts});
  mx::eval(flat);
  const float* data = flat.data<float>();
  std::vector<int> idx(kExperts);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return data[a] > data[b]; });
  idx.resize(k);
  return idx;
}

mx::array attention(const mx::array& x, const Weights& w, KVCache& cache) {
  const int seq = x.shape()[1];
  auto qg = mx::reshape(linear(x, w["self_attn.q_proj.weight"]),
                        {1, seq, kHeads, 2 * kHeadDim});
  auto q = mx::slice(qg, {0, 0, 0, 0}, {1, seq, kHeads, kHeadDim});
  auto gate = mx::slice(qg, {0, 0, 0, kHeadDim}, {1, seq, kHeads, 2 * kHeadDim});
  q = mx::transpose(rms_norm(q, w["self_attn.q_norm.weight"]), {0, 2, 1, 3});

  auto k = mx::reshape(linear(x, w["self_attn.k_proj.weight"]),
                       {1, seq, kKVHeads, kHeadDim});
  k = mx::transpose(rms_norm(k, w["self_attn.k_norm.weight"]), {0, 2, 1, 3});
  auto v = mx::reshape(linear(x, w["self_attn.v_proj.weight"]),
                       {1, seq, kKVHeads, kHeadDim});
  v = mx::transpose(v, {0, 2, 1, 3});

  q = mx::fast::rope(q, kRotaryDim, false, kRopeTheta, 1.0f, cache.offset);
  k = mx::fast::rope(k, kRotaryDim, false, kRopeTheta, 1.0f, cache.offset);

  if (cache.offset == 0) {
    cache.keys = k;
    cache.values = v;
  } else {
    cache.keys = mx::concatenate({cache.keys, k}, 2);
    cache.values = mx::concatenate({cache.values, v}, 2);
  }
  cache.offset += seq;
  const char* mask = seq > 1 ? "causal" : "";
  auto out = mx::fast::scaled_dot_product_attention(
      q, cache.keys, cache.values, kScale, -1, mask);
  out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {1, seq, kHeads * kHeadDim});
  gate = mx::reshape(gate, {1, seq, kHeads * kHeadDim});
  return linear(mx::multiply(out, mx::sigmoid(gate)), w["self_attn.o_proj.weight"]);
}

mx::array moe_token(const mx::array& x, const Weights& w) {
  auto logits = mx::astype(
      mx::matmul(mx::astype(x, mx::float32), mx::transpose(w["mlp.gate.weight"])),
      mx::float32);
  auto idx = top_k(logits, kTopK);
  auto flat = mx::reshape(logits, {kExperts});
  mx::eval(flat);
  const float* data = flat.data<float>();
  float maxv = -1e30f;
  for (int e : idx) maxv = std::max(maxv, data[e]);
  std::vector<float> weight(kTopK);
  float denom = 0.0f;
  for (int i = 0; i < kTopK; ++i) {
    weight[i] = std::exp(data[idx[i]] - maxv);
    denom += weight[i];
  }
  for (float& v : weight) v /= denom;

  mx::array out = mx::zeros({1, 1, kHidden}, mx::float32);
  for (int i = 0; i < kTopK; ++i) {
    int e = idx[i];
    auto g = mx::matmul(x, mx::transpose(mx::take(w["mlp.switch_mlp.gate_proj.weight"], e, 0)));
    auto u = mx::matmul(x, mx::transpose(mx::take(w["mlp.switch_mlp.up_proj.weight"], e, 0)));
    auto act = mx::multiply(silu(g), u);
    auto down = mx::matmul(act, mx::transpose(mx::take(w["mlp.switch_mlp.down_proj.weight"], e, 0)));
    out = mx::add(out, mx::multiply(mx::astype(down, mx::float32), mx::array(weight[i])));
  }
  auto sg = mx::matmul(x, mx::transpose(w["mlp.shared_expert.gate_proj.weight"]));
  auto su = mx::matmul(x, mx::transpose(w["mlp.shared_expert.up_proj.weight"]));
  auto sact = mx::multiply(silu(sg), su);
  auto sdown = mx::matmul(sact, mx::transpose(w["mlp.shared_expert.down_proj.weight"]));
  auto sgate = mx::sigmoid(mx::matmul(x, mx::transpose(w["mlp.shared_expert_gate.weight"])));
  auto experts_out = mx::astype(out, x.dtype());
  return mx::add(experts_out, mx::multiply(sgate, sdown));
}

mx::array moe(const mx::array& x, const Weights& w) {
  const int seq = x.shape()[1];
  std::vector<mx::array> parts;
  parts.reserve(seq);
  for (int s = 0; s < seq; ++s) {
    parts.push_back(moe_token(mx::slice(x, {0, s, 0}, {1, s + 1, kHidden}), w));
  }
  return mx::concatenate(parts, 1);
}

double max_abs(const mx::array& a, const mx::array& b) {
  auto diff = mx::astype(mx::abs(mx::subtract(a, b)), mx::float32);
  auto m = mx::max(diff, false);
  mx::eval(m);
  return m.item<float>();
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "tests/qwen4/layer3_seq8";
  try {
    auto weights_pair = mx::load_safetensors(dir + "/weights.safetensors");
    Weights w{std::move(weights_pair.first)};
    auto input_pair = mx::load_safetensors(dir + "/input.safetensors");
    auto expected_pair = mx::load_safetensors(dir + "/expected.safetensors");
    auto h = input_pair.first.at("hidden");
    auto expected = expected_pair.first.at("hidden");
    mx::eval(h, expected);

    KVCache cache;
    auto ah = gated_residual(h, w, "attn_hyper_connection");
    h = inject_streams(h, attention(ah.mixed, w, cache), ah.inject);
    auto mh = gated_residual(h, w, "mlp_hyper_connection");
    h = inject_streams(h, moe(mh.mixed, w), mh.inject);
    mx::eval(h);

    auto diff = mx::astype(mx::abs(mx::subtract(h, expected)), mx::float32);
    auto max_diff = mx::max(diff, false);
    auto mean_diff = mx::mean(diff, false);
    mx::eval(max_diff, mean_diff);
    const float prefill_max = max_diff.item<float>();
    const float prefill_mean = mean_diff.item<float>();
    std::cout << "seq " << h.shape()[1]
              << " prefill_max " << prefill_max
              << " prefill_mean " << prefill_mean << "\n";

    bool numbered = std::ifstream(dir + "/decode_input_0.safetensors").good();
    bool single = std::ifstream(dir + "/decode_input.safetensors").good();
    int steps = numbered ? 4 : (single ? 1 : 0);
    float worst_decode = 0.0f;
    for (int step = 0; step < steps; ++step) {
      const std::string suffix = numbered ? "_" + std::to_string(step) : "";
      auto decode_input = mx::load_safetensors(dir + "/decode_input" + suffix + ".safetensors");
      auto decode_expected = mx::load_safetensors(dir + "/decode_expected" + suffix + ".safetensors");
      auto dh = decode_input.first.at("hidden");
      auto de = decode_expected.first.at("hidden");
      mx::eval(dh, de);
      auto dah = gated_residual(dh, w, "attn_hyper_connection");
      dh = inject_streams(dh, attention(dah.mixed, w, cache), dah.inject);
      auto dmh = gated_residual(dh, w, "mlp_hyper_connection");
      dh = inject_streams(dh, moe(dmh.mixed, w), dmh.inject);
      mx::eval(dh);
      auto ddiff = mx::astype(mx::abs(mx::subtract(dh, de)), mx::float32);
      auto dmax = mx::max(ddiff, false);
      auto dmean = mx::mean(ddiff, false);
      mx::eval(dmax, dmean);
      worst_decode = std::max(worst_decode, dmax.item<float>());
      std::cout << "decode " << step << " max_abs_diff " << dmax.item<float>()
                << " mean_abs_diff " << dmean.item<float>() << "\n";
    }
    const bool ok = prefill_max < (h.shape()[1] == 1 ? 0.05f : 0.08f)
        && worst_decode < 0.08f;
    return ok ? 0 : 1;
  } catch (const std::exception& exc) {
    std::cerr << "qwen4-layer: " << exc.what() << "\n";
    return 1;
  }
}
