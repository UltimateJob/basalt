// Standalone Qwen4 decoder-layer 3 test:
// full attention + hyper-connections + MoE, compared to a Python reference.
#include <algorithm>
#include <cmath>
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
constexpr float kEps = 1e-6f;
constexpr float kScale = 1.0f / 16.0f;  // 1/sqrt(256)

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

mx::array silu(const mx::array& x) {
  return mx::multiply(x, mx::sigmoid(x));
}

mx::array group_rms_norm(
    const mx::array& x, const mx::array& weight, int group, float eps) {
  auto shape = x.shape();
  auto reshaped = mx::reshape(x, {1, 1, shape[shape.size() - 1] / group, group});
  auto normed = mx::fast::rms_norm(reshaped, std::nullopt, eps);
  normed = mx::reshape(normed, shape);
  return mx::multiply(normed, weight);
}

mx::array rms_norm(const mx::array& x, const mx::array& weight) {
  return mx::fast::rms_norm(x, weight, kEps);
}

struct Hyper {
  mx::array mixed;
  mx::array inject;
};

Hyper gated_residual(const mx::array& hyper, const Weights& w, const std::string& prefix) {
  auto normed = group_rms_norm(hyper, w[prefix + ".hc_norm.weight"], kHidden, kEps);
  auto down = linear(normed, w[prefix + ".input_mix_weight_down.weight"]);
  auto low = mx::slice(down, {0, 0, 0}, {1, 1, kLowRank});
  low = mx::multiply(low, mx::array(1.0f / kHC));
  auto up = linear(silu(low), w[prefix + ".input_mix_weight_up.weight"]);
  auto gates = mx::reshape(mx::sigmoid(up), {1, 1, kHC, kHidden});
  auto streams = mx::reshape(normed, {1, 1, kHC, kHidden});
  auto mixed = mx::mean(mx::multiply(gates, streams), 2, false);
  auto inject = mx::slice(down, {0, 0, kLowRank}, {1, 1, kLowRank + kHC});
  inject = mx::multiply(mx::sigmoid(mx::multiply(inject, mx::array(1.0f / kHC))), mx::array(2.0f));
  return {mixed, inject};
}

mx::array inject_streams(const mx::array& hyper, const mx::array& x, const mx::array& inject) {
  auto scaled = mx::multiply(
      mx::reshape(x, {1, 1, 1, kHidden}), mx::reshape(inject, {1, 1, kHC, 1}));
  return mx::add(hyper, mx::reshape(scaled, {1, 1, kHC * kHidden}));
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

mx::array attention(const mx::array& x, const Weights& w) {
  auto qg = linear(x, w["self_attn.q_proj.weight"]);
  qg = mx::reshape(qg, {1, 1, kHeads, 2 * kHeadDim});
  auto q = mx::slice(qg, {0, 0, 0, 0}, {1, 1, kHeads, kHeadDim});
  auto gate = mx::slice(qg, {0, 0, 0, kHeadDim}, {1, 1, kHeads, 2 * kHeadDim});
  q = rms_norm(q, w["self_attn.q_norm.weight"]);
  q = mx::transpose(q, {0, 2, 1, 3});

  auto k = mx::reshape(linear(x, w["self_attn.k_proj.weight"]), {1, 1, kKVHeads, kHeadDim});
  k = rms_norm(k, w["self_attn.k_norm.weight"]);
  k = mx::transpose(k, {0, 2, 1, 3});
  auto v = mx::reshape(linear(x, w["self_attn.v_proj.weight"]), {1, 1, kKVHeads, kHeadDim});
  v = mx::transpose(v, {0, 2, 1, 3});

  // Position 0: RoPE is the identity. The indexer returns None for a 1-token KV.
  auto out = mx::fast::scaled_dot_product_attention(q, k, v, kScale);
  out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {1, 1, kHeads * kHeadDim});
  gate = mx::reshape(gate, {1, 1, kHeads * kHeadDim});
  return linear(mx::multiply(out, mx::sigmoid(gate)), w["self_attn.o_proj.weight"]);
}

mx::array moe(const mx::array& x, const Weights& w) {
  auto logits = mx::matmul(
      mx::astype(x, mx::float32),
      mx::transpose(w["mlp.gate.weight"]));
  auto idx = top_k(logits, kTopK);
  auto logits_flat = mx::reshape(logits, {kExperts});
  mx::eval(logits_flat);
  const float* logit_data = logits_flat.data<float>();
  float max_logit = -1e30f;
  for (int e : idx) max_logit = std::max(max_logit, logit_data[e]);
  float denom = 0.0f;
  std::vector<float> gate_w(kTopK);
  for (int i = 0; i < kTopK; ++i) {
    gate_w[i] = std::exp(logit_data[idx[i]] - max_logit);
    denom += gate_w[i];
  }
  for (float& v : gate_w) v /= denom;

  mx::array out = mx::zeros({1, 1, kHidden}, mx::float32);
  for (int i = 0; i < kTopK; ++i) {
    const int e = idx[i];
    auto g = mx::matmul(
        x, mx::transpose(mx::take(w["mlp.switch_mlp.gate_proj.weight"], e, 0)));
    auto u = mx::matmul(
        x, mx::transpose(mx::take(w["mlp.switch_mlp.up_proj.weight"], e, 0)));
    auto act = mx::multiply(silu(g), u);
    auto down = mx::matmul(
        act, mx::transpose(mx::take(w["mlp.switch_mlp.down_proj.weight"], e, 0)));
    out = mx::add(out, mx::multiply(mx::astype(down, mx::float32), mx::array(gate_w[i])));
  }

  auto sg = mx::matmul(x, mx::transpose(w["mlp.shared_expert.gate_proj.weight"]));
  auto su = mx::matmul(x, mx::transpose(w["mlp.shared_expert.up_proj.weight"]));
  auto sact = mx::multiply(silu(sg), su);
  auto sdown = mx::matmul(sact, mx::transpose(w["mlp.shared_expert.down_proj.weight"]));
  auto sgate = mx::sigmoid(mx::matmul(x, mx::transpose(w["mlp.shared_expert_gate.weight"])));
  out = mx::add(out, mx::multiply(mx::astype(sdown, mx::float32), sgate));
  return mx::astype(out, mx::bfloat16);
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "tests/qwen4/layer3";
  try {
    auto weights_pair = mx::load_safetensors(dir + "/weights.safetensors");
    Weights w{std::move(weights_pair.first)};
    auto input_pair = mx::load_safetensors(dir + "/input.safetensors");
    auto expected_pair = mx::load_safetensors(dir + "/expected.safetensors");
    auto h = input_pair.first.at("hidden");
    auto expected = expected_pair.first.at("hidden");
    mx::eval(h, expected);

    auto ah = gated_residual(h, w, "attn_hyper_connection");
    auto attn_out = attention(ah.mixed, w);
    h = inject_streams(h, attn_out, ah.inject);

    auto mh = gated_residual(h, w, "mlp_hyper_connection");
    auto mlp_out = moe(mh.mixed, w);
    h = inject_streams(h, mlp_out, mh.inject);

    mx::eval(h);
    auto diff = mx::astype(mx::abs(mx::subtract(h, expected)), mx::float32);
    mx::eval(diff);
    auto max_diff = mx::max(diff, false);
    auto mean_diff = mx::mean(diff, false);
    mx::eval(max_diff, mean_diff);
    std::cout << "max_abs_diff " << max_diff.item<float>()
              << " mean_abs_diff " << mean_diff.item<float>() << "\n";
    return max_diff.item<float>() < 0.05f ? 0 : 1;
  } catch (const std::exception& exc) {
    std::cerr << "qwen4-layer: " << exc.what() << "\n";
    return 1;
  }
}
