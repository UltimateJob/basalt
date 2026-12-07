// Qwen4 decoder-layer test: full attention + hyper-connections + MoE.
// Supports a short prefill sequence (causal mask + partial RoPE).
#include <algorithm>
#include <cmath>
#include <cstring>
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
constexpr int kKeyDim = 16 * 128;
constexpr int kValueDim = 32 * 128;
constexpr int kConvDim = 2 * kKeyDim + kValueDim;
constexpr int kConvKernel = 4;
constexpr int kPleDim = 2048;
constexpr int kPleHeads = 16;
constexpr int kPleHeadDim = 128;
constexpr int kPleConv = 9;
constexpr int kEos = 248044;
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

struct GDNState {
  mx::array conv = mx::zeros({1, kConvKernel - 1, kConvDim}, mx::bfloat16);
  std::optional<mx::array> recurrent;
  mx::array ple_conv = mx::zeros({1, kPleConv, kHC * kHidden}, mx::bfloat16);
  std::vector<int> history{eos_placeholder(), eos_placeholder()};
  static int eos_placeholder() { return 248044; }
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

mx::array ple_layer(
    const mx::array& hidden, const std::vector<int>& ids,
    const Weights& w, GDNState& state) {
  const int seq = hidden.shape()[1];
  std::vector<int> hist;
  hist.reserve(seq + 2);
  hist.push_back(state.history[0]);
  hist.push_back(state.history[1]);
  hist.insert(hist.end(), ids.begin(), ids.end());

  std::vector<std::vector<int>> rows(kPleHeads, std::vector<int>(seq));
  for (int i = 0; i < seq; ++i) {
    int64_t t0 = hist[i + 2];
    int64_t t1 = hist[i + 1];
    int64_t t2 = (t1 == kEos) ? kEos : hist[i];
    int64_t mixed = t0 * kPleMults[0];
    mixed ^= t1 * kPleMults[1];
    for (int h = 0; h < 8; ++h) rows[h][i] = static_cast<int>(mixed % kPleSizes[h]);
    mixed ^= t2 * kPleMults[2];
    for (int h = 0; h < 8; ++h) rows[8 + h][i] = static_cast<int>(mixed % kPleSizes[8 + h]);
  }
  state.history[0] = hist[hist.size() - 2];
  state.history[1] = hist.back();

  std::vector<mx::array> parts;
  parts.reserve(kPleHeads);
  for (int h = 0; h < kPleHeads; ++h) {
    auto index = mx::array(rows[h].begin(), mx::Shape{seq}, mx::int32);
    const std::string base = "ple.ple_embedding.ngram_embedding." + std::to_string(h);
    auto qw = mx::take(w[base + ".weight"], index, 0);
    auto qs = mx::take(w[base + ".scales"], index, 0);
    auto qb = mx::take(w[base + ".biases"], index, 0);
    auto emb = mx::dequantize(
        qw, qs, qb, 64, 4, "affine", std::nullopt, mx::bfloat16);
    parts.push_back(mx::reshape(emb, {1, seq, kPleHeadDim}));
  }
  auto emb = mx::concatenate(parts, 2);

  auto key = group_rms_norm(
      linear(emb, w["ple.key_proj.weight"]), w["ple.norm_key.weight"], kPleDim, kEps);
  auto value = linear(emb, w["ple.value_proj.weight"]);
  auto query = group_rms_norm(hidden, w["ple.norm_query.weight"], kPleDim, kEps);

  auto key4 = mx::reshape(key, {1, seq, kHC, kPleDim});
  auto query4 = mx::reshape(query, {1, seq, kHC, kPleDim});
  auto gate = mx::sum(mx::multiply(key4, query4), 3, true);
  gate = mx::multiply(gate, mx::array(1.0f / std::sqrt(static_cast<float>(kPleDim)), gate.dtype()));
  gate = mx::multiply(
      mx::sqrt(mx::maximum(mx::abs(gate), mx::array(1e-6f, gate.dtype()))), mx::sign(gate));
  auto gated = mx::multiply(mx::sigmoid(gate), mx::reshape(value, {1, seq, 1, kPleDim}));
  gated = mx::reshape(gated, {1, seq, kHC * kHidden});

  auto conv_in = mx::concatenate({state.ple_conv, gated}, 1);
  auto normed = group_rms_norm(conv_in, w["ple.norm_conv.weight"], kPleDim, kEps);
  auto conv = mx::conv1d(
      normed, w["ple.conv1d.weight"], 1, 0, 3, kHC * kHidden);
  conv = silu(conv);
  const int total = conv_in.shape()[1];
  state.ple_conv = mx::slice(
      conv_in, {0, total - kPleConv, 0}, {1, total, kHC * kHidden});
  return mx::add(gated, conv);
}

mx::array gdn(const mx::array& x, const Weights& w, GDNState& state) {
  const int seq = x.shape()[1];
  auto mixed = linear(x, w["linear_attn.in_proj_qkv.weight"]);
  auto z = mx::reshape(linear(x, w["linear_attn.in_proj_z.weight"]), {1, seq, 32, 128});
  auto b = linear(x, w["linear_attn.in_proj_b.weight"]);
  auto a = linear(x, w["linear_attn.in_proj_a.weight"]);

  auto conv_in = mx::concatenate({state.conv, mixed}, 1);
  auto conv = mx::conv1d(
      conv_in, w["linear_attn.conv1d.weight"], 1, 0, 1, kConvDim);
  conv = silu(conv);
  const int total = conv_in.shape()[1];
  state.conv = mx::slice(
      conv_in, {0, total - (kConvKernel - 1), 0}, {1, total, kConvDim});

  auto q = mx::slice(conv, {0, 0, 0}, {1, seq, kKeyDim});
  auto k = mx::slice(conv, {0, 0, kKeyDim}, {1, seq, 2 * kKeyDim});
  auto v = mx::slice(conv, {0, 0, 2 * kKeyDim}, {1, seq, kConvDim});
  q = mx::reshape(q, {1, seq, 16, 128});
  k = mx::reshape(k, {1, seq, 16, 128});
  v = mx::reshape(v, {1, seq, 32, 128});

  const float inv_scale = 1.0f / std::sqrt(128.0f);
  const float rms_eps = kEps * inv_scale * inv_scale;
  q = mx::multiply(mx::fast::rms_norm(q, std::nullopt, rms_eps),
                   mx::array(inv_scale * inv_scale, q.dtype()));
  k = mx::multiply(mx::fast::rms_norm(k, std::nullopt, rms_eps),
                   mx::array(inv_scale, k.dtype()));

  auto g = mx::exp(mx::negative(mx::multiply(
      mx::exp(mx::astype(w["linear_attn.A_log"], mx::float32)),
      softplus_fn({mx::add(a, w["linear_attn.dt_bias"])})[0])));
  auto beta = mx::sigmoid(b);
  auto result = mx::fast::gated_delta_update(
      q, k, v, g, beta, state.recurrent, std::nullopt);
  auto y = result[0];
  state.recurrent = result[1];
  auto gate = mx::sigmoid(mx::astype(z, mx::float32));
  y = mx::astype(
      mx::multiply(mx::fast::rms_norm(y, w["linear_attn.norm.weight"], kEps), gate),
      mx::bfloat16);
  return linear(mx::reshape(y, {1, seq, kValueDim}), w["linear_attn.out_proj.weight"]);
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

    GDNState cache;
    auto intermediate_file = dir + "/intermediates.safetensors";
    std::unordered_map<std::string, mx::array> intermediate_map;
    {
      std::ifstream f(intermediate_file);
      if (f.good()) intermediate_map = mx::load_safetensors(intermediate_file).first;
    }
    auto compare = [&](const char* name, const mx::array& value) {
      auto it = intermediate_map.find(name);
      if (it == intermediate_map.end()) return;
      auto d = mx::astype(mx::abs(mx::subtract(value, it->second)), mx::float32);
      auto md = mx::max(d, false); auto mn = mx::mean(d, false); mx::eval(md, mn);
      std::cerr << name << " max " << md.item<float>() << " mean " << mn.item<float>() << "\n";
    };
    auto ids_tensor = input_pair.first.at("ids");
    mx::eval(ids_tensor);
    std::vector<int> ids(ids_tensor.size());
    std::memcpy(ids.data(), ids_tensor.data<int>(), ids.size() * sizeof(int));
    if (w.map.contains("ple.key_proj.weight")) {
      h = mx::add(h, ple_layer(h, ids, w, cache));
    }
    std::unordered_map<std::string, mx::array> hyper_map;
    {
      std::ifstream f(dir + "/hyper_intermediate.safetensors");
      if (f.good()) hyper_map = mx::load_safetensors(dir + "/hyper_intermediate.safetensors").first;
    }
    auto hyper_cmp = [&](const char* name, const mx::array& v) {
      auto it = hyper_map.find(name);
      if (it == hyper_map.end()) return;
      auto d = mx::astype(mx::abs(mx::subtract(v, it->second)), mx::float32);
      auto md = mx::max(d, false); auto mn = mx::mean(d, false); mx::eval(md, mn);
      std::cerr << "hyper " << name << " max " << md.item<float>() << " mean " << mn.item<float>() << "\n";
    };
    const int seq = h.shape()[1];
    auto normed = group_rms_norm(h, w["attn_hyper_connection.hc_norm.weight"], kHidden, kEps);
    hyper_cmp("normed", normed);
    auto down = linear(normed, w["attn_hyper_connection.input_mix_weight_down.weight"]);
    hyper_cmp("down", down);
    auto low = mx::divide(mx::slice(down,{0,0,0},{1,seq,256}), mx::array(static_cast<float>(kHC), down.dtype()));
    hyper_cmp("low", low);
    auto sig = mx::astype(mx::sigmoid(mx::astype(low, mx::float32)), mx::bfloat16);
    hyper_cmp("sig", sig);
    auto raw = mx::multiply(low, sig); hyper_cmp("raw", raw);
    auto low_c = mx::contiguous(low);
    auto ww = silu(low_c); hyper_cmp("w", ww);
    auto wraw = mx::multiply(low_c, mx::sigmoid(low_c)); hyper_cmp("wraw", wraw);
    auto up = linear(ww, w["attn_hyper_connection.input_mix_weight_up.weight"]); hyper_cmp("up", up);
    auto ah = gated_residual(h, w, "attn_hyper_connection");
    if (argc > 2) {
      std::unordered_map<std::string, mx::array> dump{
          {"normed", normed}, {"down", down}, {"low", low}, {"w", ww},
          {"up", up}, {"mixed", ah.mixed}, {"inject", ah.inject}};
      mx::save_safetensors(argv[2], dump);
    }
    hyper_cmp("mixed", ah.mixed);
    hyper_cmp("inject", ah.inject);
    auto gdn_out = gdn(ah.mixed, w, cache);
    compare("gdn", gdn_out);
    h = inject_streams(h, gdn_out, ah.inject);
    compare("h2", h);
    auto mh = gated_residual(h, w, "mlp_hyper_connection");
    compare("mlp_hc", mh.mixed);
    auto moe_out = moe(mh.mixed, w);
    compare("moe", moe_out);
    h = inject_streams(h, moe_out, mh.inject);
    compare("h3", h);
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
      auto decode_ids_tensor = decode_input.first.at("ids");
      mx::eval(dh, de, decode_ids_tensor);
      std::vector<int> decode_ids(decode_ids_tensor.size());
      std::memcpy(decode_ids.data(), decode_ids_tensor.data<int>(), decode_ids.size() * sizeof(int));
      if (w.map.contains("ple.key_proj.weight")) {
        dh = mx::add(dh, ple_layer(dh, decode_ids, w, cache));
      }
      auto dah = gated_residual(dh, w, "attn_hyper_connection");
      dh = inject_streams(dh, gdn(dah.mixed, w, cache), dah.inject);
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
