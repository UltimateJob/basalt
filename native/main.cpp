// Basalt Native: a small, config-driven transformer runtime on MLX's Metal
// backend. This is the first graph/runtime milestone; kernels can later be
// replaced one op at a time without changing the model code.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <mlx/fast.h>
#include <mlx/io.h>
#include <mlx/mlx.h>

#include "basalt/version.hpp"

namespace mx = mlx::core;

namespace {

struct Config {
  int hidden = 896;
  int layers = 24;
  int heads = 14;
  int kv_heads = 2;
  int head_dim = 64;
  int intermediate = 4864;
  int vocab = 151936;
  int max_seq = 512;
  float eps = 1e-6f;
  float rope_theta = 1000000.0f;
  int quant_group = 64;
  int quant_bits = 4;
};

Config load_config(const std::string& path) {
  Config cfg;
  std::ifstream file(path);
  if (!file) {
    return cfg;
  }
  std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  auto number = [&](const std::string& key, double fallback) {
    auto pos = text.find("\"" + key + "\"");
    if (pos == std::string::npos) return fallback;
    pos = text.find(':', pos);
    if (pos == std::string::npos) return fallback;
    const char* begin = text.c_str() + pos + 1;
    char* end = nullptr;
    double value = std::strtod(begin, &end);
    return end == begin ? fallback : value;
  };
  cfg.hidden = static_cast<int>(number("hidden_size", cfg.hidden));
  cfg.layers = static_cast<int>(number("num_hidden_layers", cfg.layers));
  cfg.heads = static_cast<int>(number("num_attention_heads", cfg.heads));
  cfg.kv_heads = static_cast<int>(number("num_key_value_heads", cfg.heads));
  cfg.intermediate = static_cast<int>(number("intermediate_size", cfg.intermediate));
  cfg.vocab = static_cast<int>(number("vocab_size", cfg.vocab));
  cfg.eps = static_cast<float>(number("rms_norm_eps", cfg.eps));
  cfg.rope_theta = static_cast<float>(number("rope_theta", cfg.rope_theta));
  cfg.head_dim = static_cast<int>(number("head_dim", cfg.hidden / cfg.heads));
  cfg.quant_group = static_cast<int>(number("group_size", cfg.quant_group));
  cfg.quant_bits = static_cast<int>(number("bits", cfg.quant_bits));
  return cfg;
}

struct Cache {
  mx::array keys;
  mx::array values;
};

struct QLinear {
  mx::array weight;
  mx::array scales;
  mx::array biases;
};

bool ends_with(const std::string& value, const std::string& suffix) {
  return value.size() >= suffix.size() &&
      value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

class Qwen2Runtime {
 public:
  explicit Qwen2Runtime(std::string model_path, Config config)
      : path_(std::move(model_path)),
        cfg_(config),
        embed_(mx::zeros({1}, mx::bfloat16)),
        final_norm_(mx::zeros({1}, mx::bfloat16)) {
    auto loaded = mx::load_safetensors(path_ + "/model.safetensors");
    weights_ = std::move(loaded.first);
    if (!weights_.contains("model.embed_tokens.weight")) {
      throw std::runtime_error("missing model.embed_tokens.weight");
    }
    quantized_ = weights_.contains("model.embed_tokens.scales");
    dtype_ = quantized_ ? mx::float16 : mx::bfloat16;
    if (quantized_) {
      load_quantized();
    } else {
      embed_ = weights_.at("model.embed_tokens.weight");
      final_norm_ = weights_.at("model.norm.weight");
      for (int i = 0; i < cfg_.layers; ++i) {
        pack_layer(i);
      }
    }
    for (int i = 0; i < cfg_.layers; ++i) {
      caches_.push_back(make_cache());
    }
  }

  mx::array forward_token(const mx::array& token, int pos, bool want_logits) {
    auto x = mx::take(embed_, token, 0);
    x = mx::reshape(x, {1, cfg_.hidden});

    for (int layer = 0; layer < cfg_.layers; ++layer) {
      const std::string prefix = "model.layers." + std::to_string(layer);
      auto residual = x;
      auto h = mx::fast::rms_norm(
          x, std::optional<mx::array>(weight(prefix + ".input_layernorm.weight")), cfg_.eps);

      auto qkv = linear(prefix + ".qkv", h);
      const int q_width = cfg_.heads * cfg_.head_dim;
      const int kv_width = cfg_.kv_heads * cfg_.head_dim;
      auto q = mx::slice(qkv, {0, 0}, {1, q_width});
      auto k = mx::slice(qkv, {0, q_width}, {1, q_width + kv_width});
      auto v = mx::slice(
          qkv, {0, q_width + kv_width}, {1, q_width + 2 * kv_width});
      q = mx::reshape(q, {1, cfg_.heads, 1, cfg_.head_dim});
      k = mx::reshape(k, {1, cfg_.kv_heads, 1, cfg_.head_dim});
      v = mx::reshape(v, {1, cfg_.kv_heads, 1, cfg_.head_dim});

      q = mx::fast::rope(q, cfg_.head_dim, false, cfg_.rope_theta, 1.0f, pos);
      k = mx::fast::rope(k, cfg_.head_dim, false, cfg_.rope_theta, 1.0f, pos);

      auto& cache = caches_[layer];
      cache.keys = mx::slice_update(
          cache.keys, k, {0, 0, pos, 0}, {1, cfg_.kv_heads, pos + 1, cfg_.head_dim});
      cache.values = mx::slice_update(
          cache.values, v, {0, 0, pos, 0}, {1, cfg_.kv_heads, pos + 1, cfg_.head_dim});

      auto keys = mx::slice(
          cache.keys, {0, 0, 0, 0}, {1, cfg_.kv_heads, pos + 1, cfg_.head_dim});
      auto values = mx::slice(
          cache.values, {0, 0, 0, 0}, {1, cfg_.kv_heads, pos + 1, cfg_.head_dim});

      const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
      auto attn = mx::fast::scaled_dot_product_attention(
          q, keys, values, scale, -1, "", {}, std::nullopt, true);
      attn = mx::reshape(attn, {1, cfg_.heads * cfg_.head_dim});
      auto o = linear(prefix + ".self_attn.o_proj", attn);
      x = mx::add(o, residual);

      residual = x;
      h = mx::fast::rms_norm(
          x,
          std::optional<mx::array>(weight(prefix + ".post_attention_layernorm.weight")),
          cfg_.eps);
      auto gate_up = linear(prefix + ".gate_up", h);
      auto gate = mx::slice(gate_up, {0, 0}, {1, cfg_.intermediate});
      auto up = mx::slice(
          gate_up, {0, cfg_.intermediate}, {1, 2 * cfg_.intermediate});
      auto act = mx::multiply(mx::multiply(gate, mx::sigmoid(gate)), up);
      auto down = linear(prefix + ".mlp.down_proj", act);
      x = mx::add(down, residual);
    }

    if (!want_logits) {
      for (auto& cache : caches_) {
        cache.keys.eval();
        cache.values.eval();
      }
      return token;
    }

    x = mx::fast::rms_norm(x, std::optional<mx::array>(final_norm_), cfg_.eps);
    auto logits = lm_head(x);
    return mx::argmax(logits, -1);
  }

  mx::array prefill(const std::vector<int>& tokens) {
    const int length = static_cast<int>(tokens.size());
    mx::array ids(tokens.begin(), mx::Shape{1, length}, mx::int32);
    auto x = mx::take(embed_, ids, 0);
    x = mx::reshape(x, {1, length, cfg_.hidden});
    const int q_width = cfg_.heads * cfg_.head_dim;
    const int kv_width = cfg_.kv_heads * cfg_.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

    for (int layer = 0; layer < cfg_.layers; ++layer) {
      const std::string prefix = "model.layers." + std::to_string(layer);
      auto residual = x;
      auto h = mx::fast::rms_norm(
          x, std::optional<mx::array>(weight(prefix + ".input_layernorm.weight")), cfg_.eps);

      auto qkv = linear(prefix + ".qkv", h);
      auto q = mx::slice(qkv, {0, 0, 0}, {1, length, q_width});
      auto k = mx::slice(qkv, {0, 0, q_width}, {1, length, q_width + kv_width});
      auto v = mx::slice(
          qkv, {0, 0, q_width + kv_width}, {1, length, q_width + 2 * kv_width});
      q = mx::transpose(
          mx::reshape(q, {1, length, cfg_.heads, cfg_.head_dim}), {0, 2, 1, 3});
      k = mx::transpose(
          mx::reshape(k, {1, length, cfg_.kv_heads, cfg_.head_dim}), {0, 2, 1, 3});
      v = mx::transpose(
          mx::reshape(v, {1, length, cfg_.kv_heads, cfg_.head_dim}), {0, 2, 1, 3});
      q = mx::fast::rope(q, cfg_.head_dim, false, cfg_.rope_theta, 1.0f, 0);
      k = mx::fast::rope(k, cfg_.head_dim, false, cfg_.rope_theta, 1.0f, 0);

      auto& cache = caches_[layer];
      cache.keys = mx::slice_update(
          cache.keys, k, {0, 0, 0, 0}, {1, cfg_.kv_heads, length, cfg_.head_dim});
      cache.values = mx::slice_update(
          cache.values, v, {0, 0, 0, 0}, {1, cfg_.kv_heads, length, cfg_.head_dim});
      auto attn = mx::fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "causal");
      attn = mx::reshape(
          mx::transpose(attn, {0, 2, 1, 3}), {1, length, cfg_.hidden});
      auto o = linear(prefix + ".self_attn.o_proj", attn);
      x = mx::add(o, residual);

      residual = x;
      h = mx::fast::rms_norm(
          x,
          std::optional<mx::array>(weight(prefix + ".post_attention_layernorm.weight")),
          cfg_.eps);
      auto gate_up = linear(prefix + ".gate_up", h);
      auto gate = mx::slice(gate_up, {0, 0, 0}, {1, length, cfg_.intermediate});
      auto up = mx::slice(
          gate_up, {0, 0, cfg_.intermediate}, {1, length, 2 * cfg_.intermediate});
      auto act = mx::multiply(mx::multiply(gate, mx::sigmoid(gate)), up);
      auto down = linear(prefix + ".mlp.down_proj", act);
      x = mx::add(down, residual);
    }

    auto last = mx::slice(x, {0, length - 1, 0}, {1, length, cfg_.hidden});
    last = mx::fast::rms_norm(last, std::optional<mx::array>(final_norm_), cfg_.eps);
    return mx::argmax(lm_head(last), -1);
  }

  void reset(int max_seq) {
    cfg_.max_seq = max_seq;
    caches_.clear();
    for (int i = 0; i < cfg_.layers; ++i) {
      caches_.push_back(make_cache());
    }
  }

  const Config& config() const { return cfg_; }

 private:
  const mx::array& weight(const std::string& name) const {
    auto it = weights_.find(name);
    if (it == weights_.end()) {
      throw std::runtime_error("missing weight: " + name);
    }
    return it->second;
  }

  const mx::array& transposed(const std::string& name) const {
    auto it = transposed_.find(name);
    if (it != transposed_.end()) {
      return it->second;
    }
    auto value = mx::transpose(weight(name));
    value.eval();
    return transposed_.insert_or_assign(name, value).first->second;
  }

  mx::array linear(const std::string& prefix, const mx::array& x) const {
    mx::array out = mx::zeros({1, 1}, dtype_);
    auto quantized = qweights_.find(prefix);
    if (quantized != qweights_.end()) {
      out = mx::quantized_matmul(
          x,
          quantized->second.weight,
          quantized->second.scales,
          quantized->second.biases,
          true,
          cfg_.quant_group,
          cfg_.quant_bits,
          "affine");
    } else {
      out = mx::matmul(x, transposed(prefix + ".weight"));
    }
    auto bias = weights_.find(prefix + ".bias");
    if (bias != weights_.end()) {
      out = mx::add(out, bias->second);
    }
    return out;
  }

  mx::array lm_head(const mx::array& x) const {
    auto quantized = qweights_.find("lm_head");
    if (quantized != qweights_.end()) {
      return mx::quantized_matmul(
          x,
          quantized->second.weight,
          quantized->second.scales,
          quantized->second.biases,
          true,
          cfg_.quant_group,
          cfg_.quant_bits,
          "affine");
    }
    return mx::matmul(x, transposed("model.embed_tokens.weight"));
  }

  mx::array bias_or_zero(const std::string& name, int width) const {
    auto it = weights_.find(name);
    if (it != weights_.end()) {
      return it->second;
    }
    return mx::zeros({width}, dtype_);
  }

  void pack_layer(int layer) {
    const std::string prefix = "model.layers." + std::to_string(layer);
    auto qkv_weight = mx::concatenate(
        {weight(prefix + ".self_attn.q_proj.weight"),
         weight(prefix + ".self_attn.k_proj.weight"),
         weight(prefix + ".self_attn.v_proj.weight")},
        0);
    auto qkv_bias = mx::concatenate(
        {bias_or_zero(prefix + ".self_attn.q_proj.bias", cfg_.heads * cfg_.head_dim),
         bias_or_zero(prefix + ".self_attn.k_proj.bias", cfg_.kv_heads * cfg_.head_dim),
         bias_or_zero(prefix + ".self_attn.v_proj.bias", cfg_.kv_heads * cfg_.head_dim)},
        0);
    auto gate_up = mx::concatenate(
        {weight(prefix + ".mlp.gate_proj.weight"),
         weight(prefix + ".mlp.up_proj.weight")},
        0);
    qkv_weight.eval();
    qkv_bias.eval();
    gate_up.eval();
    weights_.insert_or_assign(prefix + ".qkv.weight", qkv_weight);
    weights_.insert_or_assign(prefix + ".qkv.bias", qkv_bias);
    weights_.insert_or_assign(prefix + ".gate_up.weight", gate_up);
  }

  Cache make_cache() const {
    return {
        mx::zeros({1, cfg_.kv_heads, cfg_.max_seq, cfg_.head_dim}, dtype_),
        mx::zeros({1, cfg_.kv_heads, cfg_.max_seq, cfg_.head_dim}, dtype_),
    };
  }

  void load_quantized() {
    for (auto& [name, value] : weights_) {
      if (value.dtype() == mx::bfloat16) {
        auto cast = mx::astype(value, mx::float16);
        cast.eval();
        value = cast;
      }
    }
    auto embed_q = weights_.at("model.embed_tokens.weight");
    auto embed_s = weights_.at("model.embed_tokens.scales");
    auto embed_b = weights_.at("model.embed_tokens.biases");
    embed_ = mx::dequantize(
        embed_q, embed_s, embed_b, cfg_.quant_group, cfg_.quant_bits, "affine",
        std::nullopt, mx::float16);
    embed_.eval();
    final_norm_ = weights_.at("model.norm.weight");
    qweights_.emplace("lm_head", QLinear{embed_q, embed_s, embed_b});

    for (int layer = 0; layer < cfg_.layers; ++layer) {
      const std::string prefix = "model.layers." + std::to_string(layer);
      auto qw = [&](const std::string& name) { return weights_.at(name + ".weight"); };
      auto qs = [&](const std::string& name) { return weights_.at(name + ".scales"); };
      auto qb = [&](const std::string& name) { return weights_.at(name + ".biases"); };

      auto qkv_weight = mx::concatenate(
          {qw(prefix + ".self_attn.q_proj"),
           qw(prefix + ".self_attn.k_proj"),
           qw(prefix + ".self_attn.v_proj")},
          0);
      auto qkv_scales = mx::concatenate(
          {qs(prefix + ".self_attn.q_proj"),
           qs(prefix + ".self_attn.k_proj"),
           qs(prefix + ".self_attn.v_proj")},
          0);
      auto qkv_biases = mx::concatenate(
          {qb(prefix + ".self_attn.q_proj"),
           qb(prefix + ".self_attn.k_proj"),
           qb(prefix + ".self_attn.v_proj")},
          0);
      auto gate_up_weight = mx::concatenate(
          {qw(prefix + ".mlp.gate_proj"), qw(prefix + ".mlp.up_proj")}, 0);
      auto gate_up_scales = mx::concatenate(
          {qs(prefix + ".mlp.gate_proj"), qs(prefix + ".mlp.up_proj")}, 0);
      auto gate_up_biases = mx::concatenate(
          {qb(prefix + ".mlp.gate_proj"), qb(prefix + ".mlp.up_proj")}, 0);

      qweights_.emplace(
          prefix + ".qkv", QLinear{qkv_weight, qkv_scales, qkv_biases});
      qweights_.emplace(
          prefix + ".gate_up", QLinear{gate_up_weight, gate_up_scales, gate_up_biases});
      qweights_.emplace(
          prefix + ".self_attn.o_proj",
          QLinear{
              qw(prefix + ".self_attn.o_proj"),
              qs(prefix + ".self_attn.o_proj"),
              qb(prefix + ".self_attn.o_proj")});
      qweights_.emplace(
          prefix + ".mlp.down_proj",
          QLinear{
              qw(prefix + ".mlp.down_proj"),
              qs(prefix + ".mlp.down_proj"),
              qb(prefix + ".mlp.down_proj")});

      auto q_bias = weights_.at(prefix + ".self_attn.q_proj.bias");
      auto k_bias = weights_.at(prefix + ".self_attn.k_proj.bias");
      auto v_bias = weights_.at(prefix + ".self_attn.v_proj.bias");
      auto packed_bias = mx::concatenate({q_bias, k_bias, v_bias}, 0);
      packed_bias.eval();
      weights_.insert_or_assign(prefix + ".qkv.bias", packed_bias);
    }
  }

  std::string path_;
  Config cfg_;
  bool quantized_ = false;
  mx::Dtype dtype_ = mx::bfloat16;
  std::unordered_map<std::string, mx::array> weights_;
  std::unordered_map<std::string, QLinear> qweights_;
  mutable std::unordered_map<std::string, mx::array> transposed_;
  mx::array embed_;
  mx::array final_norm_;
  std::vector<Cache> caches_;
};

std::vector<int> parse_tokens(const std::string& text) {
  std::vector<int> tokens;
  std::stringstream stream(text);
  std::string part;
  while (std::getline(stream, part, ',')) {
    if (!part.empty()) {
      tokens.push_back(std::stoi(part));
    }
  }
  return tokens;
}

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string model;
  std::string config_path;
  std::string token_text;
  int max_tokens = 64;
  int context = 0;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model = argv[++i];
    } else if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    }
  }
  if (config_path.empty() && !model.empty()) {
    config_path = model + "/config.json";
  }
  Config cfg = load_config(config_path);
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model = argv[++i];
    } else if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else if (arg == "--tokens" && i + 1 < argc) {
      token_text = argv[++i];
    } else if (arg == "--max-tokens" && i + 1 < argc) {
      max_tokens = std::stoi(argv[++i]);
    } else if (arg == "--hidden" && i + 1 < argc) {
      cfg.hidden = std::stoi(argv[++i]);
    } else if (arg == "--layers" && i + 1 < argc) {
      cfg.layers = std::stoi(argv[++i]);
    } else if (arg == "--heads" && i + 1 < argc) {
      cfg.heads = std::stoi(argv[++i]);
    } else if (arg == "--kv-heads" && i + 1 < argc) {
      cfg.kv_heads = std::stoi(argv[++i]);
    } else if (arg == "--head-dim" && i + 1 < argc) {
      cfg.head_dim = std::stoi(argv[++i]);
    } else if (arg == "--intermediate" && i + 1 < argc) {
      cfg.intermediate = std::stoi(argv[++i]);
    } else if (arg == "--vocab" && i + 1 < argc) {
      cfg.vocab = std::stoi(argv[++i]);
    } else if (arg == "--rope-theta" && i + 1 < argc) {
      cfg.rope_theta = std::stof(argv[++i]);
    } else if (arg == "--eps" && i + 1 < argc) {
      cfg.eps = std::stof(argv[++i]);
    } else if (arg == "--context" && i + 1 < argc) {
      context = std::stoi(argv[++i]);
    } else if (arg == "--version") {
      std::cout << "basalt-native " << basalt::kVersion << "\n";
      return 0;
    } else if (arg == "--help") {
      std::cout << "usage: basalt-native --model DIR --tokens 1,2,3 --max-tokens N "
                   "[--context N] [--hidden N --layers N ...]\n";
      return 0;
    }
  }
  if (model.empty() || token_text.empty() || max_tokens <= 0) {
    std::cerr << "usage: basalt-native --model DIR --tokens 1,2,3 --max-tokens N\n";
    return 2;
  }

  try {
    auto prompt = parse_tokens(token_text);
    cfg.max_seq = std::max(context, static_cast<int>(prompt.size()) + max_tokens + 8);
    Qwen2Runtime model_runtime(model, cfg);

    // Compile the prefill and pipelined decode graph before measuring.
    model_runtime.reset(cfg.max_seq);
    auto warm_y = model_runtime.prefill(prompt);
    warm_y.eval();
    for (int i = 0; i < 2; ++i) {
      auto next = model_runtime.forward_token(
          warm_y, static_cast<int>(prompt.size()) + i, true);
      mx::async_eval({next});
      (void)warm_y.item<int>();
      warm_y = next;
    }
    warm_y.eval();

    model_runtime.reset(cfg.max_seq);
    double t0 = now_ms();
    auto y = model_runtime.prefill(prompt);
    y.eval();
    double t1 = now_ms();

    std::vector<int> generated;
    generated.reserve(max_tokens);
    for (int i = 0; i < max_tokens; ++i) {
      mx::array next = mx::zeros({1}, mx::int32);
      if (i + 1 < max_tokens) {
        next = model_runtime.forward_token(
            y, static_cast<int>(prompt.size()) + i, true);
        mx::async_eval({next});
      }
      generated.push_back(y.item<int>());
      y = next;
    }
    double t2 = now_ms();

    const double prefill_ms = t1 - t0;
    const double decode_ms = t2 - t1;
    const double decode_tps = decode_ms > 0 && generated.size() > 1
        ? (generated.size() - 1) * 1000.0 / decode_ms
        : 0.0;

    std::cout << "{";
    std::cout << "\"prompt_tokens\":" << prompt.size();
    std::cout << ",\"generated\":" << generated.size();
    std::cout << ",\"prefill_ms\":" << prefill_ms;
    std::cout << ",\"decode_ms\":" << decode_ms;
    std::cout << ",\"decode_tps\":" << decode_tps;
    std::cout << ",\"ids\":[";
    for (size_t i = 0; i < generated.size(); ++i) {
      if (i) std::cout << ",";
      std::cout << generated[i];
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "basalt-native: " << exc.what() << "\n";
    return 1;
  }
}