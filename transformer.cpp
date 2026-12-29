#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
struct LayerWeights {
    std::vector<float> rms_attention_weight;
    std::vector<float> rms_ffn_weight;
    std::vector<float> wq, wk, wv, wo;
    std::vector<float> w1, w2, w3;
};

struct TransformerWeights {
    std::vector<float> token_embedding_table;
    std::vector<float> wcls;
    std::vector<LayerWeights> layers;
    std::vector<float> rms_final_weights;
};
struct Config {
    std::size_t dim;
    std::size_t hidden_dim;
    std::size_t vocab_size;
    std::size_t seq_len;
    std::size_t n_heads;
    std::size_t n_kv_heads;
    std::size_t n_layers;
};
struct RunState {
    std::vector<float> x;
    std::vector<float> logits;
    std::vector<float> xb, xb2, q, k, v;
    std::vector<float> key_cache, value_cache;
    std::vector<float> att;
    std::vector<float> hb, hb2;
};
struct Transformer {
    RunState state;
    Config config;
    TransformerWeights weights;
};

Transformer build_transformer(Config config, TransformerWeights weights) {
    const std::size_t weight_count = weights.token_embedding_table.size();
    if (config.dim == 0 || config.vocab_size == 0 ||
        weight_count % config.dim != 0 ||
        weight_count / config.dim != config.vocab_size ||
        weights.wcls.size() != weight_count ||
        weights.rms_final_weights.size() != config.dim) {
        throw std::invalid_argument(
            "invalid embedding, classifier, or final RMSNorm weight sizes");
    }

    // return Transformer{
    //     RunState{std::vector<float>(config.dim),
    //              std::vector<float>(config.vocab_size)},
    //     config,
    //     weights,
    // };

    if (config.seq_len == 0 || config.n_heads == 0 || config.n_kv_heads == 0 ||
        config.dim % config.n_heads != 0 ||
        config.n_heads % config.n_kv_heads != 0) {
        throw std::invalid_argument("invalid sequence length or head counts");
    }

    const auto head_size = config.dim / config.n_heads;
    const auto kv_dim = head_size * config.n_kv_heads;

    if (head_size % 2 != 0 || config.hidden_dim == 0 || config.n_layers == 0 ||
        config.n_layers != weights.layers.size()) {
        throw std::invalid_argument(
            "invalid head width, FFN width, or layer count");
    }

    for (const auto& layer : weights.layers) {
        if (layer.rms_attention_weight.size() != config.dim ||
            layer.wq.size() != config.dim * config.dim ||
            layer.wk.size() != kv_dim * config.dim ||
            layer.wv.size() != kv_dim * config.dim) {
            throw std::invalid_argument("invalid Q/K/V weight sizes");
        }
        const auto ffn_size = config.hidden_dim * config.dim;
        if (layer.wo.size() != config.dim * config.dim ||
            layer.rms_ffn_weight.size() != config.dim ||
            layer.w1.size() != ffn_size || layer.w2.size() != ffn_size ||
            layer.w3.size() != ffn_size) {
            throw std::invalid_argument("invalid output or FFN weight sizes");
        }
    }

    const auto cache_size = weights.layers.size() * config.seq_len * kv_dim;

    RunState state;

    state.x.resize(config.dim);
    state.xb.resize(config.dim);
    state.logits.resize(config.vocab_size);
    state.q.resize(config.dim);
    state.k.resize(kv_dim);
    state.v.resize(kv_dim);
    state.key_cache.resize(cache_size);
    state.value_cache.resize(cache_size);
    state.att.resize(config.n_heads * config.seq_len);
    state.xb2.resize(config.dim);
    state.hb.resize(config.hidden_dim);
    state.hb2.resize(config.hidden_dim);

    return Transformer{std::move(state), config, std::move(weights)};
}

void rmsnorm(std::vector<float>& out, const std::vector<float>& x,
             const std::vector<float>& weights);
void lookup_embedding(const std::vector<float>& table, const std::size_t token,
                      std::vector<float>& x) {
    const float* row = table.data() + token * x.size();
    std::copy_n(row, x.size(), x.begin());
}

void matmul(std::vector<float>& xout, const std::vector<float>& w,
            const std::vector<float>& x) {
    const std::size_t N = x.size();
    for (std::size_t i = 0; i < xout.size(); ++i) {
        float sum = 0.0f;
        for (std::size_t j = 0; j < N; ++j) {
            sum += w[i * N + j] * x[j];
        }
        xout[i] = sum;
    }
}

void rope_positional_embeddings(std::vector<float>& vec, std::size_t head_size,
                                std::size_t pos) {
    for (std::size_t i = 0; i < vec.size(); i += 2) {
        const auto pair_offset = i % head_size;
        const float exponent = static_cast<float>(pair_offset) / head_size;
        const float angle =
            static_cast<float>(pos) / std::pow(10000.0f, exponent);
        const float c = std::cos(angle);
        const float s = std::sin(angle);

        const float a = vec[i];
        const float b = vec[i + 1];
        vec[i] = a * c - b * s;
        vec[i + 1] = a * s + b * c;
    }
}

void rmsnorm(std::vector<float>& out, const std::vector<float>& x,
             const std::vector<float>& weights) {
    if (x.empty() || out.size() != x.size() || weights.size() != x.size()) {
        throw std::invalid_argument(
            "RMSNorm vectors must have the same nonzero size");
    }

    constexpr float epsilon = 1e-5f;
    float sum_of_squares = 0.0f;
    const std::size_t size = x.size();
    for (std::size_t i = 0; i < size; i++) {
        sum_of_squares += x[i] * x[i];
    }

    sum_of_squares = sum_of_squares / static_cast<float>(size);

    float inv_rms = 1.0f / std::sqrt(sum_of_squares + epsilon);

    for (std::size_t i = 0; i < size; i++) {
        out[i] = (inv_rms * x[i]) * weights[i];
    }
}

void attention_head(Transformer& model, std::size_t layer, std::size_t pos,
                    std::size_t head) {
    const auto& cfg = model.config;
    auto& s = model.state;

    const auto head_size = cfg.dim / cfg.n_heads;
    const auto kv_dim = s.k.size();
    const auto queries_per_kv_head = cfg.n_heads / cfg.n_kv_heads;
    const auto kv_head = head / queries_per_kv_head;

    const float* q = s.q.data() + head * head_size;
    float* scores = s.att.data() + head * cfg.seq_len;
    float* out = s.xb.data() + head * head_size;

    const auto cache_base = layer * cfg.seq_len * kv_dim + kv_head * head_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_size));

    for (std::size_t t = 0; t <= pos; ++t) {
        const float* k = s.key_cache.data() + cache_base + t * kv_dim;
        float dot = 0.0f;
        for (std::size_t i = 0; i < head_size; ++i) {
            dot += q[i] * k[i];
        }
        scores[t] = dot * scale;
    }

    softmax(scores, pos + 1);

    std::fill_n(out, head_size, 0.0f);
    for (std::size_t t = 0; t <= pos; ++t) {
        const float* v = s.value_cache.data() + cache_base + t * kv_dim;
        for (std::size_t i = 0; i < head_size; ++i) {
            out[i] += scores[t] * v[i];
        }
    }
}
const std::vector<float>& forward(Transformer& transformer, std::size_t token,
                                  std::size_t pos) {
    if (token >= transformer.config.vocab_size) {
        throw std::out_of_range("token ID outside the vocabulary");
    }

    // references to all the relevant weights and configs from transformer
    const TransformerWeights& weights = transformer.weights;
    // apply all the layers to token
    const Config& cfg = transformer.config;
    const int head_size = (cfg.dim / cfg.n_heads);
    RunState& state = transformer.state;
    lookup_embedding(weights.token_embedding_table, token, state.x);

    for (int l = 0; l < cfg.n_layers; l++) {
        rmsnorm(state.xb, state.x, weights.layers[l].rms_attention_weight);

        project_qkv(transformer, l, pos);

        for (int head = 0; head < cfg.n_heads; head++) {
            attention_head(transformer, l, pos, head);
        }
        matmul(state.xb2, weights.layers[l].wo, state.xb);
        for (int i = 0; i < cfg.dim; i++) {
            state.x[i] += state.xb2[i];
        }

        rmsnorm(state.xb, state.x, weights.layers[l].rms_ffn_weight);
        // SwiGLU thing starts
        matmul(state.hb, weights.layers[l].w1, state.xb);
        matmul(state.hb2, weights.layers[l].w3, state.xb);

        // real swiglu

        for (int i = 0; i < cfg.hidden_dim; i++) {
            float val = state.hb[i];
            // silu(x) = x*sigmoid(x)
            val *= (1.0f / (1.0f + std::exp(-val)));

            // scale hb2 accordingly
            val *= state.hb2[i];
            state.hb[i] = val;
        }

        matmul(state.xb, weights.layers[l].w2, state.hb);

        for (int i = 0; i < cfg.dim; i++) {
            state.x[i] += state.xb[i];
        }
    }

    rmsnorm(state.x, state.x, weights.rms_final_weights);
    matmul(state.logits, weights.wcls,
           state.x);  // return a const ref to logits

    return state.logits;
}

void print_scores(std::string_view label, const std::vector<float>& scores) {
    std::cout << label;
    for (float score : scores) {
        std::cout << ' ' << score;
    }
    std::cout << '\n';
}

bool near(const std::vector<float>& actual,
          const std::vector<float>& expected) {
    return actual.size() == expected.size() &&
           std::equal(actual.begin(), actual.end(), expected.begin(),
                      [](float a, float b) { return std::abs(a - b) < 1e-5f; });
}
void project_qkv(Transformer& model, std::size_t layer, std::size_t pos) {
    auto& s = model.state;
    const auto& w = model.weights.layers[layer];

    matmul(s.q, w.wq, s.xb);
    matmul(s.k, w.wk, s.xb);
    matmul(s.v, w.wv, s.xb);

    const auto kv_dim = s.k.size();
    const auto offset = (layer * model.config.seq_len + pos) * kv_dim;
    const auto head_size = (model.config.dim / model.config.n_heads);
    rope_positional_embeddings(s.q, head_size, pos);
    rope_positional_embeddings(s.k, head_size, pos);

    std::copy(s.k.begin(), s.k.end(), s.key_cache.data() + offset);
    std::copy(s.v.begin(), s.v.end(), s.value_cache.data() + offset);
}

void softmax(float* scores, std::size_t count) {
    const float max_score = *std::max_element(scores, scores + count);
    float sum = 0.0f;
    for (std::size_t i = 0; i < count; i++) {
        scores[i] = std::exp(scores[i] - max_score);
        sum += scores[i];
    }

    for (std::size_t i = 0; i < count; i++) {
        scores[i] /= sum;
    }
}
int main() {
    const LayerWeights layer{
        {1, 1, 1, 1},                                        // norm weights
        {1, 1, 0, 0, 0, 0, 2, 1, 0, 1, 0, -1, 1, 0, 0, -1},  // Wq
        {1, 0, 1, 0, 0, 1, 0, 1},                            // Wk
        {0, 1, 0, 0, 0, 0, -1, 1},                           // Wv
    };
    TransformerWeights weights{
        {-1, 2, 0.5, 1, 0, 1, 0, 0},  // embeddings
        {1, 0, 0, 0, 0, 1, 0, 0},     // classifier
        {layer, layer},               // two layers for the offset test
        {1, 1, 1, 1},                 // final norm weights
    };

    // dim, vocab_size, seq_len, n_heads, n_kv_heads
    auto model = build_transformer({4, 2, 3, 2, 1}, std::move(weights));
    auto& s = model.state;

    s.xb = {-1, 2, 0.5, 1};
    project_qkv(model, 1, 1);
    assert((s.q == std::vector<float>{1, 2, 1, -2}));
    assert(s.key_cache[8] == -0.5f && s.key_cache[9] == 3);
    assert(s.value_cache[8] == 2 && s.value_cache[9] == 0.5f);

    s.xb = {0, 1, 0, 0};
    project_qkv(model, 1, 2);
    assert(s.key_cache[10] == 0 && s.key_cache[11] == 1);
    assert(s.value_cache[10] == 1 && s.value_cache[11] == 0);

    // The second call reused the scratch vectors. The old cache slot survived.
    assert(s.key_cache[8] == -0.5f && s.key_cache[9] == 3);
    assert(s.value_cache[8] == 2 && s.value_cache[9] == 0.5f);

    // MHA
    const auto first_head = std::vector<float>(s.q.begin(), s.q.begin() + 2);
}
