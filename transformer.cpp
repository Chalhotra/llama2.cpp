#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <numeric>
#include <cstdint>
#include <charconv>
#include <cctype>
#include <chrono>
#include <ctime>

struct Tokenizer {
    std::uint32_t max_token_length = 0;
    std::vector<std::string> vocab;
    std::vector<float> vocab_scores;
    std::vector<int> sorted_ids;
};

struct Sampler {
    float temperature;
    float top_p;
    std::uint64_t rng_state;
    std::vector<float> probs;
    std::vector<int> order;  // im still kinda unsure, unnecessary storage?/

    Sampler(int vocab_size, float temp, float p, std::uint64_t seed)
        : temperature(temp), top_p(p), rng_state(seed) {
        if (vocab_size <= 0 || !std::isfinite(temp) || temp < 0 ||
            !std::isfinite(p) || p < 0 || p > 1 || seed == 0) {
            throw std::invalid_argument("invalid sampler settings");
        }

        probs.resize(vocab_size);
        order.resize(vocab_size);
    }
};

int greedy_next(const std::vector<float>& logits) {
    const auto best = std::max_element(logits.begin(), logits.end());
    return static_cast<int>(best - logits.begin());
}

float random_f32(std::uint64_t& state) {
    state ^= (state >> 12);
    state ^= (state << 25);
    state ^= (state >> 27);

    const auto bits = state * 0x2545F4914F6CDD1DULL;

    return static_cast<float>(bits >> 40) / 16777216.0f;
}

int draw_token(Sampler& s, float coin) {
    auto& ids = s.order;
    const auto& probabilities = s.probs;

    std::iota(ids.begin(), ids.end(), 0);

    std::size_t count = ids.size();
    float scale = 1.0f;
    if (s.top_p > 0.0f && s.top_p < 1.0f) {
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            return probabilities[a] == probabilities[b]
                       ? a < b
                       : probabilities[a] > probabilities[b];
        });

        scale = 0.0f;
        count = 0;
        while (count < ids.size()) {
            scale += probabilities[ids[count]];
            ++count;
            if (scale > s.top_p) break;
        }
    }

    float target = scale * coin;
    float cdf = 0.0f;
    for (auto i = 0; i < count; i++) {
        cdf += probabilities[ids[i]];
        if (cdf > target) {
            return ids[i];
        }
    }

    return ids[count - 1];
}
struct TransformerWeights {
    std::vector<float> token_embedding_table;
    // Each tensor stores all layers contiguously in checkpoint order.
    std::vector<float> rms_attention_weight;
    std::vector<float> wq, wk, wv, wo;
    std::vector<float> rms_ffn_weight;
    std::vector<float> w1, w2, w3;
    std::vector<float> rms_final_weights;
    std::vector<float> wcls;
    bool shared_classifier = false;
};
struct Config {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
};

static_assert(sizeof(int) == 4);
static_assert(sizeof(Config) == 28);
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
    if (config.dim <= 0 || config.vocab_size <= 0 ||
        weight_count % config.dim != 0 ||
        weight_count / config.dim !=
            static_cast<std::size_t>(config.vocab_size) ||
        weights.wcls.size() != (weights.shared_classifier ? 0 : weight_count) ||
        weights.rms_final_weights.size() !=
            static_cast<std::size_t>(config.dim)) {
        throw std::invalid_argument(
            "invalid embedding, classifier, or final RMSNorm weight sizes");
    }

    // return Transformer{
    //     RunState{std::vector<float>(config.dim),
    //              std::vector<float>(config.vocab_size)},
    //     config,
    //     weights,
    // };

    if (config.seq_len <= 0 || config.n_heads <= 0 || config.n_kv_heads <= 0 ||
        config.dim % config.n_heads != 0 ||
        config.n_heads % config.n_kv_heads != 0) {
        throw std::invalid_argument("invalid sequence length or head counts");
    }

    const auto head_size = config.dim / config.n_heads;
    const auto kv_dim = head_size * config.n_kv_heads;

    if (head_size % 2 != 0 || config.hidden_dim <= 0 || config.n_layers <= 0) {
        throw std::invalid_argument(
            "invalid head width, FFN width, or layer count");
    }

    const auto layers = static_cast<std::size_t>(config.n_layers);
    const auto norm_size = layers * config.dim;
    const auto attention_size = norm_size * config.dim;
    const auto kv_size = norm_size * kv_dim;
    const auto ffn_size = norm_size * config.hidden_dim;
    if (weights.rms_attention_weight.size() != norm_size ||
        weights.wq.size() != attention_size || weights.wk.size() != kv_size ||
        weights.wv.size() != kv_size) {
        throw std::invalid_argument("invalid Q/K/V weight sizes");
    }
    if (weights.wo.size() != attention_size ||
        weights.rms_ffn_weight.size() != norm_size ||
        weights.w1.size() != ffn_size || weights.w2.size() != ffn_size ||
        weights.w3.size() != ffn_size) {
        throw std::invalid_argument("invalid output or FFN weight sizes");
    }

    const auto cache_size = layers * config.seq_len * kv_dim;

    RunState state;

    state.x.resize(config.dim);
    state.xb.resize(config.dim);
    state.logits.resize(config.vocab_size);
    state.q.resize(config.dim);
    state.k.resize(kv_dim);
    state.v.resize(kv_dim);
    state.key_cache.resize(cache_size);
    state.value_cache.resize(cache_size);
    state.att.resize(static_cast<std::size_t>(config.n_heads) * config.seq_len);
    state.xb2.resize(config.dim);
    state.hb.resize(config.hidden_dim);
    state.hb2.resize(config.hidden_dim);

    return Transformer{std::move(state), config, std::move(weights)};
}

Transformer load_checkpoint(const std::string& path) {
    static_assert(sizeof(float) == 4);

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open checkpoint: " + path);
    file.exceptions(std::ios::failbit | std::ios::badbit);

    const std::streamoff bytes = file.tellg();
    file.seekg(0);

    Config cfg{};
    file.read(reinterpret_cast<char*>(&cfg), sizeof(cfg));

    if (cfg.dim <= 0 || cfg.hidden_dim <= 0 || cfg.n_layers <= 0 ||
        cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 || cfg.seq_len <= 0 ||
        cfg.vocab_size == 0 ||
        cfg.vocab_size == std::numeric_limits<int>::min() ||
        cfg.dim % cfg.n_heads != 0 || cfg.n_heads % cfg.n_kv_heads != 0) {
        throw std::invalid_argument("invalid checkpoint header");
    }

    const bool shared = cfg.vocab_size > 0;
    cfg.vocab_size = std::abs(cfg.vocab_size);

    const std::size_t head_size = cfg.dim / cfg.n_heads;
    if (head_size % 2 != 0) {
        throw std::invalid_argument("invalid checkpoint head width");
    }
    const std::size_t kv_dim = head_size * cfg.n_kv_heads;
    const std::size_t layer_width =
        static_cast<std::size_t>(cfg.n_layers) * cfg.dim;

    TransformerWeights w;
    w.shared_classifier = shared;

    std::size_t remaining = static_cast<std::size_t>(bytes) - sizeof(cfg);

    auto read_table = [&](std::vector<float>& dst, std::size_t rows,
                          std::size_t cols) {
        if (rows > remaining / sizeof(float) / cols) {
            throw std::runtime_error("weight table exceeds remaining file");
        }

        dst.resize(rows * cols);
        const auto nbytes = dst.size() * sizeof(float);
        file.read(reinterpret_cast<char*>(dst.data()), nbytes);
        remaining -= nbytes;
    };

    read_table(w.token_embedding_table, cfg.vocab_size, cfg.dim);
    read_table(w.rms_attention_weight, cfg.n_layers, cfg.dim);
    read_table(w.wq, layer_width, cfg.dim);
    read_table(w.wk, layer_width, kv_dim);
    read_table(w.wv, layer_width, kv_dim);
    read_table(w.wo, layer_width, cfg.dim);
    read_table(w.rms_ffn_weight, cfg.n_layers, cfg.dim);
    read_table(w.w1, layer_width, cfg.hidden_dim);
    read_table(w.w2, layer_width, cfg.hidden_dim);
    read_table(w.w3, layer_width, cfg.hidden_dim);
    read_table(w.rms_final_weights, 1, cfg.dim);

    const auto rope_bytes = cfg.seq_len * head_size * sizeof(float);
    if (rope_bytes > remaining) {
        throw std::runtime_error("missing RoPE data");
    }
    file.seekg(rope_bytes, std::ios::cur);
    remaining -= rope_bytes;

    if (!shared) read_table(w.wcls, cfg.vocab_size, cfg.dim);
    if (remaining != 0) {
        throw std::runtime_error("unexpected checkpoint length");
    }

    return build_transformer(cfg, std::move(w));
}

Tokenizer load_tokenizer(const std::string& path, int vocab_size) {
    static_assert(sizeof(float) == 4);
    if (vocab_size <= 0) {
        throw std::invalid_argument("invalid vocabulary size");
    }

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open tokenizer: " + path);
    file.exceptions(std::ios::failbit | std::ios::badbit);

    const std::streamoff bytes = file.tellg();
    file.seekg(0);

    // Four header bytes, then at least a score and a length per ID.
    if (bytes < 4 + 8LL * vocab_size) {
        throw std::runtime_error("tokenizer too small for vocabulary");
    }

    Tokenizer t;
    file.read(reinterpret_cast<char*>(&t.max_token_length),
              sizeof(t.max_token_length));

    t.vocab.resize(vocab_size);
    t.vocab_scores.resize(vocab_size);

    for (int id = 0; id < vocab_size; ++id) {
        std::int32_t len;
        file.read(reinterpret_cast<char*>(&t.vocab_scores[id]), sizeof(float));
        file.read(reinterpret_cast<char*>(&len), sizeof(len));

        if (len <= 0 || static_cast<std::uint32_t>(len) > t.max_token_length ||
            len > bytes - file.tellg()) {
            throw std::runtime_error("invalid token length at ID " +
                                     std::to_string(id));
        }

        auto& piece = t.vocab[id];
        piece.resize(len);
        file.read(piece.data(), len);
    }

    if (file.tellg() != bytes) {
        throw std::runtime_error("unexpected trailing tokenizer bytes");
    }

    t.sorted_ids.resize(t.vocab.size());
    std::iota(t.sorted_ids.begin(), t.sorted_ids.end(), 0);

    std::sort(t.sorted_ids.begin(), t.sorted_ids.end(),
              [&](int a, int b) { return t.vocab[a] < t.vocab[b]; });
    return t;
}

int str_lookup(const Tokenizer& t, std::string_view piece) {
    const auto& ids = t.sorted_ids;
    const auto it = std::lower_bound(
        ids.begin(), ids.end(), piece,
        [&](int id, std::string_view b) { return t.vocab[id] < b; });

    if (it == ids.end() || t.vocab[*it] != piece) {
        return -1;
    }

    return *it;
}

bool is_continuation(unsigned char byte) { return (byte & 0xC0) == 0x80; }

void append_text_tokens(const Tokenizer& t, std::string_view text,
                        std::vector<int>& tokens) {
    std::string str_buffer;

    for (std::size_t i = 0; i < text.size(); i++) {
        if (!is_continuation(text[i])) str_buffer.clear();

        str_buffer.push_back(text[i]);

        if (str_buffer.size() < 4 && i + 1 < text.size() &&
            is_continuation(text[i + 1])) {
            continue;
        }

        const int id = str_lookup(t, str_buffer);

        if (id != -1) {
            tokens.push_back(id);
        } else {
            for (unsigned char byte : str_buffer) {
                tokens.push_back(byte + 3);
            }
        }

        str_buffer.clear();
    }
}

// below is the BPE best pair merging helper
bool merge_best_pair(const Tokenizer& t, std::vector<int>& tokens) {
    float best_score = -1e10f;
    int best_id = -1;
    std::size_t best_idx = 0;

    for (std::size_t i = 0; i + 1 < tokens.size(); i++) {
        const auto& left = t.vocab[tokens[i]];
        const auto& right = t.vocab[tokens[i + 1]];

        const int id = str_lookup(t, left + right);
        if (id != -1 && t.vocab_scores[id] > best_score) {
            best_score = t.vocab_scores[id];
            best_id = id;
            best_idx = i;
        }
    }

    if (best_id == -1) return false;

    tokens[best_idx] = best_id;
    tokens.erase(tokens.begin() + best_idx + 1);
    return true;
}

std::vector<int> encode(const std::string_view text, const Tokenizer& t,
                        bool bos = true, bool eos = false) {
    std::vector<int> tokens;
    tokens.reserve(text.size() + 3);  // +1 for bos, +1 for eos, +1 idk y

    if (bos) tokens.push_back(1);

    if (!text.empty()) {
        const int space = str_lookup(t, " ");
        if (space == -1) throw std::runtime_error("missing space token");
        tokens.push_back(space);
    }

    append_text_tokens(t, text, tokens);

    while (merge_best_pair(t, tokens)) {
    }

    if (eos) tokens.push_back(2);

    return tokens;
}

void safe_printf(std::string_view piece) {
    for (unsigned char byte : piece) {
        if (byte >= 0x80 || std::isprint(byte) || std::isspace(byte)) {
            std::cout.put(static_cast<char>(byte));
        }
    }
}
void rmsnorm(std::vector<float>& out, const std::vector<float>& x,
             const std::vector<float>& weights, std::size_t offset = 0);
void lookup_embedding(const std::vector<float>& table, const int token,
                      std::vector<float>& x) {
    const float* row = table.data() + token * x.size();
    std::copy_n(row, x.size(), x.begin());
}

void matmul(std::vector<float>& xout, const std::vector<float>& w,
            const std::vector<float>& x, std::size_t offset = 0) {
    const std::size_t N = x.size();
    for (std::size_t i = 0; i < xout.size(); ++i) {
        float sum = 0.0f;
        for (std::size_t j = 0; j < N; ++j) {
            sum += w[offset + i * N + j] * x[j];
        }
        xout[i] = sum;
    }
}

void rope_positional_embeddings(std::vector<float>& vec, int head_size,
                                int pos) {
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
             const std::vector<float>& weights, std::size_t offset) {
    if (x.empty() || out.size() != x.size() || offset > weights.size() ||
        x.size() > weights.size() - offset) {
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
        out[i] = (inv_rms * x[i]) * weights[offset + i];
    }
}

void softmax(float* scores, int count);
void project_qkv(Transformer& model, std::size_t layer, int pos);

void attention_head(Transformer& model, std::size_t layer, int pos, int head) {
    const auto& cfg = model.config;
    auto& s = model.state;

    const auto head_size = cfg.dim / cfg.n_heads;
    const auto kv_dim = s.k.size();
    const auto queries_per_kv_head = cfg.n_heads / cfg.n_kv_heads;
    const auto kv_head = head / queries_per_kv_head;

    const float* q = s.q.data() + head * head_size;
    float* scores = s.att.data() + static_cast<std::size_t>(head) * cfg.seq_len;
    float* out = s.xb.data() + head * head_size;

    const auto cache_base = layer * cfg.seq_len * kv_dim + kv_head * head_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_size));

    for (int t = 0; t <= pos; ++t) {
        const float* k = s.key_cache.data() + cache_base + t * kv_dim;
        float dot = 0.0f;
        for (int i = 0; i < head_size; ++i) {
            dot += q[i] * k[i];
        }
        scores[t] = dot * scale;
    }

    softmax(scores, pos + 1);

    std::fill_n(out, head_size, 0.0f);
    for (int t = 0; t <= pos; ++t) {
        const float* v = s.value_cache.data() + cache_base + t * kv_dim;
        for (int i = 0; i < head_size; ++i) {
            out[i] += scores[t] * v[i];
        }
    }
}
std::vector<float>& forward(Transformer& transformer, int token, int pos) {
    if (token < 0 || token >= transformer.config.vocab_size) {
        throw std::out_of_range("token ID outside the vocabulary");
    }

    if (pos < 0 || pos >= transformer.config.seq_len) {
        throw std::out_of_range("position outside the sequence");
    }

    // references to all the relevant weights and configs from transformer
    const TransformerWeights& weights = transformer.weights;
    // apply all the layers to token
    const Config& cfg = transformer.config;
    const int head_size = (cfg.dim / cfg.n_heads);
    RunState& state = transformer.state;
    lookup_embedding(weights.token_embedding_table, token, state.x);

    for (std::size_t l = 0; l < static_cast<std::size_t>(cfg.n_layers); ++l) {
        const auto norm_offset = l * cfg.dim;
        const auto ffn_offset = norm_offset * cfg.hidden_dim;
        rmsnorm(state.xb, state.x, weights.rms_attention_weight, norm_offset);

        project_qkv(transformer, l, pos);

        for (int head = 0; head < cfg.n_heads; head++) {
            attention_head(transformer, l, pos, head);
        }
        matmul(state.xb2, weights.wo, state.xb, norm_offset * cfg.dim);
        for (int i = 0; i < cfg.dim; i++) {
            state.x[i] += state.xb2[i];
        }

        rmsnorm(state.xb, state.x, weights.rms_ffn_weight, norm_offset);
        // SwiGLU thing starts
        matmul(state.hb, weights.w1, state.xb, ffn_offset);
        matmul(state.hb2, weights.w3, state.xb, ffn_offset);

        // real swiglu

        for (int i = 0; i < cfg.hidden_dim; i++) {
            float val = state.hb[i];
            // silu(x) = x*sigmoid(x)
            val *= (1.0f / (1.0f + std::exp(-val)));

            // scale hb2 accordingly
            val *= state.hb2[i];
            state.hb[i] = val;
        }

        matmul(state.xb, weights.w2, state.hb, ffn_offset);

        for (int i = 0; i < cfg.dim; i++) {
            state.x[i] += state.xb[i];
        }
    }

    rmsnorm(state.x, state.x, weights.rms_final_weights);
    const auto& classifier = weights.shared_classifier
                                 ? weights.token_embedding_table
                                 : weights.wcls;
    matmul(state.logits, classifier, state.x);

    return state.logits;
}

int sample(std::vector<float>& logits, Sampler& sampler) {
    if (logits.size() != sampler.probs.size()) {
        throw std::invalid_argument("sampler vocab mismatch");
    }

    if (sampler.temperature == 0.0f) return greedy_next(logits);

    for (std::size_t i = 0; i < logits.size(); i++) {
        sampler.probs[i] = logits[i] / sampler.temperature;
    }

    softmax(sampler.probs.data(), static_cast<int>(sampler.probs.size()));
    const float coin = random_f32(sampler.rng_state);
    return draw_token(sampler, coin);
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
void project_qkv(Transformer& model, std::size_t layer, int pos) {
    auto& s = model.state;
    const auto& w = model.weights;
    const auto dim = model.config.dim;
    const auto kv_dim = s.k.size();
    const auto kv_offset = layer * dim * kv_dim;

    matmul(s.q, w.wq, s.xb, layer * dim * dim);
    matmul(s.k, w.wk, s.xb, kv_offset);
    matmul(s.v, w.wv, s.xb, kv_offset);

    const auto offset = (layer * model.config.seq_len + pos) * kv_dim;
    const auto head_size = (model.config.dim / model.config.n_heads);
    rope_positional_embeddings(s.q, head_size, pos);
    rope_positional_embeddings(s.k, head_size, pos);

    std::copy(s.k.begin(), s.k.end(), s.key_cache.data() + offset);
    std::copy(s.v.begin(), s.v.end(), s.value_cache.data() + offset);
}

void softmax(float* scores, int count) {
    const float max_score = *std::max_element(scores, scores + count);
    float sum = 0.0f;
    for (int i = 0; i < count; i++) {
        scores[i] = std::exp(scores[i] - max_score);
        sum += scores[i];
    }

    for (int i = 0; i < count; i++) {
        scores[i] /= sum;
    }
}
// just putting this here right now, don't fully understand it :((((
std::string decode(const Tokenizer& t, int prev_token, int token) {
    std::string_view piece = t.vocab.at(token);

    if (prev_token == 1 && !piece.empty() && piece.front() == ' ') {
        piece.remove_prefix(1);
    }

    if (piece.size() == 6 && piece.substr(0, 3) == "<0x" &&
        piece.back() == '>') {
        const char* first = piece.data() + 3;
        const char* end = first + 2;
        unsigned int byte = 0;

        const auto result = std::from_chars(first, end, byte, 16);
        if (result.ec == std::errc{} && result.ptr == end) {
            return std::string(1, static_cast<char>(byte));
        }
    }

    return std::string(piece);
}

void generate(Transformer& model, const Tokenizer& t, Sampler& sampler,
              std::string_view prompt, int steps) {
    const auto ids = encode(prompt, t, true, false);

    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
    int token = ids.front();
    int pos = 0;
    while (pos < steps) {
        auto& logits = forward(model, token, pos);
        ++pos;
        int next = static_cast<std::size_t>(pos) < ids.size()
                       ? ids[pos] : sample(logits, sampler);
        if (next == 1) break;

        safe_printf(decode(t, token, next));
        std::cout.flush();
        token = next;
        if (pos == 1) start = Clock::now();
    }

    std::cout << std::endl;
    if (pos > 1) {
        const std::chrono::duration<double> elapsed = Clock::now() - start;
        if (elapsed.count() > 0) {
            std::cerr << "achieved tok/s: " << std::fixed << std::setprecision(6)
                      << (pos - 1) / elapsed.count() << '\n';
        }
    }
}

void chat(Transformer& model, const Tokenizer& tokenizer, Sampler& sampler,
          const char* prompt, const char* system_prompt, int steps) {
    std::string system;
    if (system_prompt) {
        system = system_prompt;
    } else {
        std::cout << "Enter system prompt (optional): ";
        if (!std::getline(std::cin, system)) return;
    }

    int pos = 0;
    while (pos < steps) {
        std::string user;
        if (pos == 0 && prompt) {
            user = prompt;
        } else {
            std::cout << "User: ";
            if (!std::getline(std::cin, user)) break;
        }

        std::string turn = "[INST] ";
        if (pos == 0 && !system.empty()) {
            turn += "<<SYS>>\n" + system + "\n<</SYS>>\n\n";
        }
        turn += user + " [/INST]";
        const auto ids = encode(turn, tokenizer);
        for (int token : ids) {
            if (pos == steps) return;
            forward(model, token, pos++);
        }

        std::cout << "Assistant: ";
        int token = ids.back();
        while (pos < steps) {
            int next = sample(model.state.logits, sampler);
            forward(model, next, pos++);
            if (next == 2) break;
            safe_printf(decode(tokenizer, token, next));
            std::cout.flush();
            token = next;
        }
        std::cout << '\n';
    }
}

void usage(std::ostream& out, const char* program) {
    out << "Usage: " << program << " CHECKPOINT [options]\n"
        << "       " << program << " CHECKPOINT TOKENIZER [PROMPT] [options]\n"
        << "Example: " << program << " model.bin -n 256 -i \"Once upon a time\"\n"
        << "  -t FLOAT   temperature (default 1.0, 0 for greedy)\n"
        << "  -p FLOAT   top-p sampling threshold in [0,1] (default 0.9)\n"
        << "  -s INT     random seed (default current time)\n"
        << "  -n INT     steps including prompt (default 256, 0 for context limit)\n"
        << "  -i TEXT    input prompt\n"
        << "  -z PATH    tokenizer file (default tokenizer.bin)\n"
        << "  -m MODE    generate (default) or chat\n"
        << "  -y TEXT    system prompt for chat\n"
        << "Positional tokenizer defaults to greedy, 64 steps and 'Once upon a time'.\n";
}

template <typename T>
T parse_number(std::string_view value, std::string_view flag) {
    T number{};
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(number)) {
        throw std::invalid_argument("invalid value for " + std::string(flag));
    }
    return number;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        usage(std::cerr, argv[0]);
        return 1;
    }
    if (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h") {
        usage(std::cout, argv[0]);
        return 0;
    }

    const char* tokenizer_path = "tokenizer.bin";
    const char* prompt = nullptr;
    const char* system_prompt = nullptr;
    std::string_view mode = "generate";
    float temperature = 1.0f;
    float top_p = 0.9f;
    long long seed = 0;
    int steps = 256;
    int i = 2;
    const bool positional = i < argc && argv[i][0] != '-';
    if (positional) {
        tokenizer_path = argv[i++];
        if (i < argc && argv[i][0] != '-') prompt = argv[i++];
        temperature = 0;
        steps = 64;
    }

    try {
        for (; i < argc; i += 2) {
            const std::string_view flag = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument("missing option value");
            const char* value = argv[i + 1];
            if (flag == "-t") temperature = parse_number<float>(value, flag);
            else if (flag == "-p") top_p = parse_number<float>(value, flag);
            else if (flag == "-s") seed = parse_number<long long>(value, flag);
            else if (flag == "-n") steps = parse_number<int>(value, flag);
            else if (flag == "-i") prompt = value;
            else if (flag == "-z") tokenizer_path = value;
            else if (flag == "-m") mode = value;
            else if (flag == "-y") system_prompt = value;
            else throw std::invalid_argument("unknown option: " + std::string(flag));
        }
        if (mode != "chat" && mode != "generate") {
            throw std::invalid_argument("unknown mode: " + std::string(mode));
        }
    } catch (const std::invalid_argument& error) {
        std::cerr << error.what() << '\n';
        usage(std::cerr, argv[0]);
        return 1;
    }

    try {
        if (seed <= 0) seed = std::time(nullptr);
        if (temperature < 0) temperature = 0;
        if (top_p < 0 || top_p > 1) top_p = 0.9f;

        auto model = load_checkpoint(argv[1]);
        if (steps <= 0 || steps > model.config.seq_len) steps = model.config.seq_len;
        const int vocab_size = model.config.vocab_size;
        const auto tokenizer = load_tokenizer(tokenizer_path, vocab_size);
        Sampler sampler(vocab_size, temperature, top_p, seed);

        if (mode == "chat") {
            chat(model, tokenizer, sampler, prompt, system_prompt, steps);
        } else {
            if (!prompt) prompt = positional ? "Once upon a time" : "";
            generate(model, tokenizer, sampler, prompt, steps);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
