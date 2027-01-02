// Read one normalized sentence per line. Return one log probability per token
// plus the score for ending the turn. No candidate can see another's tokens.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Tokens = std::vector<llama_token>;
using Scores = std::vector<float>;
constexpr int capacity = 512;

Tokens encode(const llama_vocab * vocab, const std::string & text, bool special) {
    Tokens seq(capacity);
    int n = llama_tokenize(vocab, text.data(), text.size(), seq.data(), capacity, false, special);
    if (n < 0) throw std::runtime_error("sentence exceeds context");
    seq.resize(n);
    return seq;
}

float logp(const float * logits, int vocab, int target) {
    float best = *std::max_element(logits, logits + vocab);
    float total = 0;
    #pragma omp simd reduction(+:total)
    for (int j = 0; j < vocab; ++j) total += std::exp(logits[j] - best);
    return logits[target] - best - std::log(total);
}

Scores score(llama_context * ctx, const llama_vocab * vocab, llama_batch & b,
             const Tokens & prefix, const Tokens & target, bool check) {
    llama_memory_clear(llama_get_memory(ctx), false);
    int start = int(prefix.size()) - 1;
    b.n_tokens = start + int(target.size());
    if (b.n_tokens > capacity || start < 0) throw std::runtime_error("invalid sequence size");
    for (int j = 0; j < b.n_tokens; ++j) {
        b.token[j] = j <= start ? prefix[j] : target[j-start-1];
        b.pos[j] = j;
        b.n_seq_id[j] = 1;
        b.seq_id[j][0] = 0;
        b.logits[j] = j >= start;
    }
    if (llama_decode(ctx, b) != 0) throw std::runtime_error("decode failed");
    Scores scores(target.size());
    int v = llama_vocab_n_tokens(vocab);
    const float * logits = llama_get_logits(ctx);
    if (!logits) throw std::runtime_error("no logits");
    #pragma omp parallel for schedule(static)
    for (size_t j = 0; j < target.size(); ++j)
        scores[j] = logp(logits + j * v, v, target[j]);
    if (check) {
        for (size_t j = 0; j < target.size(); ++j) {
            const float * row = llama_get_logits_ith(ctx, start + j);
            if (!row) throw std::runtime_error("missing output row");
            double sum = 0;
            for (int k = 0; k < v; ++k) sum += std::exp(double(row[k]));
            if (std::abs(row[target[j]] - std::log(sum) - scores[j]) > 0.0005)
                throw std::runtime_error("score differs from double precision reference");
        }
    }
    return scores;
}

int main(int argc, char ** argv) try {
    if (argc != 3) throw std::runtime_error("usage: selector-likelihood model.gguf check-first");
    if (const char * path = std::getenv("SELECTOR_BACKENDS")) ggml_backend_load_all_from_path(path);
    else ggml_backend_load_all();
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))
        throw std::runtime_error("no CPU backend");
    bool cpu = std::getenv("SELECTOR_CPU");
    if (!cpu && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))
        throw std::runtime_error("no GPU backend");
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = cpu ? 0 : 999;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) throw std::runtime_error("model not loaded");
    auto config = llama_context_default_params();
    config.n_ctx = config.n_batch = config.n_ubatch = capacity;
    config.n_seq_max = 1;
    config.n_threads = config.n_threads_batch = 8;
    config.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, config);
    if (!ctx) throw std::runtime_error("context not initialized");
    auto * vocab = llama_model_get_vocab(model);
    auto b = llama_batch_init(capacity, 0, 1);
    // Gemma 4's no-thinking chat template with a fixed, reference-free request.
    auto prefix = encode(vocab, "<bos><|turn>user\nWrite one natural sentence in Nepali in Devanagari. "
                         "Use no punctuation.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", true);
    auto end = encode(vocab, "<turn|>", true);
    if (end.size() != 1 || prefix.empty() || prefix[0] != llama_vocab_bos(vocab))
        throw std::runtime_error("unexpected Gemma tokenizer");
    std::cout << std::setprecision(9);
    std::string line;
    bool check = std::stoi(argv[2]);
    while (std::getline(std::cin, line)) {
        auto target = encode(vocab, line, false);
        target.push_back(end[0]);
        auto scores = score(ctx, vocab, b, prefix, target, check);
        if (check) {
            auto other = encode(vocab, "आज मौसम राम्रो छ", false);
            other.push_back(end[0]);
            score(ctx, vocab, b, prefix, other, false);
            auto again = score(ctx, vocab, b, prefix, target, false);
            for (size_t i = 0; i < scores.size(); ++i)
                if (std::abs(scores[i] - again[i]) > 0.001) throw std::runtime_error("unstable scores");
            std::cerr << "Checked " << scores.size() << " scores and independent replay\n";
            check = false;
        }
        for (auto v : scores) std::cout << v << ' ';
        std::cout << '\n' << std::flush;
    }
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return check ? 1 : 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
