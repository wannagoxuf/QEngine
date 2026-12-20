// Tokenizer for the Glimmer engine: llama.cpp's own tokenizer (GPT4O pre-regex + ignore_merges + BPE),
// loaded vocab-only from the model GGUF through the installed libllama.so. Using the same library keeps
// tokenization bit-identical to the llama.cpp baseline the speed is measured against.
#include "tokenizer.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "llama.h"

namespace glimmer {

struct Tok {
    llama_model* model = nullptr;
    const llama_vocab* vocab = nullptr;
};

Tokenizer::Tokenizer(const std::string& gguf_path) {
    t_ = new Tok();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;   // vocabulary only: no weights, fast
    mp.no_alloc = true;
    t_->model = llama_model_load_from_file(gguf_path.c_str(), mp);
    if (!t_->model) {
        fprintf(stderr, "glimmer-tok: failed to load %s\n", gguf_path.c_str());
        delete t_;
        t_ = nullptr;
        return;
    }
    t_->vocab = llama_model_get_vocab(t_->model);
}

Tokenizer::~Tokenizer() {
    if (t_) {
        if (t_->model) llama_model_free(t_->model);
        delete t_;
    }
}

bool Tokenizer::ok() const { return t_ && t_->vocab; }

std::vector<int> Tokenizer::encode(const std::string& text, bool add_special) const {
    if (!ok()) return {};
    // upper bound: 1 token per byte + slack; llama_tokenize returns the exact count (or negative)
    std::vector<llama_token> buf(text.size() + 16);
    int32_t n = llama_tokenize(t_->vocab, text.c_str(), (int32_t)text.size(), buf.data(), (int32_t)buf.size(),
                               add_special, true);
    if (n < 0) {
        buf.resize(-n);
        n = llama_tokenize(t_->vocab, text.c_str(), (int32_t)text.size(), buf.data(), (int32_t)buf.size(),
                           add_special, true);
        if (n < 0) return {};
    }
    buf.resize(n);
    std::vector<int> out(n);
    for (int32_t i = 0; i < n; i++) out[i] = buf[i];
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& tokens) const {
    if (!ok()) return "";
    std::string out;
    for (int t : tokens) {
        char buf[64];
        const int32_t n = llama_token_to_piece(t_->vocab, t, buf, sizeof buf, 0, true);
        if (n > 0) out.append(buf, n);
    }
    return out;
}

}  // namespace glimmer
// ---------------------------------------------------------------- C API

extern "C" {

void* glimmer_tok_create(const char* gguf_path) {
    glimmer::Tokenizer* t = new glimmer::Tokenizer(gguf_path ? gguf_path : "");
    if (!t->ok()) {
        delete t;
        return nullptr;
    }
    return t;
}
void glimmer_tok_destroy(void* h) { delete (glimmer::Tokenizer*)h; }
int glimmer_tok_encode(void* h, const char* text, int text_len, int* out, int max) {
    std::string s(text, text_len);
    std::vector<int> ids = ((glimmer::Tokenizer*)h)->encode(s, true);
    if ((int)ids.size() > max) return -1;
    for (size_t i = 0; i < ids.size(); i++) out[i] = ids[i];
    return (int)ids.size();
}
int glimmer_tok_decode(void* h, const int* toks, int n, char* buf, int buflen) {
    std::vector<int> v(toks, toks + n);
    std::string s = ((glimmer::Tokenizer*)h)->decode(v);
    if ((int)s.size() > buflen) return -1;
    memcpy(buf, s.data(), s.size());
    return (int)s.size();
}

}  // extern "C"
