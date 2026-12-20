#pragma once
// Tokenizer facade (tokenizer.cpp): llama.cpp's tokenizer, vocab-only load.
#include <string>
#include <vector>

namespace glimmer {

struct Tok;

class Tokenizer {
public:
    explicit Tokenizer(const std::string& gguf_path);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    bool ok() const;
    // text -> token ids (add_special: insert BOS per the model config)
    std::vector<int> encode(const std::string& text, bool add_special = true) const;
    std::string decode(const std::vector<int>& tokens) const;

private:
    Tok* t_ = nullptr;
};

}  // namespace glimmer
// ---------------------------------------------------------------- C API (server binds via ctypes)
extern "C" {
void* glimmer_tok_create(const char* gguf_path);
void glimmer_tok_destroy(void* h);
// text -> tokens; returns the count (< 0: buffer too small / error). out has room for max.
int glimmer_tok_encode(void* h, const char* text, int text_len, int* out, int max);
// tokens -> text; returns the byte count written (no NUL); buf has room for buflen.
int glimmer_tok_decode(void* h, const int* toks, int n, char* buf, int buflen);
}
