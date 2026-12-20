// Muse Glimmer 1.5 30B engine for 1-2 cards (tensor parallel over layers' hidden dim), v1.
// Dense 52-layer transformer: gated GQA attention (32 Q / 2 KV heads, head 128), [Local,Local,Local,Global] x 13
// layer pattern (window 2048 RoPE theta 500k for the local ones; NoPE global layers), weightless QK-norm with
// qk_scale_factor folded into the q_norm weight at conversion, dual post-norms per layer (eps 1e-8), dense SwiGLU
// FFN 6656 -> 19968, final logit softcapping (tanh, cap 20) and output multiplier (logit_scale 0.196116).
// Weights: official Q4_K GGUF stored compressed in VRAM (up_q4k uploads packed bytes as-is);
// prefill dequantizes per-layer into a small bf16 workspace for cublas; decode dequantizes on the
// fly in the GEMV kernel (bit-exact with llama.cpp). No requantization, no full-model bf16 expansion.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace glimmer {

constexpr int NL = 52;          // layers
constexpr int H = 6656;         // hidden
constexpr int I = 19968;        // FFN intermediate
constexpr int NH = 32;          // query heads
constexpr int NKV = 2;          // kv heads
constexpr int HD = 128;         // head dim
constexpr int QD = NH * HD;     // 4096
constexpr int KD = NKV * HD;    // 256
constexpr int VOCAB = 202048;
constexpr int WIN = 2048;       // sliding window of the local layers
constexpr float ROPE_THETA = 500000.0f;
constexpr float EPS = 1e-5f;        // attn / ffn pre-norms
constexpr float POST_EPS = 1e-8f;   // post-attention / post-ffn norms
constexpr float SOFTCAP = 20.0f;    // final logit softcap
constexpr int GLOBAL_EVERY = 4;     // layer % 4 == 3 is a global (NoPE) layer

struct Config {
    std::string gguf_dir;                  // model directory
    std::string main_file;                 // main model GGUF (empty: the single muse-glimmer .gguf in gguf_dir)
    std::string dflash_file;               // DFlash-2 drafter GGUF (empty: none)
    std::vector<int> devices = {0, 1};     // CUDA ordinals
    int max_ctx = 1048576;                 // requested max tokens of one sequence
    int chunk = 10240;                     // prefill rows per chunk
    int slots = 1;                         // concurrent sequence slots (batch decode)
    bool graph = true;                     // decode step in one CUDA graph (off: plain launches)
    bool dflash = false;                   // DFlash-2 speculative decoding
    std::string dflash_gguf;               // drafter file (default: <gguf_dir>/dflash-*.gguf when dflash)
    bool verbose = true;
};

// One decode step / prefill chunk. `logits` computes the lm head row(s).
struct Engine {
    Engine(const Config& cfg);
    ~Engine();

    int prefill(const int* ids, int n);          // feed the prompt, return the first generated token
    int decode(int tok);                          // one token in, next token out (greedy when sampling off)
    // batch decode: slot s's sequence continues with token tok[s] (slot must have been prefilled via
    // prefill_slot); writes the next token of each active slot into out[s] (caller's array, >= num_slots).
    // Greedy when sampling off. Inactive slots are skipped (out[s] untouched).
    void step_batch(const int* tok, int* out);
    // prefill one sequence into slot s (returns its first generated token, < 0 on failure)
    int prefill_slot(int slot, const int* ids, int n);
    int num_slots() const { return slots_; }
    void set_sampling(float temp, float top_p, int top_k, float min_p, unsigned long long seed);
    void reset();                                 // drop the KV state (new conversation)
    int max_context() const { return max_ctx_; }
    int vocab() const { return VOCAB; }
    int pos() const { return pos_; }
    const char* last_error() const { return err_.c_str(); }
    // load weights / KV / scratch onto the device (called by create(); public for it)
    bool load();
    // last step's logits (softcapped) of row `row` (0 = the only/last row): for parity dumps
    void logits(float* out, int row);

    // statistics of the last runs (bench / report)
    double last_step_ms = 0;                      // last decode step wall time
    long long steps_run = 0;
    // DFlash-2 (when enabled): draft / accept counters of the last step and cumulative
    long long df_draft_tot = 0, df_acc_tot = 0, df_step_tot = 0;
    int df_mean_len = 0;                          // running mean accepted length x100

private:
    struct Impl;
    Impl* im_;
    int max_ctx_ = 0;
    int slots_ = 1;
    std::string err_;
    int pos_ = 0;
    friend Engine* create(const Config& cfg);
};

Engine* create(const Config& cfg);
void destroy(Engine* e);

// Q4_K dequant + GEMV self-test (no model needed): synthetic blocks, device dequant vs the host
// reference (ggml-quants.c semantics), and a small k_gemv_q4k check. Returns 0 on success.
int q4k_selftest(int dev);

}  // namespace glimmer