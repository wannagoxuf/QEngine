// Glimmer engine implementation (v1: single card, Q4_K native weights).
// Load: GGUF mmap -> cudaMemcpy the Q4_K blocks as-is (no requantization); F32/BF16 small tensors (norms)
// converted to bf16 on the host. Prefill: per layer, dequant the weight into a bf16 workspace and run
// cublas (compute-bound). Decode: k_gemv_q4k reads the Q4_K blocks directly (bandwidth-bound, compressed).
#include "engine.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <random>
#include <algorithm>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.cuh"

namespace glimmer {

#define CU(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t _e = (x);                                                                                       \
        if (_e != cudaSuccess) {                                                                                    \
            fprintf(stderr, "glimmer: CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__);       \
            abort();                                                                                                \
        }                                                                                                          \
    } while (0)

#define CB(x)                                                                                                      \
    do {                                                                                                           \
        cublasStatus_t _s = (x);                                                                                    \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                                          \
            fprintf(stderr, "glimmer: cublas error %d at %s:%d\n", (int)_s, __FILE__, __LINE__);                    \
            abort();                                                                                               \
        }                                                                                                          \
    } while (0)

namespace {

constexpr int KV_ROW = NKV * HD;      // 256 bf16 per K (or V) row per layer
constexpr int PSTRIDE = QD + 2 * KD;  // packed projection row: [q 4096 | k 256 | v 256]
constexpr float LOGIT_SCALE = 0.19611613513818404f;

// host-side bf16 helpers (kernels.cuh's are __device__)
inline float bf2f_host(bf16 v) {
    uint16_t hu;
    memcpy(&hu, &v, 2);
    uint32_t u = (uint32_t)hu << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

inline bf16 h_f2bf(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    bf16 r;
    uint16_t hu = (uint16_t)(u >> 16);
    memcpy(&r, &hu, 2);
    return r;
}

struct LayerW {
    const uint8_t* q = nullptr;    // Q4_K [4096][6656]
    const uint8_t* k = nullptr;    // Q4_K [256][6656]
    const uint8_t* v = nullptr;    // Q4_K [256][6656]
    const uint8_t* gate = nullptr; // Q4_K [4096][6656]  (attn output gate)
    const uint8_t* o = nullptr;    // Q4_K [6656][4096]
    const uint8_t* fg = nullptr;   // Q4_K [19968][6656]
    const uint8_t* fu = nullptr;   // Q4_K [19968][6656]
    const uint8_t* fd = nullptr;   // Q4_K [6656][19968]
    bf16* attn_norm = nullptr;     // [6656] bf16
    bf16* ffn_norm = nullptr;
    bf16* post_attn = nullptr;
    bf16* post_ffw = nullptr;
    bf16* q_norm = nullptr;  // [128] (qk_scale_factor folded at conversion)
    bf16* k_norm = nullptr;  // [128] identity
};

// host fp16 -> fp32 (the <<16 trick is WRONG: fp16 exp bias 15 vs fp32 127)
inline float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;  // +/- zero
        } else {
            // subnormal: normalize into fp32 (exact: fp16 subnormals are fp32 normals)
            int e = 127 - 15 + 1;  // value = man * 2^-24 = 1.xxx * 2^(e-127) after leading-1 search
            uint32_t m = man;
            while (!(m & 0x400)) {
                m <<= 1;
                e--;
            }
            m &= 0x3FF;  // drop the implicit 1 (bit 10)
            f = sign | ((uint32_t)e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (man << 13);  // inf / nan
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float v;
    memcpy(&v, &f, 4);
    return v;
}

inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// host reference dequant of one Q4_K block (ggml-quants.c semantics, Maya dequant.hpp twin)
inline void ref_deq_q4k(const uint8_t* blk, float* out) {
    uint16_t hd, hm;
    memcpy(&hd, blk, 2);
    memcpy(&hm, blk + 2, 2);
    const float d = h2f(hd);
    const float mn = h2f(hm);
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    float* y = out;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4_host(is + 0, scales, sc, m);
        const float d1 = d * (float)sc, m1 = mn * (float)m;
        get_scale_min_k4_host(is + 1, scales, sc, m);
        const float d2 = d * (float)sc, m2 = mn * (float)m;
        // ggml order: y[l] = lo nibble of q[l] (scale 2*il), y[l+32] = hi nibble of q[l]
        for (int l = 0; l < 32; ++l) {
            y[l] = d1 * (float)(q[l] & 0x0F) - m1;
            y[l + 32] = d2 * (float)(q[l] >> 4) - m2;
        }
        y += 64;
        q += 32;
        is += 2;
    }
}

}  // namespace

struct Engine::Impl {
    Config cfg;
    GgufModel gg;
    int dev = 0;
    cublasHandle_t bl = nullptr;

    // weights on the device (Q4_K raw blocks / bf16 small tensors)
    const uint8_t* emb = nullptr;  // Q4_K [VOCAB][H]
    const uint8_t* head = nullptr; // Q4_K [VOCAB][H]
    bf16* out_norm = nullptr;      // [H]
    LayerW layers[NL];

    // KV cache: per layer, per K/V, per slot: [NL][2][slots][cap][KV_ROW] bf16, rows = absolute
    // positions. slots = concurrent sequences (1 = the original single-sequence engine)
    bf16* kv = nullptr;
    int cap = 0;
    int slots = 1;

    // helper: pointer to slot's K (is_v=0) or V (is_v=1) region of layer l
    bf16* kv_region(int l, int is_v, int slot) const {
        return kv + ((size_t)l * 2 + is_v) * (size_t)slots * cap * KV_ROW + (size_t)slot * cap * KV_ROW;
    }

    // scratch
    bf16 *resid = nullptr, *xn = nullptr, *cur = nullptr;
    bf16* proj = nullptr;   // [chunk][PSTRIDE] packed q/k/v (ld = PSTRIDE)
    bf16* oproj = nullptr;  // [chunk][H] o_proj / ffn_down output (ld = H)
    bf16* act = nullptr;    // [chunk][I] FFN gate / silu result (ld = I)
    bf16* ubuf = nullptr;   // [chunk][I] FFN up (ld = I)
    bf16* gated = nullptr;  // [chunk][QD] gated attn output (ld = QD)
    bf16* emb_rows = nullptr;  // [chunk][H]
    bf16* ws = nullptr;        // prefill weight workspace (I*H bf16)
    float* tmpf = nullptr;     // decode GEMV output scratch (2*I floats)
    float* logits = nullptr;   // [VOCAB]
    int* pos_dev = nullptr;    // [chunk] absolute positions of the current chunk
    int* tok_dev = nullptr;    // [chunk]
    int* slot_dev = nullptr;   // [chunk] slot id per row
    float* logits_batch = nullptr;  // [slots][VOCAB] batch head outputs
    int* slot_pos = nullptr;        // [slots] current position per slot (host side)
    int* slot_active = nullptr;     // [slots] 1 if the slot has a sequence
    int* last_tok = nullptr;        // [slots] last generated token per slot (host side)
    int* npos_dev = nullptr;        // [slots] valid KV rows per slot (device)
    int* los_dev = nullptr;         // [slots] first visible KV row per slot (device)
    std::vector<int> npos_h, los_h;

    // sampling state
    float temp = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = -1;
    unsigned long long seed_ = 1234;
    std::mt19937_64 rng{1234};
    std::vector<float> logits_host;

    int pos = 0;  // tokens in the current sequence

    const GgTensor* need(const char* name) {
        const GgTensor* t = gg.find(name);
        if (!t || !t->sized) {
            fprintf(stderr, "glimmer: missing tensor %s\n", name);
            abort();
        }
        return t;
    }

    bf16* up_small(const GgTensor* t) {
        const uint64_t n = t->ne[0];
        std::vector<bf16> h(n);
        for (uint64_t i = 0; i < n; i++) {
            float v;
            if (t->type == 0) {
                memcpy(&v, t->data + i * 4, 4);
            } else if (t->type == 30) {
                uint16_t u;
                memcpy(&u, t->data + i * 2, 2);
                uint32_t uu = (uint32_t)u << 16;
                memcpy(&v, &uu, 4);
            } else if (t->type == 1) {
                uint16_t u;
                memcpy(&u, t->data + i * 2, 2);
                __half hh;
                memcpy(&hh, &u, 2);
                v = __half2float(hh);
            } else {
                fprintf(stderr, "glimmer: unexpected norm type %u\n", t->type);
                abort();
            }
            h[i] = h_f2bf(v);
        }
        bf16* d;
        CU(cudaMalloc(&d, n * 2));
        CU(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
        return d;
    }

    const uint8_t* up_q4k(const GgTensor* t) {
        uint8_t* d;
        CU(cudaMalloc(&d, t->nbytes));
        CU(cudaMemcpy(d, t->data, t->nbytes, cudaMemcpyHostToDevice));
        return d;
    }

    // Y[m][N] (row-major, ld) = X[m][K] @ W[N][K]^T, W bf16 row-major
    void gemm(const bf16* W, int N, int K, const bf16* X, int m, bf16* Y, int ld) {
        const float alpha = 1.f, beta = 0.f;
        CB(cublasGemmEx(bl, CUBLAS_OP_T, CUBLAS_OP_N, N, m, K, &alpha, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &beta,
                        Y, CUDA_R_16BF, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    void deq_to_ws(const uint8_t* wq4k, int N, int K) {
        const int nblk = K / 256;
        const long long total = (long long)N * nblk;
        const int nwarp = 8;
        const int grid = (int)std::min<long long>((total + nwarp - 1) / nwarp, 16384);
        k_deq_q4k_rows<<<grid, dim3(32, nwarp)>>>(wq4k, ws, N, K);
    }

    // one forward over m rows at absolute positions [p0, p0+m); leaves the final normed hidden in xn.
    void forward(int m, int p0) {
        const float kq_scale = 1.0f / sqrtf((float)HD);
        static const int trace = getenv("GLIMMER_TRACE") ? atoi(getenv("GLIMMER_TRACE")) : 0;
        CU(cudaMemcpy(resid, emb_rows, (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
        if (getenv("GLIMMER_NANCHK")) {
            std::vector<bf16> hr((size_t)m * H);
            cudaMemcpy(hr.data(), resid, (size_t)m * H * 2, cudaMemcpyDeviceToHost);
            int nan = 0;
            float mx = -1e30f;
            for (size_t i = 0; i < hr.size(); i++) {
                float v;
                uint16_t hu;
                memcpy(&hu, &hr[i], 2);
                uint32_t uu = (uint32_t)hu << 16;
                memcpy(&v, &uu, 4);
                if (std::isnan(v)) nan++;
                if (v > mx) mx = v;
            }
            printf("fwd entry resid: nan=%d max=%.4f\n", nan, mx);
        }
        k_rmsnorm<false><<<m, 256>>>(resid, nullptr, xn, H, EPS);  // embd norm: weightless
        // the residual stream starts at the embd-normed embedding (llama.cpp: inpL = norm(embd));
        // resid must hold it, not the raw embedding
        CU(cudaMemcpy(resid, xn, (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
        if (getenv("GLIMMER_DUMP_XN")) {
            static FILE* xf = nullptr;
            if (!xf) xf = fopen(getenv("GLIMMER_DUMP_XN"), "wb");
            if (xf) {
                std::vector<bf16> hx((size_t)m * H);
                cudaMemcpy(hx.data(), xn, (size_t)m * H * 2, cudaMemcpyDeviceToHost);
                fwrite(hx.data(), 2, hx.size(), xf);
            }
        }
        if (trace) CU(cudaDeviceSynchronize());
        for (int l = 0; l < NL; l++) {
            if (trace) {
                printf("fwd l=%d m=%d p0=%d\n", l, m, p0);
                fflush(stdout);
                CU(cudaDeviceSynchronize());
            }
            LayerW& L = layers[l];
            const bool local = (l % GLOBAL_EVERY) != GLOBAL_EVERY - 1;  // l % 4 != 3 -> sliding RoPE layer
            // KV region bases (slot stride = cap*KV_ROW); k_kv_write_slot indexes by slot_dev per row
            bf16* kvk = kv + (size_t)l * 2 * slots * cap * KV_ROW;
            bf16* kvv = kvk + (size_t)slots * cap * KV_ROW;
            // pre-attn norm
            k_rmsnorm<true><<<m, 256>>>(xn, L.attn_norm, cur, H, EPS);
            if (l == 0 && getenv("GLIMMER_DUMP_CUR")) {
                static FILE* cf = nullptr;
                if (!cf) cf = fopen(getenv("GLIMMER_DUMP_CUR"), "wb");
                if (cf) {
                    std::vector<bf16> hc((size_t)m * H);
                    cudaMemcpy(hc.data(), cur, (size_t)m * H * 2, cudaMemcpyDeviceToHost);
                    fwrite(hc.data(), 2, hc.size(), cf);
                }
            }
            if (trace && m == 1) { CU(cudaDeviceSynchronize()); printf("  l%d norm\n", l), fflush(stdout); }
            // qkv
            if (m == 1) {
                k_gemv_q4k<1><<<QD, dim3(32, 8)>>>(L.q, cur, tmpf, QD, H);
                k_gemv_q4k<1><<<KD, dim3(32, 8)>>>(L.k, cur, tmpf + QD, KD, H);
                k_gemv_q4k<1><<<KD, dim3(32, 8)>>>(L.v, cur, tmpf + QD + KD, KD, H);
                k_pack_f32_bf16<<<(PSTRIDE + 255) / 256, 256>>>(tmpf, proj, PSTRIDE);
            if (trace && m == 1) { CU(cudaDeviceSynchronize()); printf("  l%d pack\n", l), fflush(stdout); }
            } else {
                deq_to_ws(L.q, QD, H);
                gemm(ws, QD, H, cur, m, proj, PSTRIDE);
                deq_to_ws(L.k, KD, H);
                gemm(ws, KD, H, cur, m, proj + QD, PSTRIDE);
                deq_to_ws(L.v, KD, H);
                gemm(ws, KD, H, cur, m, proj + QD + KD, PSTRIDE);
            }
            if (l == 0 && getenv("GLIMMER_DUMP_PROJ")) {
                static FILE* pf = nullptr;
                if (!pf) pf = fopen(getenv("GLIMMER_DUMP_PROJ"), "wb");
                if (pf) {
                    std::vector<bf16> hp((size_t)m * PSTRIDE);
                    cudaMemcpy(hp.data(), proj, (size_t)m * PSTRIDE * 2, cudaMemcpyDeviceToHost);
                    fwrite(hp.data(), 2, hp.size(), pf);
                }
            }
            // QK-norm + RoPE (local layers) on the packed row layout
            k_qknorm_strided<<<dim3(QD / 128 + 2, m), 32>>>(proj, L.q_norm, QD / 128, L.k_norm, 2, PSTRIDE, EPS);
            if (trace && m == 1) { CU(cudaDeviceSynchronize()); printf("  l%d qknorm\n", l), fflush(stdout); }
            if (l == 0 && getenv("GLIMMER_DUMP_QKN")) {
                static FILE* qf = nullptr;
                if (!qf) qf = fopen(getenv("GLIMMER_DUMP_QKN"), "wb");
                if (qf) {
                    std::vector<bf16> hq((size_t)m * PSTRIDE);
                    cudaMemcpy(hq.data(), proj, (size_t)m * PSTRIDE * 2, cudaMemcpyDeviceToHost);
                    fwrite(hq.data(), 2, hq.size(), qf);
                }
            }
            if (local)
                k_rope_strided<<<dim3(QD / 128 + 2, m), 64>>>(proj, pos_dev, QD / 128, 2, PSTRIDE, ROPE_THETA);
            if (trace && m == 1) { CU(cudaDeviceSynchronize()); printf("  l%d rope\n", l), fflush(stdout); }
            // KV rows at absolute positions
            k_kv_write_slot<<<m, 128>>>(proj, kvk, kvv, slot_dev, QD, PSTRIDE, pos_dev, cap);
            if (trace && m == 1) { CU(cudaDeviceSynchronize()); printf("  l%d kvw\n", l), fflush(stdout); }
            if (l == 0 && getenv("GLIMMER_DUMP_KV")) {
                static FILE* kf = nullptr;
                if (!kf) kf = fopen(getenv("GLIMMER_DUMP_KV"), "wb");
                if (kf) {
                    std::vector<bf16> hk((size_t)m * 256), hv((size_t)m * 256);
                    cudaMemcpy(hk.data(), kvk, (size_t)m * 256 * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hv.data(), kvv, (size_t)m * 256 * 2, cudaMemcpyDeviceToHost);
                    fwrite(hk.data(), 2, hk.size(), kf);
                    fwrite(hv.data(), 2, hv.size(), kf);
                }
            }
            // attention -> act ([m][32][128] bf16)
            if (m == 1) {
                const int n = pos + 1;
                const int lo = local ? std::max(0, n - WIN) : 0;
                if (trace) {
                    printf("  l%d attn n=%d lo=%d local=%d\n", l, n, lo, (int)local);
                    fflush(stdout);
                }
                if (local)
                    k_attn_dec<true><<<NH, 256>>>(proj, kvk, kvv, act, n, lo, kq_scale);
                else
                    k_attn_dec<false><<<NH, 256>>>(proj, kvk, kvv, act, n, 0, kq_scale);
            } else {
                if (local)
                    k_attn_pf<true><<<dim3(NH, m), 256>>>(proj, kvk, kvv, act, p0, PSTRIDE, kq_scale);
                else
                    k_attn_pf<false><<<dim3(NH, m), 256>>>(proj, kvk, kvv, act, p0, PSTRIDE, kq_scale);
            }
            if (l == 0 && getenv("GLIMMER_DUMP_ACT")) {
                static FILE* af = nullptr;
                if (!af) af = fopen(getenv("GLIMMER_DUMP_ACT"), "wb");
                if (af) {
                    std::vector<bf16> ha((size_t)m * QD);
                    cudaMemcpy(ha.data(), act, (size_t)m * QD * 2, cudaMemcpyDeviceToHost);
                    fwrite(ha.data(), 2, ha.size(), af);
                }
            }
            // gate: sigmoid(cur @ Wgate^T) * attn_out -> gated
            if (m == 1) {
                k_gemv_q4k<1><<<QD, dim3(32, 8)>>>(L.gate, cur, tmpf, QD, H);
                k_sigmoid_mul_pack<<<(QD + 255) / 256, 256>>>(tmpf, act, gated, QD);
            if (trace && m == 1) { CU(cudaDeviceSynchronize()); printf("  l%d gate\n", l), fflush(stdout); }
            } else {
                deq_to_ws(L.gate, QD, H);
                gemm(ws, QD, H, cur, m, gated, QD);  // gate logits (bf16)
                k_sigmoid_mul_bf16<<<(int)(((long long)m * QD + 255) / 256), 256>>>(gated, act, gated,
                                                                                    (long long)m * QD);
            }
            if (l == 0 && getenv("GLIMMER_DUMP_GATE")) {
                static FILE* gf = nullptr;
                if (!gf) gf = fopen(getenv("GLIMMER_DUMP_GATE"), "wb");
                if (gf) {
                    std::vector<bf16> hg((size_t)m * QD);
                    cudaMemcpy(hg.data(), gated, (size_t)m * QD * 2, cudaMemcpyDeviceToHost);
                    fwrite(hg.data(), 2, hg.size(), gf);
                }
            }
            // o_proj -> oproj [m][H]
            if (m == 1) {
                k_gemv_q4k<1><<<H, dim3(32, 8)>>>(L.o, gated, tmpf, H, QD);
                k_pack_f32_bf16<<<(H + 255) / 256, 256>>>(tmpf, oproj, H);
            } else {
                deq_to_ws(L.o, H, QD);
            if (trace && m == 1) { CU(cudaDeviceSynchronize()); printf("  l%d oproj\n", l), fflush(stdout); }
                gemm(ws, H, QD, gated, m, oproj, H);
            }
            if (l == 0 && getenv("GLIMMER_DUMP_OPROJ")) {
                static FILE* of = nullptr;
                if (!of) of = fopen(getenv("GLIMMER_DUMP_OPROJ"), "wb");
                if (of) {
                    std::vector<bf16> ho((size_t)m * H);
                    cudaMemcpy(ho.data(), oproj, (size_t)m * H * 2, cudaMemcpyDeviceToHost);
                    fwrite(ho.data(), 2, ho.size(), of);
                }
            }
            // post-attn norm + residual
            k_rmsnorm<true><<<m, 256>>>(oproj, L.post_attn, xn, H, POST_EPS);
            k_add_resid<<<(int)(((long long)m * H + 255) / 256), 256>>>(resid, xn, (long long)m * H);
            // FFN
            k_rmsnorm<true><<<m, 256>>>(resid, L.ffn_norm, cur, H, EPS);
            if (m == 1) {
                k_gemv_q4k<1><<<I, dim3(32, 8)>>>(L.fg, cur, tmpf, I, H);
                k_gemv_q4k<1><<<I, dim3(32, 8)>>>(L.fu, cur, tmpf + I, I, H);
                k_silu_pack<<<(I + 255) / 256, 256>>>(tmpf, tmpf + I, act, I);
            if (trace && m == 1) { CU(cudaDeviceSynchronize()); printf("  l%d silu\n", l), fflush(stdout); }
            } else {
                deq_to_ws(L.fg, I, H);
                gemm(ws, I, H, cur, m, act, I);
                deq_to_ws(L.fu, I, H);
                gemm(ws, I, H, cur, m, ubuf, I);
                k_silu_mul<<<(int)(((long long)m * I + 255) / 256), 256>>>(act, ubuf, act, (long long)m * I);
            }
            if (m == 1) {
                k_gemv_q4k<1><<<H, dim3(32, 8)>>>(L.fd, act, tmpf, H, I);
                k_pack_f32_bf16<<<(H + 255) / 256, 256>>>(tmpf, oproj, H);
            } else {
                deq_to_ws(L.fd, H, I);
                gemm(ws, H, I, act, m, oproj, H);
            }
            // post-ffn norm + residual
            k_rmsnorm<true><<<m, 256>>>(oproj, L.post_ffw, xn, H, POST_EPS);
            k_add_resid<<<(int)(((long long)m * H + 255) / 256), 256>>>(resid, xn, (long long)m * H);
            if (getenv("GLIMMER_DUMP_RESID")) {
                static FILE* rf = nullptr;
                if (!rf) rf = fopen(getenv("GLIMMER_DUMP_RESID"), "wb");
                if (rf) {
                    std::vector<bf16> hr((size_t)m * H);
                    cudaMemcpy(hr.data(), resid, (size_t)m * H * 2, cudaMemcpyDeviceToHost);
                    fwrite(hr.data(), 2, hr.size(), rf);
                }
            }
            if (getenv("GLIMMER_LAYERCHK")) {
                std::vector<bf16> hr((size_t)m * H);
                cudaMemcpy(hr.data(), resid, (size_t)m * H * 2, cudaMemcpyDeviceToHost);
                int nan = 0;
                float mx = -1e30f, amx = 0.f;
                for (size_t i = 0; i < hr.size(); i++) {
                    float v;
                    uint16_t hu;
                    memcpy(&hu, &hr[i], 2);
                    uint32_t uu = (uint32_t)hu << 16;
                    memcpy(&v, &uu, 4);
                    if (std::isnan(v)) nan++;
                    if (v > mx) mx = v;
                    if (fabsf(v) > amx) amx = fabsf(v);
                }
                printf("layer %d resid: nan=%d max=%.4f absmax=%.4f\n", l, nan, mx, amx);
            }
            CU(cudaMemcpy(xn, resid, (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
        }
        if (getenv("GLIMMER_NANCHK")) {
            // final norm: dump resid row 0 and out_norm, then the result
            std::vector<bf16> hr(H), hn(H), hx(H);
            cudaMemcpy(hr.data(), resid, H * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hn.data(), out_norm, H * 2, cudaMemcpyDeviceToHost);
            k_rmsnorm<true><<<1, 256>>>(resid, out_norm, xn, H, EPS);
            cudaMemcpy(hx.data(), xn, H * 2, cudaMemcpyDeviceToHost);
            auto f = [](bf16 b) {
                uint16_t hu;
                memcpy(&hu, &b, 2);
                uint32_t uu = (uint32_t)hu << 16;
                float v;
                memcpy(&v, &uu, 4);
                return v;
            };
            printf("final: resid0=%.4f norm0=%.4f xn0=%.4f | resid1=%.4f norm1=%.4f xn1=%.4f\n",
                   f(hr[0]), f(hn[0]), f(hx[0]), f(hr[1]), f(hn[1]), f(hx[1]));
            int nzn = 0;
            for (int i = 0; i < H; i++)
                if (f(hx[i]) != 0.f) nzn++;
            printf("final xn nonzero: %d / %d\n", nzn, H);
        }
        k_rmsnorm<true><<<m, 256>>>(resid, out_norm, xn, H, EPS);  // final norm
    }

    // ---------------------------------------------------------------- batch decode forward
    // m rows, row r belongs to slot_dev[r] at position pos_dev[r] (caller-prepared). GEMV <8> writes
    // the interleaved q/k/v layout directly; attention is per-slot (k_attn_dec_slot). Leaves the
    // final normed hidden in xn [m][H]; the caller runs the batch head + sampling.
    void forward_batch(int m) {
        const float kq_scale = 1.0f / sqrtf((float)HD);
        CU(cudaMemcpy(resid, emb_rows, (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
        k_rmsnorm<false><<<m, 256>>>(resid, nullptr, xn, H, EPS);  // embd norm: weightless
        CU(cudaMemcpy(resid, xn, (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
        // per-slot attention extents
        for (int s = 0; s < slots; s++) {
            npos_h[s] = slot_pos[s] + 1;
            los_h[s] = std::max(0, npos_h[s] - WIN);
        }
        CU(cudaMemcpy(npos_dev, npos_h.data(), slots * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(los_dev, los_h.data(), slots * 4, cudaMemcpyHostToDevice));
        for (int l = 0; l < NL; l++) {
            LayerW& L = layers[l];
            const bool local = (l % GLOBAL_EVERY) != GLOBAL_EVERY - 1;
            bf16* kvk = kv + (size_t)l * 2 * slots * cap * KV_ROW;
            bf16* kvv = kvk + (size_t)slots * cap * KV_ROW;  // V region of layer l
            k_rmsnorm<true><<<m, 256>>>(xn, L.attn_norm, cur, H, EPS);
            // qkv: GEMV <8> straight into the packed proj [m][PSTRIDE]
            k_gemv_q4k<8, bf16><<<QD, dim3(32, 8)>>>(L.q, cur, proj, QD, H, PSTRIDE, m);
            k_gemv_q4k<8, bf16><<<KD, dim3(32, 8)>>>(L.k, cur, proj + QD, KD, H, PSTRIDE, m);
            k_gemv_q4k<8, bf16><<<KD, dim3(32, 8)>>>(L.v, cur, proj + QD + KD, KD, H, PSTRIDE, m);
            k_qknorm_strided<<<dim3(QD / 128 + 2, m), 32>>>(proj, L.q_norm, QD / 128, L.k_norm, 2, PSTRIDE, EPS);
            if (local)
                k_rope_strided<<<dim3(QD / 128 + 2, m), 64>>>(proj, pos_dev, QD / 128, 2, PSTRIDE, ROPE_THETA);
            k_kv_write_slot<<<m, 128>>>(proj, kvk, kvv, slot_dev, QD, PSTRIDE, pos_dev, cap);
            // attention per-slot -> act [m][QD]
            if (local)
                k_attn_dec_slot<true><<<dim3(NH, m), 256>>>(proj, kvk, kvv, act, npos_dev, los_dev, cap, PSTRIDE,
                                                            kq_scale);
            else
                k_attn_dec_slot<false><<<dim3(NH, m), 256>>>(proj, kvk, kvv, act, npos_dev, los_dev, cap, PSTRIDE,
                                                             kq_scale);
            // gate: sigmoid(cur @ Wgate^T) * attn_out
            k_gemv_q4k<8, bf16><<<QD, dim3(32, 8)>>>(L.gate, cur, (bf16*)tmpf, QD, H, QD, m);
            k_sigmoid_mul_pack<<<(m * QD + 255) / 256, 256>>>(tmpf, act, gated, m * QD);
            // o_proj -> oproj [m][H]
            k_gemv_q4k<8, bf16><<<H, dim3(32, 8)>>>(L.o, gated, oproj, H, QD, H, m);
            // post-attn norm + residual
            k_rmsnorm<true><<<m, 256>>>(oproj, L.post_attn, xn, H, POST_EPS);
            k_add_resid<<<(int)(((long long)m * H + 255) / 256), 256>>>(resid, xn, (long long)m * H);
            // FFN
            k_rmsnorm<true><<<m, 256>>>(resid, L.ffn_norm, cur, H, EPS);
            k_gemv_q4k<8, bf16><<<I, dim3(32, 8)>>>(L.fg, cur, (bf16*)tmpf, I, H, I, m);
            k_gemv_q4k<8, bf16><<<I, dim3(32, 8)>>>(L.fu, cur, (bf16*)(tmpf + (size_t)8 * I), I, H, I, m);
            k_silu_mul<<<(int)(((long long)m * I + 255) / 256), 256>>>((bf16*)tmpf, (bf16*)(tmpf + (size_t)8 * I), act, (long long)m * I);
            k_gemv_q4k<8, bf16><<<H, dim3(32, 8)>>>(L.fd, act, oproj, H, I, H, m);
            // post-ffn norm + residual
            k_rmsnorm<true><<<m, 256>>>(oproj, L.post_ffw, xn, H, POST_EPS);
            k_add_resid<<<(int)(((long long)m * H + 255) / 256), 256>>>(resid, xn, (long long)m * H);
            CU(cudaMemcpy(xn, resid, (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
        }
        k_rmsnorm<true><<<m, 256>>>(resid, out_norm, xn, H, EPS);  // final norm
    }

    // batch head: xn [m][H] -> logits_batch [m][VOCAB] (softcapped) -> greedy/sampled per row.
    // Per-row GEMV<1> (the head is 202048 rows; m is small, and GEMV<8> would read past xn when
    // m < 8). Weights are read m times, but the head is ~2.7 GB of the 15.7 GB total.
    void head_batch(int m, int* out) {
        for (int r = 0; r < m; r++) {
            k_gemv_q4k<1><<<VOCAB, dim3(32, 8)>>>(head, xn + (size_t)r * H,
                                                  logits_batch + (size_t)r * VOCAB, VOCAB, H, VOCAB);
        }
        k_softcap<<<(m * VOCAB + 255) / 256, 256>>>(logits_batch, m * VOCAB, LOGIT_SCALE, SOFTCAP);
        std::vector<float> lg((size_t)m * VOCAB);
        CU(cudaMemcpy(lg.data(), logits_batch, (size_t)m * VOCAB * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < m; r++) out[r] = sample_row(lg.data() + (size_t)r * VOCAB);
    }

    // lm head on the last row of xn -> logits (softcapped) -> sampled token
    int head_sample() {
        k_gemv_q4k<1><<<VOCAB, dim3(32, 8)>>>(head, xn, logits, VOCAB, H);
        k_softcap<<<(VOCAB + 255) / 256, 256>>>(logits, VOCAB, LOGIT_SCALE, SOFTCAP);
        CU(cudaMemcpy(logits_host.data(), logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        return sample_row(logits_host.data());
    }

    int sample_row(const float* lg) {
        if (temp <= 0.f) {  // greedy
            int best = 0;
            float bv = lg[0];
            for (int i = 1; i < VOCAB; i++)
                if (lg[i] > bv) {
                    bv = lg[i];
                    best = i;
                }
            return best;
        }
        std::vector<float> v(lg, lg + VOCAB);
        const float inv_t = 1.f / temp;
        for (float& x : v) x *= inv_t;
        float mx = *std::max_element(v.begin(), v.end());
        if (min_p > 0.f) {
            const float thr = min_p * mx;
            for (float& x : v)
                if (x < thr) x = -1e30f;
        }
        if (top_k > 0 && top_k < VOCAB) {
            std::partial_sort(v.begin(), v.begin() + top_k, v.end(), std::greater<float>());
            for (int i = top_k; i < VOCAB; i++) v[i] = -1e30f;
        }
        if (top_p < 1.f) {
            std::sort(v.begin(), v.end(), std::greater<float>());
            float sum = 0.f;
            for (float x : v) sum += expf(x - mx);
            float acc = 0.f;
            int keep = VOCAB;
            for (int i = 0; i < VOCAB; i++) {
                acc += expf(v[i] - mx) / sum;
                if (acc >= top_p) {
                    keep = i + 1;
                    break;
                }
            }
            for (int i = keep; i < VOCAB; i++) v[i] = -1e30f;
        }
        float sum = 0.f;
        for (float x : v) sum += expf(x - mx);
        std::uniform_real_distribution<float> uni(0.f, 1.f);
        const float r = uni(rng) * sum;
        float acc = 0.f;
        for (int i = 0; i < VOCAB; i++) {
            acc += expf(v[i] - mx);
            if (r <= acc) return i;
        }
        return VOCAB - 1;
    }

    bool load_impl() {
        CU(cudaSetDevice(dev));
        CB(cublasCreate(&bl));
        std::string err;
        std::string main_gguf = cfg.main_file;
        if (main_gguf.empty()) {
            // the single main GGUF of the directory (not mmproj / dflash)
            std::vector<std::string> cands;
            DIR* d = opendir(cfg.gguf_dir.c_str());
            if (d) {
                while (dirent* e = readdir(d)) {
                    std::string n = e->d_name;
                    if (n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0 &&
                        n.find("mmproj") == std::string::npos && n.find("dflash") == std::string::npos)
                        cands.push_back(n);
                }
                closedir(d);
            }
            if (cands.size() != 1) {
                fprintf(stderr, "glimmer: %d candidate GGUFs in %s (set Config::main_file)\n",
                        (int)cands.size(), cfg.gguf_dir.c_str());
                return false;
            }
            main_gguf = cfg.gguf_dir + "/" + cands[0];
        }
        if (!gg.add_file(main_gguf, &err)) {
            fprintf(stderr, "glimmer: %s\n", err.c_str());
            return false;
        }
        std::string arch;
        gg.kv("general.architecture", &arch);
        if (arch != "muse-glimmer") {
            fprintf(stderr, "glimmer: unexpected architecture %s\n", arch.c_str());
            return false;
        }
        uint64_t u;
        if (!gg.kv_u64("muse-glimmer.block_count", &u) || u != NL ||
            !gg.kv_u64("muse-glimmer.embedding_length", &u) || u != H) {
            fprintf(stderr, "glimmer: dims mismatch\n");
            return false;
        }
        emb = up_q4k(need("token_embd.weight"));
        head = up_q4k(need("output.weight"));
        out_norm = up_small(need("output_norm.weight"));
        for (int l = 0; l < NL; l++) {
            LayerW& L = layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.q = up_q4k(need((p + "attn_q.weight").c_str()));
            L.k = up_q4k(need((p + "attn_k.weight").c_str()));
            L.v = up_q4k(need((p + "attn_v.weight").c_str()));
            L.gate = up_q4k(need((p + "attn_gate.weight").c_str()));
            L.o = up_q4k(need((p + "attn_output.weight").c_str()));
            L.fg = up_q4k(need((p + "ffn_gate.weight").c_str()));
            L.fu = up_q4k(need((p + "ffn_up.weight").c_str()));
            L.fd = up_q4k(need((p + "ffn_down.weight").c_str()));
            L.attn_norm = up_small(need((p + "attn_norm.weight").c_str()));
            L.ffn_norm = up_small(need((p + "ffn_norm.weight").c_str()));
            L.post_attn = up_small(need((p + "post_attention_norm.weight").c_str()));
            L.post_ffw = up_small(need((p + "post_ffw_norm.weight").c_str()));
            L.q_norm = up_small(need((p + "attn_q_norm.weight").c_str()));
            L.k_norm = up_small(need((p + "attn_k_norm.weight").c_str()));
        }
        cap = cfg.max_ctx;
        slots = cfg.slots > 0 ? cfg.slots : 1;
        // guard: KV [NL][2][slots][cap] must fit alongside the 15.7 GB weights
        {
            const size_t kv_bytes = (size_t)NL * 2 * slots * cap * KV_ROW * 2;
            if (kv_bytes > 6ULL * 1024 * 1024 * 1024) {
                fprintf(stderr,
                        "glimmer: KV %zu MiB too large for %d slots x cap %d (weights 15.7 GiB); cap reduced\n",
                        kv_bytes >> 20, slots, cap);
                cap = (int)(6ULL * 1024 * 1024 * 1024 / ((size_t)NL * 2 * slots * KV_ROW * 2));
                cap = (cap / 64) * 64;
            }
        }
        CU(cudaMalloc(&kv, (size_t)NL * 2 * slots * cap * KV_ROW * 2));
        CU(cudaMalloc(&resid, (size_t)cfg.chunk * H * 2));
        CU(cudaMalloc(&xn, (size_t)cfg.chunk * H * 2));
        CU(cudaMalloc(&cur, (size_t)cfg.chunk * H * 2));
        CU(cudaMalloc(&proj, (size_t)cfg.chunk * PSTRIDE * 2));
        CU(cudaMalloc(&oproj, (size_t)cfg.chunk * H * 2));
        CU(cudaMalloc(&act, (size_t)cfg.chunk * I * 2));
        CU(cudaMalloc(&ubuf, (size_t)cfg.chunk * I * 2));
        CU(cudaMalloc(&gated, (size_t)cfg.chunk * QD * 2));
        CU(cudaMalloc(&emb_rows, (size_t)cfg.chunk * H * 2));
        CU(cudaMalloc(&ws, (size_t)I * H * 2));
        CU(cudaMalloc(&tmpf, (size_t)16 * I * 4));  // batch GEMV scratch: 2 x 8 rows x I floats (fg+fu)
        CU(cudaMalloc(&logits, VOCAB * 4));
        CU(cudaMalloc(&logits_batch, (size_t)slots * VOCAB * 4));
        CU(cudaMalloc(&pos_dev, cfg.chunk * 4));
        CU(cudaMalloc(&tok_dev, cfg.chunk * 4));
        CU(cudaMalloc(&slot_dev, cfg.chunk * 4));
        CU(cudaMalloc(&npos_dev, slots * 4));
        CU(cudaMalloc(&los_dev, slots * 4));
        slot_pos = new int[slots]();
        slot_active = new int[slots]();
        last_tok = new int[slots]();
        npos_h.resize(slots);
        los_h.resize(slots);
        logits_host.resize(VOCAB);
        return true;
    }
};

Engine::Engine(const Config& cfg) { im_ = new Impl(); im_->cfg = cfg; }

bool Engine::load() { return im_->load_impl(); }
Engine::~Engine() { delete im_; }

Engine* create(const Config& cfg) {
    Engine* e = new Engine(cfg);
    if (!e->load()) {
        delete e;
        return nullptr;
    }
    e->max_ctx_ = e->im_->cap;
    e->slots_ = e->im_->slots;
    return e;
}
void destroy(Engine* e) { delete e; }

// ---------------------------------------------------------------- public ops

// prefill into slot s (slot 0 = the original single-sequence path; im.pos tracks it)
int Engine::prefill_slot(int slot, const int* ids, int n) {
    Impl& im = *im_;
    if (n <= 0 || slot < 0 || slot >= im.slots) return -1;
    if (slot == 0) {
        if (im.pos + n > im.cap) return -1;
    } else if (im.slot_pos[slot] + n > im.cap) {
        return -1;
    }
    int p0 = 0;
    int mlast = 0;
    std::vector<int> hslot;
    while (p0 < n) {
        const int m = std::min(im.cfg.chunk, n - p0);
        std::vector<int> hpos(m), htok(m);
        hslot.assign(m, slot);
        for (int i = 0; i < m; i++) {
            hpos[i] = p0 + i;
            htok[i] = ids[p0 + i];
        }
        CU(cudaMemcpy(im.pos_dev, hpos.data(), m * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(im.tok_dev, htok.data(), m * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(im.slot_dev, hslot.data(), m * 4, cudaMemcpyHostToDevice));
        k_deq_emb_rows<<<m, dim3(32, 8)>>>(im.emb, im.tok_dev, im.emb_rows, H);
        im.forward(m, p0);
        p0 += m;
        mlast = m;
    }
    (void)mlast;
    // head on the last row of xn (xn holds the last chunk's mlast rows)
    const int rows = mlast;
    k_gemv_q4k<1><<<VOCAB, dim3(32, 8)>>>(im.head, im.xn + (size_t)(rows - 1) * H, im.logits, VOCAB, H);
    k_softcap<<<(VOCAB + 255) / 256, 256>>>(im.logits, VOCAB, LOGIT_SCALE, SOFTCAP);
    CU(cudaMemcpy(im.logits_host.data(), im.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
    const int t = im.sample_row(im.logits_host.data());
    if (slot == 0) {
        im.pos = n;
        im.slot_pos[0] = n;
        im.slot_active[0] = 1;
        im.last_tok[0] = t;
    } else {
        im.slot_pos[slot] = n;
        im.slot_active[slot] = 1;
        im.last_tok[slot] = t;
    }
    return t;
}

int Engine::prefill(const int* ids, int n) { return prefill_slot(0, ids, n); }

// batch decode step: one GEMV pass over the active slots' rows (weights read once).
// Rows are processed in chunks of at most 8 (the GEMV<8> tile); > 8 active slots run as
// sequential chunks (still one weight-read pass per chunk).
void Engine::step_batch(const int* tok, int* out) {
    Impl& im = *im_;
    std::vector<int> rows;
    for (int s = 0; s < im.slots; s++)
        if (im.slot_active[s] && im.slot_pos[s] + 1 <= im.cap) rows.push_back(s);
    const int n = (int)rows.size();
    if (n == 0) return;
    for (int c0 = 0; c0 < n; c0 += 8) {
        const int m = std::min(8, n - c0);
        std::vector<int> hpos(m), htok(m), hslot(m);
        for (int i = 0; i < m; i++) {
            const int s = rows[c0 + i];
            hpos[i] = im.slot_pos[s];
            htok[i] = tok ? tok[s] : im.last_tok[s];
            hslot[i] = s;
        }
        CU(cudaMemcpy(im.pos_dev, hpos.data(), m * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(im.tok_dev, htok.data(), m * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(im.slot_dev, hslot.data(), m * 4, cudaMemcpyHostToDevice));
        k_deq_emb_rows<<<m, dim3(32, 8)>>>(im.emb, im.tok_dev, im.emb_rows, H);
        im.forward_batch(m);
        im.head_batch(m, out + c0);
        for (int i = 0; i < m; i++) {
            im.slot_pos[rows[c0 + i]] += 1;
            im.last_tok[rows[c0 + i]] = out[c0 + i];
        }
    }
}

int Engine::decode(int tok) {
    Impl& im = *im_;
    if (im.pos + 1 > im.cap) return -1;
    CU(cudaMemcpy(im.tok_dev, &tok, 4, cudaMemcpyHostToDevice));
    int hpos = im.pos;
    CU(cudaMemcpy(im.pos_dev, &hpos, 4, cudaMemcpyHostToDevice));
    k_deq_emb_rows<<<1, dim3(32, 8)>>>(im.emb, im.tok_dev, im.emb_rows, H);
    im.forward(1, im.pos);
    im.pos++;
    const int t = im.head_sample();
    if (getenv("GLIMMER_DUMP_DECLOGITS")) {
        static FILE* df = nullptr;
        if (!df) df = fopen(getenv("GLIMMER_DUMP_DECLOGITS"), "wb");
        if (df) {
            fwrite(im.logits_host.data(), 4, VOCAB, df);
            int ti = t;
            fwrite(&ti, 4, 1, df);
        }
    }
    return t;
}

void Engine::set_sampling(float temperature, float top_p_, int top_k_, float min_p_, unsigned long long seed) {
    Impl& im = *im_;
    im.temp = temperature;
    im.top_p = top_p_;
    im.top_k = top_k_;
    im.min_p = min_p_;
    im.seed_ = seed;
    im.rng.seed(seed ? seed : 1234);
}

void Engine::reset() {
    Impl& im = *im_;
    im.pos = 0;
    for (int s = 0; s < im.slots; s++) {
        im.slot_pos[s] = 0;
        im.slot_active[s] = 0;
        im.last_tok[s] = 0;
    }
}

void Engine::logits(float* out, int row) {
    Impl& im = *im_;
    (void)row;
    cudaMemcpy(out, im.logits, VOCAB * 4, cudaMemcpyDeviceToHost);
}

int q4k_selftest(int dev) {
    CU(cudaSetDevice(dev));
    // ---- 1. dequant: 4 synthetic blocks with random bytes
    const int NB = 4;
    std::vector<uint8_t> blocks(NB * 144);
    std::mt19937 rng(42);
    for (auto& b : blocks) b = (uint8_t)(rng() & 0xFF);
    // make the fp16 d/dmin sane (nonzero, finite)
    for (int i = 0; i < NB; i++) {
        uint16_t hd = 0x3C00;  // 1.0
        uint16_t hm = 0x3800;  // 0.5
        memcpy(&blocks[i * 144], &hd, 2);
        memcpy(&blocks[i * 144 + 2], &hm, 2);
    }
    std::vector<float> ref(NB * 256);
    for (int i = 0; i < NB; i++) ref_deq_q4k(&blocks[i * 144], &ref[i * 256]);
    uint8_t* dblocks;
    CU(cudaMalloc(&dblocks, blocks.size()));
    CU(cudaMemcpy(dblocks, blocks.data(), blocks.size(), cudaMemcpyHostToDevice));
    bf16* dout;
    CU(cudaMalloc(&dout, NB * 256 * 2));
    k_deq_q4k_rows<<<1, dim3(32, NB)>>>(dblocks, dout, NB, 256);
    std::vector<bf16> dout_h(NB * 256);
    CU(cudaMemcpy(dout_h.data(), dout, NB * 256 * 2, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < NB * 256; i++) {
        // the device stores bf16: compare after rounding the host reference to bf16 as well
        const float a = ref[i], b = bf2f_host(dout_h[i]);
        float ar;
        {
            uint32_t u;
            memcpy(&u, &a, 4);
            u = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
            u <<= 16;
            memcpy(&ar, &u, 4);
        }
        if (fabsf(ar - b) > 1e-6f) {
            if (bad < 5) printf("deq mismatch [%d]: ref %f dev %f\n", i, a, b);
            bad++;
        }
    }
    printf("deq selftest: %d blocks, %d mismatches\n", NB, bad);
    // ---- 2. GEMV: W [2][512] Q4_K (2 blocks/row), x [512], y = W x
    const int N = 2, K = 512, NBLK = K / 256;
    std::vector<uint8_t> w2((size_t)N * NBLK * 144);
    for (size_t i = 0; i < w2.size(); i++) w2[i] = (uint8_t)(rng() & 0xFF);
    for (int r = 0; r < N; r++)
        for (int b = 0; b < NBLK; b++) {
            uint16_t hd = 0x3C00, hm = 0x3A00;
            memcpy(&w2[((size_t)r * NBLK + b) * 144], &hd, 2);
            memcpy(&w2[((size_t)r * NBLK + b) * 144 + 2], &hm, 2);
        }
    std::vector<bf16> xh(K);
    for (int i = 0; i < K; i++) xh[i] = h_f2bf((float)((i * 37) % 101) * 0.01f - 0.5f);
    // host reference y
    std::vector<float> yref(N, 0.f);
    for (int r = 0; r < N; r++)
        for (int b = 0; b < NBLK; b++) {
            float vals[256];
            ref_deq_q4k(&w2[((size_t)r * NBLK + b) * 144], vals);
            for (int j = 0; j < 256; j++) yref[r] += vals[j] * bf2f_host(xh[b * 256 + j]);
        }
    uint8_t* dw2;
    CU(cudaMalloc(&dw2, w2.size()));
    CU(cudaMemcpy(dw2, w2.data(), w2.size(), cudaMemcpyHostToDevice));
    bf16* dx;
    CU(cudaMalloc(&dx, K * 2));
    CU(cudaMemcpy(dx, xh.data(), K * 2, cudaMemcpyHostToDevice));
    float* dy;
    CU(cudaMalloc(&dy, N * 4));
    k_gemv_q4k<1><<<N, dim3(32, 8)>>>(dw2, dx, dy, N, K);
    std::vector<float> dyh(N);
    CU(cudaMemcpy(dyh.data(), dy, N * 4, cudaMemcpyDeviceToHost));
    int bad2 = 0;
    for (int r = 0; r < N; r++) {
        const float a = yref[r], b = dyh[r];
        if (fabsf(a - b) > 1e-2f * fabsf(a) + 1e-2f) {
            printf("gemv mismatch row %d: ref %f dev %f\n", r, a, b);
            bad2++;
        }
    }
    printf("gemv selftest: %d rows, %d mismatches\n", N, bad2);
    cudaFree(dblocks); cudaFree(dout); cudaFree(dw2); cudaFree(dx); cudaFree(dy);
    return (bad == 0 && bad2 == 0) ? 0 : 1;
}

// ---------------------------------------------------------------- C API (server / external binders)

extern "C" {

void* glimmer_create(const char* gguf_dir, const char* devices, int max_ctx, int chunk) {
    Config cfg;
    cfg.gguf_dir = gguf_dir ? gguf_dir : "";
    cfg.max_ctx = max_ctx > 0 ? max_ctx : 32768;
    cfg.chunk = chunk > 0 ? chunk : 1024;
    if (devices && *devices) {
        cfg.devices.clear();
        const char* p = devices;
        while (*p) {
            cfg.devices.push_back(atoi(p));
            p = strpbrk(p, ", ");
            if (p && *p) p++;
        }
    }
    Engine* e = create(cfg);
    return e;
}
void glimmer_destroy(void* e) { destroy((Engine*)e); }
int glimmer_prefill(void* e, const int* ids, int n) { return ((Engine*)e)->prefill(ids, n); }
int glimmer_decode(void* e, int tok) { return ((Engine*)e)->decode(tok); }
int glimmer_prefill_slot(void* e, int slot, const int* ids, int n) {
    return ((Engine*)e)->prefill_slot(slot, ids, n);
}
void glimmer_step_batch(void* e, const int* tok, int* out) { ((Engine*)e)->step_batch(tok, out); }
int glimmer_num_slots(void* e) { return ((Engine*)e)->num_slots(); }
void glimmer_set_sampling(void* e, float temperature, float top_p, int top_k, float min_p,
                          unsigned long long seed) {
    ((Engine*)e)->set_sampling(temperature, top_p, top_k, min_p, seed);
}
int glimmer_max_context(void* e) { return ((Engine*)e)->max_context(); }
int glimmer_vocab(void* e) { return ((Engine*)e)->vocab(); }
int glimmer_pos(void* e) { return ((Engine*)e)->pos(); }
void glimmer_reset(void* e) { ((Engine*)e)->reset(); }

}  // extern "C"

}  // namespace glimmer