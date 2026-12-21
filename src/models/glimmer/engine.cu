// Glimmer engine implementation (v2: tensor-parallel over 1-2 cards, Q4_K native weights).
// Load: GGUF mmap -> Q4_K blocks uploaded as-is (row-split for q/gate/ffn_gate/ffn_up/lm_head via
// contiguous byte ranges; column-split for attn_output/ffn_down via cudaMemcpy2D block ranges --
// Q4_K blocks are 256 columns and every split point is block-aligned, so the split is a pure byte
// slice: no dequantization, no requantization, weights stay compressed on both cards).
// k/v projections and the KV cache are REPLICATED (2 KV heads, window/GQA needs both locally; the
// replication costs 2x0.96 MB/layer of reads, negligible next to the 272 MB/layer of split weights).
// Decode: GEMV reads the Q4_K blocks directly (bandwidth-bound, compressed). Prefill: per layer,
// dequant the local shard into a bf16 workspace and run cublas.
// TP collectives: k_ar_fused fuses the all-reduce of the o_proj / ffn_down partials with the
// residual add and the post-norm (Glimmer: x = resid + norm(sublayer(x))); k_ag_assemble gathers the
// split lm-head logits. Transport is P2P SM stores + flag/cons words (comm.cuh's design, slimmed);
// ngpu == 1 degenerates to the exact single-card arithmetic of v1.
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
            abort();                                                                                                \
        }                                                                                                          \
    } while (0)

namespace {

constexpr int KV_ROW = NKV * HD;      // 256 bf16 per K (or V) row per layer
constexpr int NGMAX = 2;              // cards this engine runs on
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
    const uint8_t* q = nullptr;    // Q4_K [QD_loc][H]   (row-split by q head)
    const uint8_t* k = nullptr;    // Q4_K [KD][H]       (replicated)
    const uint8_t* v = nullptr;    // Q4_K [KD][H]       (replicated)
    const uint8_t* gate = nullptr; // Q4_K [QD_loc][H]   (row-split by q head)
    const uint8_t* o = nullptr;    // Q4_K [H][QD_loc]   (column-split by q head)
    const uint8_t* fg = nullptr;   // Q4_K [I_loc][H]    (row-split)
    const uint8_t* fu = nullptr;   // Q4_K [I_loc][H]    (row-split)
    const uint8_t* fd = nullptr;   // Q4_K [H][I_loc]    (column-split)
    bf16* attn_norm = nullptr;     // [H] bf16 (replicated)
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
    int ngpu = 1;
    int devs[NGMAX] = {0, 1};
    cublasHandle_t bl[NGMAX] = {nullptr, nullptr};

    // TP geometry (this engine's rank is always the calling thread's current device; the host
    // issues both ranks' kernels interleaved per layer, so every rank's state lives side by side)
    int QD_loc = QD;    // local q dim (4096 / ngpu)
    int I_loc = I;      // local FFN intermediate
    int V_loc = VOCAB;  // local vocab rows of the lm head
    int NH_loc = NH;    // local q heads
    int pstride = QD + 2 * KD;

    // weights on the device, per rank (Q4_K raw blocks / bf16 small tensors)
    const uint8_t* emb[NGMAX] = {nullptr, nullptr};   // Q4_K [VOCAB][H] (replicated)
    const uint8_t* head[NGMAX] = {nullptr, nullptr};  // Q4_K [V_loc][H] (row-split)
    bf16* out_norm[NGMAX] = {nullptr, nullptr};       // [H] (replicated)
    LayerW LW[NGMAX][NL];

    // KV cache: REPLICATED on both ranks. per layer, per K/V, per slot: [NL][2][slots][cap][KV_ROW]
    bf16* kv[NGMAX] = {nullptr, nullptr};
    int cap = 0;
    int slots = 1;

    bf16* kv_region(int rk, int l, int is_v, int slot) const {
        return kv[rk] + ((size_t)l * 2 + is_v) * (size_t)slots * cap * KV_ROW + (size_t)slot * cap * KV_ROW;
    }

    // scratch, per rank
    bf16 *resid[NGMAX] = {nullptr}, *xn[NGMAX] = {nullptr}, *cur[NGMAX] = {nullptr};
    bf16* proj[NGMAX] = {nullptr};    // [chunk][pstride] packed q/k/v
    bf16* oproj[NGMAX] = {nullptr};   // [chunk][H] o_proj / ffn_down output (= prefill AR partial)
    bf16* act[NGMAX] = {nullptr};     // [chunk][I_loc] FFN gate / silu result
    bf16* ubuf[NGMAX] = {nullptr};    // [chunk][I_loc] FFN up
    bf16* gated[NGMAX] = {nullptr};   // [chunk][QD_loc] gated attn output
    bf16* emb_rows[NGMAX] = {nullptr};  // [chunk][H]
    bf16* ws[NGMAX] = {nullptr};        // prefill weight workspace (I_loc*H bf16)
    float* tmpf[NGMAX] = {nullptr};     // decode GEMV output scratch
    float* ar_part[NGMAX] = {nullptr};  // decode AR partial [8][H] fp32 (o / ffn_down output)
    float* logits[NGMAX] = {nullptr};   // [V_loc] local head half
    float* logits_full = nullptr;       // [VOCAB] gathered full row (rank 0 samples from it)
    int* pos_dev[NGMAX] = {nullptr};
    int* tok_dev[NGMAX] = {nullptr};
    int* slot_dev[NGMAX] = {nullptr};
    float* logits_batch[NGMAX] = {nullptr};  // [slots][V_loc]
    float* logits_batch_full = nullptr;      // [slots][VOCAB]
    int* slot_pos = nullptr;                 // [slots] host side
    int* slot_active = nullptr;
    int* last_tok = nullptr;
    int* npos_dev[NGMAX] = {nullptr};
    int* los_dev[NGMAX] = {nullptr};
    std::vector<int> npos_h, los_h;

    // TP collectives (ngpu == 2): asynchronous flag/cons P2P protocol (k_ar_fused / k_ag_logits).
    // Each rank's ctl words [flag[2], cons[2], doneW, doneR]; the peer writes this rank's flag /
    // cons over P2P. ar_idx is the host-side call index (identical on both ranks because the host
    // issues the two ranks' collectives in lock-step); two slots (idx parity) let a fast rank run
    // one collective ahead. ar_recv[r] / ag_recv[r] are this rank's receive buffers (the peer
    // stores its rows / logit half here over P2P).
    unsigned* ctl[NGMAX] = {nullptr, nullptr};
    char* ar_recv[NGMAX] = {nullptr, nullptr};   // 2 slots x [8][H] fp32 (decode) / [chunk][H] bf16
    char* ag_recv[NGMAX] = {nullptr, nullptr};   // 2 slots x [8][V_loc] fp32
    TpCtl tp_ar[NGMAX], tp_ag[NGMAX];
    unsigned ar_idx[NGMAX] = {1, 1};  // call index (1-based: 0 is the "never used" sentinel)
    // DMA AR transport: each rank copies its partial into the peer's recv on its own AR stream,
    // records an event, and the peer's stream waits on it (cross-device event) -- this syncs only
    // the copy, not the whole device, so the two cards' compute overlaps across the collective.
    cudaStream_t ar_st[NGMAX] = {nullptr, nullptr};
    cudaEvent_t ar_ev[NGMAX][2] = {{nullptr, nullptr}, {nullptr, nullptr}};  // [rank][parity]
    bool tp_on = false;

    // sampling state
    float temp = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = -1;
    unsigned long long seed_ = 1234;
    std::mt19937_64 rng{1234};
    std::vector<float> logits_host;

    int pos = 0;  // tokens in the current sequence (slot 0)

    const GgTensor* need(const char* name) {
        const GgTensor* t = gg.find(name);
        if (!t || !t->sized) {
            fprintf(stderr, "glimmer: missing tensor %s\n", name);
            abort();
        }
        return t;
    }

    bf16* up_small(int rk, const GgTensor* t) {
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
        CU(cudaSetDevice(devs[rk]));
        CU(cudaMalloc(&d, n * 2));
        CU(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
        return d;
    }

    const uint8_t* up_q4k(int rk, const GgTensor* t) {
        uint8_t* d;
        CU(cudaSetDevice(devs[rk]));
        CU(cudaMalloc(&d, t->nbytes));
        CU(cudaMemcpy(d, t->data, t->nbytes, cudaMemcpyHostToDevice));
        return d;
    }

    // Q4_K [N][K] row range [row0, row0+nrows): contiguous bytes (rows are nblk*144 B each)
    const uint8_t* up_q4k_rows(int rk, const GgTensor* t, uint64_t row0, uint64_t nrows) {
        const uint64_t nblk = t->ne[0] / 256;
        const uint64_t bytes = nrows * nblk * 144;
        uint8_t* d;
        CU(cudaSetDevice(devs[rk]));
        CU(cudaMalloc(&d, bytes));
        CU(cudaMemcpy(d, t->data + row0 * nblk * 144, bytes, cudaMemcpyHostToDevice));
        return d;
    }

    // Q4_K [N][K] column range of Q4_K blocks [blk0, blk0+nblk2): one cudaMemcpy2D (the blocks of
    // a row are contiguous; rows are strided by the full nblk*144). Pure byte slice -- the Q4_K
    // codes are never touched.
    const uint8_t* up_q4k_cols(int rk, const GgTensor* t, uint64_t blk0, uint64_t nblk2) {
        const uint64_t nblk = t->ne[0] / 256;
        uint64_t rows, cols;
        if (!gg.dims2(t, &rows, &cols)) {
            fprintf(stderr, "glimmer: %s is not 2-D\n", t->name.c_str());
            abort();
        }
        const size_t spitch = (size_t)nblk * 144, dpitch = (size_t)nblk2 * 144, width = dpitch;
        uint8_t* d;
        CU(cudaSetDevice(devs[rk]));
        CU(cudaMalloc(&d, rows * dpitch));
        CU(cudaMemcpy2D(d, dpitch, t->data + blk0 * 144, spitch, width, rows, cudaMemcpyHostToDevice));
        return d;
    }

    // Y[m][N] (row-major, ld) = X[m][K] @ W[N][K]^T, W bf16 row-major, on rank rk
    void gemm(int rk, const bf16* W, int N, int K, const bf16* X, int m, bf16* Y, int ld) {
        const float alpha = 1.f, beta = 0.f;
        CB(cublasSetStream(bl[rk], nullptr));
        CB(cublasGemmEx(bl[rk], CUBLAS_OP_T, CUBLAS_OP_N, N, m, K, &alpha, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K,
                        &beta, Y, CUDA_R_16BF, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    void deq_to_ws(int rk, const uint8_t* wq4k, int N, int K) {
        const int nblk = K / 256;
        const long long total = (long long)N * nblk;
        const int nwarp = 8;
        const int grid = (int)std::min<long long>((total + nwarp - 1) / nwarp, 16384);
        CU(cudaSetDevice(devs[rk]));
        k_deq_q4k_rows<<<grid, dim3(32, nwarp)>>>(wq4k, ws[rk], N, K);
    }

    // ---------------------------------------------------------------- TP collectives (host side)
    // All-reduce of the o_proj / ffn_down partials, fused with the residual add and the post-norm
    // (Glimmer: x = resid + norm(sublayer(x))). Transport: cudaMemcpyPeerAsync moves each card's
    // partial into the peer's receive buffer (DMA over P2P, no device-side spinning -- robust),
    // the host syncs both cards, then each card reduces locally. Arithmetic: v = own + peer (fp32
    // commutative -> identical on both ranks), xb = bf16(v), xn = bf16(rmsnorm(xb) * w),
    // resid += xn. ngpu == 1 runs the v1 local chain. (The first attempt used a device-side
    // flag/cons P2P protocol; it raced under the engine's launch pattern -- replaced by DMA.)
    // partial: [m][H] fp32 (decode m==1 path) or bf16 (prefill/batch path); the peer copy moves
    // the same bytes, so both ranks reduce identical values.
    // All-reduce fused with the residual add and the post-norm (Glimmer: x = resid + norm(sub(x))),
    // asynchronous over P2P (k_ar_fused: SM-store the partial into the peer's recv, flag/cons words
    // sync the two generations; no host-side全同步). The host issues the two ranks' collectives of
    // one stage in lock-step (forward's stage-interleaved layer body), so ar_idx stays identical
    // across ranks. Arithmetic: v = own + peer (fp32 commutative -> identical on both ranks),
    // xb = bf16(v), xn = bf16(rmsnorm(xb) * w), resid += xn. ngpu == 1 runs the v1 local chain.
    void ar_launch(int rk, bool fp32, int m, bf16* resid_buf, const void* partial, const bf16* norm_w, float eps,
                   bf16* xn_buf) {
        if (!tp_on) {  // single card: plain local chain (identical arithmetic to v1)
            CU(cudaSetDevice(devs[rk]));
            if (fp32) {
                k_pack_f32_bf16<<<(m * H + 255) / 256, 256>>>((const float*)partial, oproj[rk], m * H);
                k_rmsnorm<true><<<m, 256>>>(oproj[rk], norm_w, xn_buf, H, eps);
                k_add_resid<<<(int)(((long long)m * H + 255) / 256), 256>>>(resid_buf, xn_buf, (long long)m * H);
            } else {
                k_rmsnorm<true><<<m, 256>>>((const bf16*)partial, norm_w, xn_buf, H, eps);
                k_add_resid<<<(int)(((long long)m * H + 255) / 256), 256>>>(resid_buf, xn_buf, (long long)m * H);
            }
            return;
        }
        // (the three-phase form below: ar_copy / ar_sync_events / ar_reduce)
    }
    // phase 1: my partial -> the peer's recv on my AR stream, then record my event
    void ar_copy(int rk, bool fp32, int m, const void* partial) {
        if (!tp_on) return;
        const int pj = 1 - rk;
        const size_t bytes = fp32 ? (size_t)m * H * 4 : (size_t)m * H * 2;
        const unsigned idx = ar_idx[rk]++;
        const int parity = idx & 1;
        CU(cudaSetDevice(devs[rk]));
        // default stream: ordered after the stage-2 GEMM that produced `partial` (the AR stream
        // would not see it)
        CU(cudaMemcpyPeerAsync(ar_recv[pj], devs[pj], partial, devs[rk], bytes, nullptr));
    }
    // phase 2: each rank's AR stream waits for the PEER's copy event of this parity (cross-device
    // event wait: syncs only the copy, not the whole device, so compute overlaps across ranks)
    void ar_sync_events() {
        if (!tp_on) return;
        // The copies run on the default streams (ordered after each rank's partial GEMM); sync both
        // cards so every rank's recv buffer holds the peer's rows before any reduce reads it.
        // (Cross-device event waits proved unreliable on this 4090 + peer-access-patch box; the
        // full-device sync is the price of correctness here, and its overhead is measured/reported.)
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            CU(cudaDeviceSynchronize());
        }
    }
    // phase 3: local reduce on the DEFAULT stream. The default stream already waits for the peer's
    // copy (ar_sync_events put that wait on it), and the following FFN kernels are on the same
    // stream, so they are ordered after the reduce -- no extra sync needed.
    void ar_reduce(int rk, bool fp32, int m, bf16* resid_buf, const void* partial, const bf16* norm_w, float eps,
                   bf16* xn_buf) {
        if (!tp_on) {  // single card: plain local chain (identical arithmetic to v1)
            CU(cudaSetDevice(devs[rk]));
            if (fp32) {
                k_pack_f32_bf16<<<(m * H + 255) / 256, 256>>>((const float*)partial, oproj[rk], m * H);
                k_rmsnorm<true><<<m, 256>>>(oproj[rk], norm_w, xn_buf, H, eps);
                k_add_resid<<<(int)(((long long)m * H + 255) / 256), 256>>>(resid_buf, xn_buf, (long long)m * H);
            } else {
                k_rmsnorm<true><<<m, 256>>>((const bf16*)partial, norm_w, xn_buf, H, eps);
                k_add_resid<<<(int)(((long long)m * H + 255) / 256), 256>>>(resid_buf, xn_buf, (long long)m * H);
            }
            return;
        }
        CU(cudaSetDevice(devs[rk]));
        if (fp32)
            k_ar_reduce<true><<<std::min(m, 64), 256, H * 4>>>(resid_buf, (const char*)partial,
                                                               (const char*)ar_recv[rk], m, H, norm_w, eps, xn_buf);
        else
            k_ar_reduce<false><<<std::min(m, 64), 256, H * 4>>>(resid_buf, (const char*)partial,
                                                                (const char*)ar_recv[rk], m, H, norm_w, eps, xn_buf);
    }

    // one forward over m rows at absolute positions [p0, p0+m); leaves the final normed hidden in
    // xn (both ranks). Layer bodies are issued rank-by-rank (rank 0's whole layer, then rank 1's)
    // so each card's launch queue stays shallow while the two cards overlap on the same layer.
    void forward(int m, int p0) {
        const float kq_scale = 1.0f / sqrtf((float)HD);
        static const int trace = getenv("GLIMMER_TRACE") ? atoi(getenv("GLIMMER_TRACE")) : 0;
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            CU(cudaMemcpy(resid[rk], emb_rows[rk], (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
            k_rmsnorm<false><<<m, 256>>>(resid[rk], nullptr, xn[rk], H, EPS);  // embd norm: weightless
            CU(cudaMemcpy(resid[rk], xn[rk], (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
        }
        for (int l = 0; l < NL; l++) {
            const bool local = (l % GLOBAL_EVERY) != GLOBAL_EVERY - 1;
            // ---- stage 1: both ranks run the attention up to the gated output (no collective)
            for (int rk = 0; rk < ngpu; rk++) {
                CU(cudaSetDevice(devs[rk]));
                LayerW& L = LW[rk][l];
                bf16* kvk = kv[rk] + (size_t)l * 2 * slots * cap * KV_ROW;
                bf16* kvv = kvk + (size_t)slots * cap * KV_ROW;
                if (trace && rk == 0) {
                    printf("fwd l=%d m=%d p0=%d\n", l, m, p0);
                    CU(cudaDeviceSynchronize());
                }
                k_rmsnorm<true><<<m, 256>>>(resid[rk], L.attn_norm, cur[rk], H, EPS);
                if (m == 1) {
                    k_gemv_q4k<1><<<QD_loc, dim3(32, 8)>>>(L.q, cur[rk], tmpf[rk], QD_loc, H);
                    k_gemv_q4k<1><<<KD, dim3(32, 8)>>>(L.k, cur[rk], tmpf[rk] + QD_loc, KD, H);
                    k_gemv_q4k<1><<<KD, dim3(32, 8)>>>(L.v, cur[rk], tmpf[rk] + QD_loc + KD, KD, H);
                    k_pack_f32_bf16<<<(pstride + 255) / 256, 256>>>(tmpf[rk], proj[rk], pstride);
                } else {
                    deq_to_ws(rk, L.q, QD_loc, H);
                    gemm(rk, ws[rk], QD_loc, H, cur[rk], m, proj[rk], pstride);
                    deq_to_ws(rk, L.k, KD, H);
                    gemm(rk, ws[rk], KD, H, cur[rk], m, proj[rk] + QD_loc, pstride);
                    deq_to_ws(rk, L.v, KD, H);
                    gemm(rk, ws[rk], KD, H, cur[rk], m, proj[rk] + QD_loc + KD, pstride);
                }
                k_qknorm_strided<<<dim3(QD_loc / 128 + 2, m), 32>>>(proj[rk], L.q_norm, NH_loc, L.k_norm, 2, pstride,
                                                                     EPS);
                if (local)
                    k_rope_strided<<<dim3(QD_loc / 128 + 2, m), 64>>>(proj[rk], pos_dev[rk], NH_loc, 2, pstride,
                                                                      ROPE_THETA);
                k_kv_write_slot<<<m, 128>>>(proj[rk], kvk, kvv, slot_dev[rk], QD_loc, pstride, pos_dev[rk], cap);
                if (m == 1) {
                    const int n = pos + 1;
                    const int lo = local ? std::max(0, n - WIN) : 0;
                    if (local)
                        k_attn_dec<true><<<NH_loc, 256>>>(proj[rk], kvk, kvv, act[rk], n, lo, kq_scale, rk * NH_loc,
                                                          NH_loc * 128);
                    else
                        k_attn_dec<false><<<NH_loc, 256>>>(proj[rk], kvk, kvv, act[rk], n, 0, kq_scale, rk * NH_loc,
                                                           NH_loc * 128);
                } else {
                    if (local)
                        k_attn_pf<true><<<dim3(NH_loc, m), 256>>>(proj[rk], kvk, kvv, act[rk], p0, pstride, kq_scale,
                                                                  rk * NH_loc, NH_loc * 128);
                    else
                        k_attn_pf<false><<<dim3(NH_loc, m), 256>>>(proj[rk], kvk, kvv, act[rk], p0, pstride, kq_scale,
                                                                   rk * NH_loc, NH_loc * 128);
                }
                if (m == 1) {
                    k_gemv_q4k<1><<<QD_loc, dim3(32, 8)>>>(L.gate, cur[rk], tmpf[rk], QD_loc, H);
                    k_sigmoid_mul_pack<<<(m * QD_loc + 255) / 256, 256>>>(tmpf[rk], act[rk], gated[rk], m * QD_loc);
                } else {
                    deq_to_ws(rk, L.gate, QD_loc, H);
                    gemm(rk, ws[rk], QD_loc, H, cur[rk], m, gated[rk], QD_loc);
                    k_sigmoid_mul_bf16<<<(int)(((long long)m * QD_loc + 255) / 256), 256>>>(gated[rk], act[rk],
                                                                                             gated[rk],
                                                                                             (long long)m * QD_loc);
                }
            }
            // ---- stage 2: both ranks compute the o_proj partial (column-split); no collective yet
            for (int rk = 0; rk < ngpu; rk++) {
                CU(cudaSetDevice(devs[rk]));
                LayerW& L = LW[rk][l];
                if (m == 1) {
                    k_gemv_q4k<1><<<H, dim3(32, 8)>>>(L.o, gated[rk], ar_part[rk], H, QD_loc);
                } else {
                    deq_to_ws(rk, L.o, H, QD_loc);
                    gemm(rk, ws[rk], H, QD_loc, gated[rk], m, oproj[rk], H);
                }
            }
            // ---- stage 3: all-reduce the o_proj partials (copy -> cross-card event -> reduce)
            for (int rk = 0; rk < ngpu; rk++)
                ar_copy(rk, m == 1, m, m == 1 ? (const void*)ar_part[rk] : (const void*)oproj[rk]);
            ar_sync_events();
            for (int rk = 0; rk < ngpu; rk++)
                ar_reduce(rk, m == 1, m, resid[rk], m == 1 ? (const void*)ar_part[rk] : (const void*)oproj[rk],
                          LW[rk][l].post_attn, POST_EPS, xn[rk]);
            // ---- stage 4: both ranks run the FFN up to the ffn_down partial; no collective yet
            for (int rk = 0; rk < ngpu; rk++) {
                CU(cudaSetDevice(devs[rk]));
                LayerW& L = LW[rk][l];
                k_rmsnorm<true><<<m, 256>>>(resid[rk], L.ffn_norm, cur[rk], H, EPS);
                if (m == 1) {
                    k_gemv_q4k<1><<<I_loc, dim3(32, 8)>>>(L.fg, cur[rk], tmpf[rk], I_loc, H);
                    k_gemv_q4k<1><<<I_loc, dim3(32, 8)>>>(L.fu, cur[rk], tmpf[rk] + I_loc, I_loc, H);
                    k_silu_pack<<<(m * I_loc + 255) / 256, 256>>>(tmpf[rk], tmpf[rk] + I_loc, act[rk], m * I_loc);
                    k_gemv_q4k<1><<<H, dim3(32, 8)>>>(L.fd, act[rk], ar_part[rk], H, I_loc);
                } else {
                    deq_to_ws(rk, L.fg, I_loc, H);
                    gemm(rk, ws[rk], I_loc, H, cur[rk], m, act[rk], I_loc);
                    deq_to_ws(rk, L.fu, I_loc, H);
                    gemm(rk, ws[rk], I_loc, H, cur[rk], m, ubuf[rk], I_loc);
                    k_silu_mul<<<(int)(((long long)m * I_loc + 255) / 256), 256>>>(act[rk], ubuf[rk], act[rk],
                                                                                   (long long)m * I_loc);
                    deq_to_ws(rk, L.fd, H, I_loc);
                    gemm(rk, ws[rk], H, I_loc, act[rk], m, oproj[rk], H);
                }
            }
            // ---- stage 5: all-reduce the ffn_down partials (post-ffw norm + residual)
            for (int rk = 0; rk < ngpu; rk++)
                ar_copy(rk, m == 1, m, m == 1 ? (const void*)ar_part[rk] : (const void*)oproj[rk]);
            ar_sync_events();
            for (int rk = 0; rk < ngpu; rk++)
                ar_reduce(rk, m == 1, m, resid[rk], m == 1 ? (const void*)ar_part[rk] : (const void*)oproj[rk],
                          LW[rk][l].post_ffw, POST_EPS, xn[rk]);
            if (getenv("GLIMMER_LAYERCHK")) {
                CU(cudaSetDevice(devs[0]));
                std::vector<bf16> hr((size_t)m * H);
                cudaMemcpy(hr.data(), resid[0], (size_t)m * H * 2, cudaMemcpyDeviceToHost);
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
        }
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            k_rmsnorm<true><<<m, 256>>>(resid[rk], out_norm[rk], xn[rk], H, EPS);  // final norm
            if (getenv("GLIMMER_DUMP_XFINAL")) {
                char path[128];
                snprintf(path, sizeof path, "%s_xf_r%d.bin", getenv("GLIMMER_DUMP_XFINAL"), rk);
                FILE* cf = fopen(path, "wb");
                if (cf) {
                    std::vector<bf16> hx((size_t)m * H);
                    cudaMemcpy(hx.data(), xn[rk], (size_t)m * H * 2, cudaMemcpyDeviceToHost);
                    fwrite(hx.data(), 2, hx.size(), cf);
                    fclose(cf);
                }
            }
        }
    }

    // ---------------------------------------------------------------- batch decode forward
    // m rows, row r belongs to slot_dev[r] at position pos_dev[r] (caller-prepared). Same TP
    // structure as forward(); per-slot attention extents come from npos_dev / los_dev.
    void forward_batch(int m) {
        const float kq_scale = 1.0f / sqrtf((float)HD);
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            CU(cudaMemcpy(resid[rk], emb_rows[rk], (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
            k_rmsnorm<false><<<m, 256>>>(resid[rk], nullptr, xn[rk], H, EPS);
            CU(cudaMemcpy(resid[rk], xn[rk], (size_t)m * H * 2, cudaMemcpyDeviceToDevice));
        }
        for (int s = 0; s < slots; s++) {
            npos_h[s] = slot_pos[s] + 1;
            los_h[s] = std::max(0, npos_h[s] - WIN);
        }
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            CU(cudaMemcpy(npos_dev[rk], npos_h.data(), slots * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(los_dev[rk], los_h.data(), slots * 4, cudaMemcpyHostToDevice));
        }
        for (int l = 0; l < NL; l++) {
            const bool local = (l % GLOBAL_EVERY) != GLOBAL_EVERY - 1;
            // ---- stage 1: both ranks run the attention up to the gated output
            for (int rk = 0; rk < ngpu; rk++) {
                CU(cudaSetDevice(devs[rk]));
                LayerW& L = LW[rk][l];
                bf16* kvk = kv[rk] + (size_t)l * 2 * slots * cap * KV_ROW;
                bf16* kvv = kvk + (size_t)slots * cap * KV_ROW;
                k_rmsnorm<true><<<m, 256>>>(resid[rk], L.attn_norm, cur[rk], H, EPS);
                k_gemv_q4k<8, bf16><<<QD_loc, dim3(32, 8)>>>(L.q, cur[rk], proj[rk], QD_loc, H, pstride, m);
                k_gemv_q4k<8, bf16><<<KD, dim3(32, 8)>>>(L.k, cur[rk], proj[rk] + QD_loc, KD, H, pstride, m);
                k_gemv_q4k<8, bf16><<<KD, dim3(32, 8)>>>(L.v, cur[rk], proj[rk] + QD_loc + KD, KD, H, pstride, m);
                k_qknorm_strided<<<dim3(QD_loc / 128 + 2, m), 32>>>(proj[rk], L.q_norm, NH_loc, L.k_norm, 2, pstride,
                                                                     EPS);
                if (local)
                    k_rope_strided<<<dim3(QD_loc / 128 + 2, m), 64>>>(proj[rk], pos_dev[rk], NH_loc, 2, pstride,
                                                                      ROPE_THETA);
                k_kv_write_slot<<<m, 128>>>(proj[rk], kvk, kvv, slot_dev[rk], QD_loc, pstride, pos_dev[rk], cap);
                if (local)
                    k_attn_dec_slot<true><<<dim3(NH_loc, m), 256>>>(proj[rk], kvk, kvv, act[rk], npos_dev[rk],
                                                                    los_dev[rk], cap, pstride, kq_scale, rk * NH_loc,
                                                                    NH_loc * 128);
                else
                    k_attn_dec_slot<false><<<dim3(NH_loc, m), 256>>>(proj[rk], kvk, kvv, act[rk], npos_dev[rk],
                                                                     los_dev[rk], cap, pstride, kq_scale, rk * NH_loc,
                                                                     NH_loc * 128);
                k_gemv_q4k<8, bf16><<<QD_loc, dim3(32, 8)>>>(L.gate, cur[rk], (bf16*)tmpf[rk], QD_loc, H, QD_loc, m);
                k_sigmoid_mul_pack<<<(m * QD_loc + 255) / 256, 256>>>(tmpf[rk], act[rk], gated[rk], m * QD_loc);
            }
            // ---- stage 2: o_proj partials (both ranks), then all-reduce
            for (int rk = 0; rk < ngpu; rk++) {
                CU(cudaSetDevice(devs[rk]));
                k_gemv_q4k<8, bf16><<<H, dim3(32, 8)>>>(LW[rk][l].o, gated[rk], oproj[rk], H, QD_loc, H, m);
            }
            for (int rk = 0; rk < ngpu; rk++) ar_copy(rk, false, m, oproj[rk]);
            ar_sync_events();
            for (int rk = 0; rk < ngpu; rk++)
                ar_reduce(rk, false, m, resid[rk], oproj[rk], LW[rk][l].post_attn, POST_EPS, xn[rk]);
            // ---- stage 3: FFN partials (both ranks), then all-reduce
            for (int rk = 0; rk < ngpu; rk++) {
                CU(cudaSetDevice(devs[rk]));
                LayerW& L = LW[rk][l];
                k_rmsnorm<true><<<m, 256>>>(resid[rk], L.ffn_norm, cur[rk], H, EPS);
                k_gemv_q4k<8, bf16><<<I_loc, dim3(32, 8)>>>(L.fg, cur[rk], (bf16*)tmpf[rk], I_loc, H, I_loc, m);
                k_gemv_q4k<8, bf16><<<I_loc, dim3(32, 8)>>>(L.fu, cur[rk], (bf16*)(tmpf[rk] + (size_t)8 * I_loc), I_loc,
                                                            H, I_loc, m);
                k_silu_mul<<<(int)(((long long)m * I_loc + 255) / 256), 256>>>((bf16*)tmpf[rk],
                                                                                (bf16*)(tmpf[rk] + (size_t)8 * I_loc),
                                                                                act[rk], (long long)m * I_loc);
                k_gemv_q4k<8, bf16><<<H, dim3(32, 8)>>>(L.fd, act[rk], oproj[rk], H, I_loc, H, m);
            }
            for (int rk = 0; rk < ngpu; rk++) ar_copy(rk, false, m, oproj[rk]);
            ar_sync_events();
            for (int rk = 0; rk < ngpu; rk++)
                ar_reduce(rk, false, m, resid[rk], oproj[rk], LW[rk][l].post_ffw, POST_EPS, xn[rk]);
        }
                for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            k_rmsnorm<true><<<m, 256>>>(resid[rk], out_norm[rk], xn[rk], H, EPS);
        }
    }

    // batch head: xn [m][H] -> local half logits -> DMA all-gather -> softcap -> greedy/sampled.
    // Each card copies its half into the peer's ag_recv (P2P DMA), syncs, then assembles the full
    // [m][VOCAB] row locally as [my half | peer half]. Only rank 0's rows are sampled.
    void head_batch(int m, int* out) {
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            // GEMV<1> per row: the head is V_loc rows; GEMV<8> would read past xn when m < 8
            for (int r = 0; r < m; r++)
                k_gemv_q4k<1><<<V_loc, dim3(32, 8)>>>(head[rk], xn[rk] + (size_t)r * H,
                                                      logits_batch[rk] + (size_t)r * V_loc, V_loc, H, V_loc);
            if (tp_on) {
                const int pj = 1 - rk;
                const size_t bytes = (size_t)m * V_loc * 4;
                CU(cudaMemcpyPeerAsync(ag_recv[pj], devs[pj], logits_batch[rk], devs[rk], bytes, nullptr));
                CU(cudaDeviceSynchronize());
                // assemble [my half | peer half] into the full row buffer (rank-local)
                if (rk == 0)  // only rank 0 assembles the shared full buffers (rank 1 would
                    // overwrite them with the halves in reversed vocab order)
                    k_ag_assemble<<<64, 256>>>(logits_batch[rk], (const float*)ag_recv[rk], logits_batch_full, m,
                                               V_loc);
            }
        }
        CU(cudaSetDevice(devs[0]));
        k_softcap<<<(m * VOCAB + 255) / 256, 256>>>(logits_batch_full, m * VOCAB, LOGIT_SCALE, SOFTCAP);
        std::vector<float> lg((size_t)m * VOCAB);
        CU(cudaMemcpy(lg.data(), logits_batch_full, (size_t)m * VOCAB * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < m; r++) out[r] = sample_row(lg.data() + (size_t)r * VOCAB);
    }

    // lm head on the last row of xn -> local half -> DMA all-gather -> softcap -> sampled token
    int head_sample() {
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            k_gemv_q4k<1><<<V_loc, dim3(32, 8)>>>(head[rk], xn[rk], logits[rk], V_loc, H, V_loc);
            if (tp_on) {
                const int pj = 1 - rk;
                const size_t bytes = (size_t)V_loc * 4;
                CU(cudaMemcpyPeerAsync(ag_recv[pj], devs[pj], logits[rk], devs[rk], bytes, nullptr));
                CU(cudaDeviceSynchronize());
                if (rk == 0)
                    k_ag_assemble<<<64, 256>>>(logits[rk], (const float*)ag_recv[rk], logits_full, 1, V_loc);
            }
        }
        if (getenv("GLIMMER_DUMP_HEAD")) {
            for (int rk = 0; rk < ngpu; rk++) {
                CU(cudaSetDevice(devs[rk]));
                char path[128];
                snprintf(path, sizeof path, "%s_hl_r%d.bin", getenv("GLIMMER_DUMP_HEAD"), rk);
                FILE* cf = fopen(path, "wb");
                if (cf) {
                    std::vector<float> hv((size_t)V_loc);
                    cudaMemcpy(hv.data(), logits[rk], (size_t)V_loc * 4, cudaMemcpyDeviceToHost);
                    fwrite(hv.data(), 4, hv.size(), cf);
                    fclose(cf);
                }
            }
            CU(cudaSetDevice(devs[0]));
            char path[128];
            snprintf(path, sizeof path, "%s_hfull.bin", getenv("GLIMMER_DUMP_HEAD"));
            FILE* cf = fopen(path, "wb");
            if (cf) {
                std::vector<float> hv((size_t)VOCAB);
                cudaMemcpy(hv.data(), logits_full, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost);
                fwrite(hv.data(), 4, hv.size(), cf);
                fclose(cf);
            }
        }
        CU(cudaSetDevice(devs[0]));
        const float* lg = tp_on ? logits_full : logits[0];
        k_softcap<<<(VOCAB + 255) / 256, 256>>>(const_cast<float*>(lg), VOCAB, LOGIT_SCALE, SOFTCAP);
        CU(cudaMemcpy(logits_host.data(), lg, VOCAB * 4, cudaMemcpyDeviceToHost));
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
        ngpu = (int)std::min<size_t>(cfg.devices.size(), NGMAX);
        if (ngpu < 1) ngpu = 1;
        QD_loc = QD / ngpu;
        I_loc = I / ngpu;
        V_loc = VOCAB / ngpu;
        NH_loc = NH / ngpu;
        pstride = QD_loc + 2 * KD;
        tp_on = ngpu == 2;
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
        // ---- per-rank device setup
        fprintf(stderr, "[dbg] load: ngpu=%d devs=%d,%d\n", ngpu, devs[0], devs[1]);
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            CB(cublasCreate(&bl[rk]));
        }
        fprintf(stderr, "[dbg] load: cublas ok\n");
        if (tp_on) {
            for (int rk = 0; rk < ngpu; rk++)
                for (int pj = 0; pj < ngpu; pj++)
                    if (pj != rk) {
                        CU(cudaSetDevice(devs[rk]));
                        CU(cudaDeviceEnablePeerAccess(devs[pj], 0));
                        fprintf(stderr, "[dbg] load: peer access %d->%d ok\n", devs[rk], devs[pj]);
                    }
        }
        // ---- weights (splits are pure byte ranges of the Q4_K file; see up_q4k_rows / _cols)
        for (int rk = 0; rk < ngpu; rk++) {
            fprintf(stderr, "[dbg] load: weights rk=%d\n", rk);
            emb[rk] = up_q4k(rk, need("token_embd.weight"));                    // replicated
            head[rk] = up_q4k_rows(rk, need("output.weight"), (uint64_t)rk * V_loc, V_loc);  // row-split
            out_norm[rk] = up_small(rk, need("output_norm.weight"));
            for (int l = 0; l < NL; l++) {
                LayerW& L = LW[rk][l];
                const std::string p = "blk." + std::to_string(l) + ".";
                L.q = up_q4k_rows(rk, need((p + "attn_q.weight").c_str()), (uint64_t)rk * QD_loc, QD_loc);
                L.k = up_q4k(rk, need((p + "attn_k.weight").c_str()));  // replicated (2 kv heads)
                L.v = up_q4k(rk, need((p + "attn_v.weight").c_str()));
                L.gate = up_q4k_rows(rk, need((p + "attn_gate.weight").c_str()), (uint64_t)rk * QD_loc, QD_loc);
                L.o = up_q4k_cols(rk, need((p + "attn_output.weight").c_str()), (uint64_t)rk * (QD_loc / 256),
                                  QD_loc / 256);
                L.fg = up_q4k_rows(rk, need((p + "ffn_gate.weight").c_str()), (uint64_t)rk * I_loc, I_loc);
                L.fu = up_q4k_rows(rk, need((p + "ffn_up.weight").c_str()), (uint64_t)rk * I_loc, I_loc);
                L.fd = up_q4k_cols(rk, need((p + "ffn_down.weight").c_str()), (uint64_t)rk * (I_loc / 256),
                                   I_loc / 256);
                L.attn_norm = up_small(rk, need((p + "attn_norm.weight").c_str()));
                L.ffn_norm = up_small(rk, need((p + "ffn_norm.weight").c_str()));
                L.post_attn = up_small(rk, need((p + "post_attention_norm.weight").c_str()));
                L.post_ffw = up_small(rk, need((p + "post_ffw_norm.weight").c_str()));
                L.q_norm = up_small(rk, need((p + "attn_q_norm.weight").c_str()));
                L.k_norm = up_small(rk, need((p + "attn_k_norm.weight").c_str()));
            }
        }
        cap = cfg.max_ctx;
        slots = cfg.slots > 0 ? cfg.slots : 1;
        // guard: KV [NL][2][slots][cap] must fit alongside this rank's weight shard
        {
            const size_t kv_bytes = (size_t)NL * 2 * slots * cap * KV_ROW * 2;
            if (kv_bytes > 6ULL * 1024 * 1024 * 1024) {
                fprintf(stderr,
                        "glimmer: KV %zu MiB too large for %d slots x cap %d; cap reduced\n", kv_bytes >> 20,
                        slots, cap);
                cap = (int)(6ULL * 1024 * 1024 * 1024 / ((size_t)NL * 2 * slots * KV_ROW * 2));
                cap = (cap / 64) * 64;
            }
        }
        // ---- buffers
        for (int rk = 0; rk < ngpu; rk++) {
            CU(cudaSetDevice(devs[rk]));
            CU(cudaMalloc(&kv[rk], (size_t)NL * 2 * slots * cap * KV_ROW * 2));
            CU(cudaMalloc(&resid[rk], (size_t)cfg.chunk * H * 2));
            CU(cudaMalloc(&xn[rk], (size_t)cfg.chunk * H * 2));
            CU(cudaMalloc(&cur[rk], (size_t)cfg.chunk * H * 2));
            CU(cudaMalloc(&proj[rk], (size_t)cfg.chunk * pstride * 2));
            CU(cudaMalloc(&oproj[rk], (size_t)cfg.chunk * H * 2));
            CU(cudaMalloc(&act[rk], (size_t)cfg.chunk * I_loc * 2));
            CU(cudaMalloc(&ubuf[rk], (size_t)cfg.chunk * I_loc * 2));
            CU(cudaMalloc(&gated[rk], (size_t)cfg.chunk * QD_loc * 2));
            CU(cudaMalloc(&emb_rows[rk], (size_t)cfg.chunk * H * 2));
            CU(cudaMalloc(&ws[rk], (size_t)I_loc * H * 2));
            CU(cudaMalloc(&tmpf[rk], (size_t)16 * I * 4));  // batch GEMV scratch (2 x 8 rows x I floats)
            CU(cudaMalloc(&ar_part[rk], (size_t)8 * H * 4));
            CU(cudaMalloc(&logits[rk], (size_t)V_loc * 4));
            CU(cudaMalloc(&logits_batch[rk], (size_t)slots * V_loc * 4));
            CU(cudaMalloc(&pos_dev[rk], cfg.chunk * 4));
            CU(cudaMalloc(&tok_dev[rk], cfg.chunk * 4));
            CU(cudaMalloc(&slot_dev[rk], cfg.chunk * 4));
            CU(cudaMalloc(&npos_dev[rk], slots * 4));
            CU(cudaMalloc(&los_dev[rk], slots * 4));
            if (tp_on) {
                CU(cudaMalloc(&ctl[rk], 6 * 4));
                CU(cudaMemset(ctl[rk], 0, 6 * 4));
                CU(cudaMalloc(&ar_recv[rk], (size_t)2 * std::max((size_t)8 * H * 4, (size_t)cfg.chunk * H * 2)));
                CU(cudaMalloc(&ag_recv[rk], (size_t)2 * 8 * V_loc * 4));
                CU(cudaStreamCreateWithFlags(&ar_st[rk], cudaStreamNonBlocking));
                for (int p = 0; p < 2; p++)
                    CU(cudaEventCreateWithFlags(&ar_ev[rk][p], cudaEventDisableTiming));
            }
        }
        CU(cudaSetDevice(devs[0]));
        CU(cudaMalloc(&logits_full, (size_t)VOCAB * 4));
        CU(cudaMalloc(&logits_batch_full, (size_t)slots * VOCAB * 4));
        slot_pos = new int[slots]();
        slot_active = new int[slots]();
        last_tok = new int[slots]();
        npos_h.resize(slots);
        los_h.resize(slots);
        logits_host.resize(VOCAB);
        // ---- TP wiring: each rank's collectives point at the peer's buffers (UVA device pointers,
        // valid in this context after EnablePeerAccess; same process, no IPC needed)
        if (tp_on) {
            for (int rk = 0; rk < ngpu; rk++) {
                const int pj = 1 - rk;
                tp_ar[rk] = TpCtl{ctl[rk], ar_recv[pj], ctl[pj], 0};
                tp_ag[rk] = TpCtl{ctl[rk], ag_recv[pj], ctl[pj], 0};
            }
        }
        if (cfg.verbose)
            printf("glimmer: loaded %s on %d card%s (QD_loc %d, I_loc %d, V_loc %d, tp %s)\n", main_gguf.c_str(),
                   ngpu, ngpu > 1 ? "s" : "", QD_loc, I_loc, V_loc, tp_on ? "on" : "off");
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
        for (int rk = 0; rk < im.ngpu; rk++) {
            CU(cudaSetDevice(im.devs[rk]));
            CU(cudaMemcpy(im.pos_dev[rk], hpos.data(), m * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(im.tok_dev[rk], htok.data(), m * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(im.slot_dev[rk], hslot.data(), m * 4, cudaMemcpyHostToDevice));
            k_deq_emb_rows<<<m, dim3(32, 8)>>>(im.emb[rk], im.tok_dev[rk], im.emb_rows[rk], H);
        }
        fprintf(stderr, "[dbg] prefill: entering forward m=%d p0=%d\n", m, p0);
        im.forward(m, p0);
        fprintf(stderr, "[dbg] prefill: forward done\n");
        p0 += m;
        mlast = m;
    }
    (void)mlast;
    // head on the last row of xn (xn holds the last chunk's mlast rows)
    {
        Impl& m2 = im;
        for (int rk = 0; rk < m2.ngpu; rk++) {
            CU(cudaSetDevice(m2.devs[rk]));
            k_gemv_q4k<1><<<m2.V_loc, dim3(32, 8)>>>(m2.head[rk], m2.xn[rk] + (size_t)(mlast - 1) * H,
                                                     m2.logits[rk], m2.V_loc, H, m2.V_loc);
            if (m2.tp_on) {
                const int pj = 1 - rk;
                CU(cudaMemcpyPeerAsync(m2.ag_recv[pj], m2.devs[pj], m2.logits[rk], m2.devs[rk],
                                       (size_t)m2.V_loc * 4, nullptr));
                CU(cudaDeviceSynchronize());
                if (rk == 0)
                    k_ag_assemble<<<64, 256>>>(m2.logits[rk], (const float*)m2.ag_recv[rk], m2.logits_full, 1,
                                               m2.V_loc);
            }
        }
        CU(cudaSetDevice(m2.devs[0]));
        const float* lg2 = m2.tp_on ? m2.logits_full : m2.logits[0];
        k_softcap<<<(VOCAB + 255) / 256, 256>>>(const_cast<float*>(lg2), VOCAB, LOGIT_SCALE, SOFTCAP);
        CU(cudaMemcpy(m2.logits_host.data(), lg2, VOCAB * 4, cudaMemcpyDeviceToHost));
    }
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

// batch decode step: one GEMV pass over the active slots' rows (weights read once per rank).
// Rows are processed in chunks of at most 8 (the GEMV<8> tile); > 8 active slots run as
// sequential chunks (still one weight-read pass per chunk per rank).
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
        for (int rk = 0; rk < im.ngpu; rk++) {
            CU(cudaSetDevice(im.devs[rk]));
            CU(cudaMemcpy(im.pos_dev[rk], hpos.data(), m * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(im.tok_dev[rk], htok.data(), m * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(im.slot_dev[rk], hslot.data(), m * 4, cudaMemcpyHostToDevice));
            k_deq_emb_rows<<<m, dim3(32, 8)>>>(im.emb[rk], im.tok_dev[rk], im.emb_rows[rk], H);
        }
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
    const int hpos = im.pos;
    for (int rk = 0; rk < im.ngpu; rk++) {
        CU(cudaSetDevice(im.devs[rk]));
        CU(cudaMemcpy(im.tok_dev[rk], &tok, 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(im.pos_dev[rk], &hpos, 4, cudaMemcpyHostToDevice));
        k_deq_emb_rows<<<1, dim3(32, 8)>>>(im.emb[rk], im.tok_dev[rk], im.emb_rows[rk], H);
    }
    im.forward(1, im.pos);
    im.pos++;
    const int t = im.head_sample();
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
    cudaMemcpy(out, im.tp_on ? im.logits_full : im.logits[0], VOCAB * 4, cudaMemcpyDeviceToHost);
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
            const char* q = strpbrk(p, ", ");
            if (!q) break;
            p = q + 1;
            while (*p == ',' || *p == ' ') p++;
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