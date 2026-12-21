// Device kernels of the Glimmer engine. Weights stay in their on-disk Q4_K blocks (no requantization):
// the decode GEMV dequantizes on the fly (bit-exact with llama.cpp's dequantize_q4_K), so VRAM holds the
// 15.7 GB file and the weight-read bandwidth per token is the compressed one. Prefill dequantizes a layer
// into a bf16 workspace and runs cublas (compute-bound there).
// Q4_K block (144 B), layout of ggml's block_q4_K (ggml-common.h): fp16 d, fp16 dmin at offsets 0..3,
// scales[12] at 4..15 (8 groups of 32 values, 6-bit (d,m) pairs), qs[128] at 16..143.
// Within a 64-value sub-block (scale pair 2*il, 2*il+1): qs[l] low nibble -> value l, high nibble ->
// value l+32 (the two interleaved halves, NOT adjacent pairs). value = d_g*nib - m_g.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace glimmer {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16_rn(v); }

// ggml get_scale_min_k4 (llama.cpp dequantize.cuh), q = the block's 12 scale bytes
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// dequant one Q4_K block (256 values) into y[8]: 32 threads. Thread tid: il = tid/8 (which 64-value
// sub-block), ir = tid%8. Its 8 values live at 64*il + 4*ir .. +4 (low nibbles, scale 2*il) and
// 64*il + 32 + 4*ir .. +4 (high nibbles, scale 2*il+1) -- the two interleaved halves, NOT adjacent
// pairs. y[0..3] = the low-nibble four, y[4..7] = the high-nibble four.
__device__ __forceinline__ void deq_q4k_block(const uint8_t* blk, int tid, float* y) {
    const __half2 dm = *reinterpret_cast<const __half2*>(blk);  // d, dmin at offset 0
    const float dall = __low2float(dm);
    const float dmin = __high2float(dm);
    const uint8_t* sc = blk + 4;   // scales[12]
    const uint8_t* qs = blk + 16;  // qs[128]
    const int il = tid >> 3, ir = tid & 7;
    const int is = 2 * il;
    uint8_t d8, m8;
    get_scale_min_k4(is, sc, d8, m8);
    const float d1 = dall * (float)d8, m1 = dmin * (float)m8;
    get_scale_min_k4(is + 1, sc, d8, m8);
    const float d2 = dall * (float)d8, m2 = dmin * (float)m8;
    const uint8_t* q = qs + 32 * il + 4 * ir;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        y[l] = d1 * (float)(q[l] & 0xF) - m1;
        y[4 + l] = d2 * (float)(q[l] >> 4) - m2;
    }
}

// whole-tensor dequant: Q4_K [N][K] -> bf16 [N][K]. grid-stride over (row, block) pairs, one warp each.
__global__ void k_deq_q4k_rows(const uint8_t* __restrict__ w, bf16* __restrict__ out, int N, int K) {
    const int nblk = K / 256;
    const int warp = threadIdx.y;
    const int nwarp = blockDim.y;
    for (long long b = (long long)blockIdx.x * nwarp + warp; b < (long long)N * nblk;
         b += (long long)gridDim.x * nwarp) {
        const int row = (int)(b / nblk), blk = (int)(b % nblk);
        float y[8];
        deq_q4k_block(w + ((long long)row * nblk + blk) * 144, threadIdx.x, y);
        const int il = threadIdx.x >> 3, ir = threadIdx.x & 7;
        bf16* o = out + (long long)row * K + (long long)blk * 256 + 64 * il + 4 * ir;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            o[j] = f2bf(y[j]);
            o[32 + j] = f2bf(y[4 + j]);
        }
    }
}

// ---------------------------------------------------------------- norm / elementwise

// y[r] = rmsnorm(x[r]) (* w if HAS_W); one block (256 threads) per row; x,y bf16 [n][H]
template <bool HAS_W>
__global__ void k_rmsnorm(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ y,
                          int H, float eps) {
    const int row = blockIdx.x;
    const bf16* xr = x + (size_t)row * H;
    bf16* yr = y + (size_t)row * H;
    float acc = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = bf2f(xr[i]);
        acc += v * v;
    }
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        acc = threadIdx.x < (int)(blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0) red[0] = acc;
    }
    __syncthreads();
    const float rms = rsqrtf(red[0] / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = bf2f(xr[i]) * rms;
        yr[i] = f2bf(HAS_W ? v * bf2f(w[i]) : v);
    }
}

// a += b (bf16, elementwise, in place on a)
__global__ void k_add_resid(bf16* __restrict__ a, const bf16* __restrict__ b, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
}

// silu(g) * u (bf16)
__global__ void k_silu_mul(const bf16* __restrict__ g, const bf16* __restrict__ u, bf16* __restrict__ out,
                           long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = bf2f(g[i]);
        out[i] = f2bf(gv / (1.f + __expf(-gv)) * bf2f(u[i]));
    }
}

// ---------------------------------------------------------------- RoPE (NeoX style: pairs (j, j+64))

// q [n][NH][128] and k [n][NKV][128] in place at positions pos[n]. grid (NH+NKV, n), 64 threads.
__global__ void k_rope(bf16* __restrict__ q, bf16* __restrict__ k, const int* __restrict__ pos, int n,
                       int nh, int nk, float theta) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const float pf = (float)pos[row];
    bf16* t = head < nh ? q + ((size_t)row * nh + head) * 128
                        : k + ((size_t)row * nk + (head - nh)) * 128;
    const int j = threadIdx.x;  // [0, 64)
    const float inv = 1.0f / powf(theta, (2.0f * (float)j) / 128.0f);
    const float ang = pf * inv;
    const float s = __sinf(ang), c = __cosf(ang);
    const float x0 = bf2f(t[j]), x1 = bf2f(t[j + 64]);
    t[j] = f2bf(x0 * c - x1 * s);
    t[j + 64] = f2bf(x1 * c + x0 * s);
}

// ---------------------------------------------------------------- QK-norm (RMS over the 128 head dims)

// q [n][nq][128] * qw, k [n][nk][128] * kw (kw may be null = weightless), in place. grid (nq+nk, n).
__global__ void k_qknorm(bf16* __restrict__ q, const bf16* __restrict__ qw, int nq,
                         bf16* __restrict__ k, const bf16* __restrict__ kw, int nk, float eps) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    bf16* t;
    const bf16* w;
    if (head < nq) {
        t = q + ((size_t)row * nq + head) * 128;
        w = qw;
    } else {
        t = k + ((size_t)row * nk + (head - nq)) * 128;
        w = kw;
    }
    float acc = 0.f;
#pragma unroll
    for (int i = threadIdx.x; i < 128; i += 32) {
        const float v = bf2f(t[i]);
        acc += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    const float rms = rsqrtf(__shfl_sync(0xffffffffu, acc, 0) / 128.f + eps);
#pragma unroll
    for (int i = threadIdx.x; i < 128; i += 32) {
        const float v = bf2f(t[i]) * rms;
        t[i] = f2bf(w ? v * bf2f(w[i]) : v);
    }
}

// ---------------------------------------------------------------- batch decode attention (GQA, one row per slot)

// One block (256 threads) per (q head, slot): scores over that slot's KV rows [lo, n) with a
// block-reduced dot, online softmax, threads 0..31 accumulate the 128 output dims. q [rows][qstride]
// (row = slot, q of head h at row*qstride + h*128); K/V [slots][cap][NKV*128] (per-slot regions,
// stride cap*NKV*128); npos/los [slots]. out [slots][NH][128].
template <bool SLIDING>
__global__ void k_attn_dec_slot(const bf16* __restrict__ q, const bf16* __restrict__ K, const bf16* __restrict__ V,
                                bf16* __restrict__ out, const int* __restrict__ npos, const int* __restrict__ los,
                                int cap, int qstride, float kq_scale, int head0 = 0, int nho = 32 * 128) {
    const int head = blockIdx.x;
    const int slot = blockIdx.y;
    constexpr int NKV_ = 2, RATIO = 32 / NKV_;  // GQA ratio is global (32 q / 2 kv heads)
    const int kvh = (head0 + head) / RATIO;
    const int tid = threadIdx.x;
    const int n = npos[slot];
    const int lo = SLIDING ? los[slot] : 0;
    const bf16* qh = q + (size_t)slot * qstride + head * 128;
    const bf16* Ks = K + (size_t)slot * cap * (NKV_ * 128);
    const bf16* Vs = V + (size_t)slot * cap * (NKV_ * 128);
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    float m_i = -1e30f, l_i = 0.f;
    __shared__ float sred[8];
    for (int r = lo; r < n; r++) {
        const bf16* kr = Ks + (size_t)r * (NKV_ * 128) + kvh * 128;
        float s = 0.f;
        if (tid < 128) s = bf2f(qh[tid]) * bf2f(kr[tid]);
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if ((tid & 31) == 0) sred[tid >> 5] = s;
        __syncthreads();
        s = sred[0] + sred[1] + sred[2] + sred[3] + sred[4] + sred[5] + sred[6] + sred[7];
        __syncthreads();
        const float m_new = fmaxf(m_i, s * kq_scale);
        const float sc = __expf(m_i - m_new);
        const float p = __expf(s * kq_scale - m_new);
        l_i = l_i * sc + p;
        m_i = m_new;
        if (tid < 32) {
            const bf16* vr = Vs + (size_t)r * (NKV_ * 128) + kvh * 128 + tid * 4;
            o0 = o0 * sc + p * bf2f(vr[0]);
            o1 = o1 * sc + p * bf2f(vr[1]);
            o2 = o2 * sc + p * bf2f(vr[2]);
            o3 = o3 * sc + p * bf2f(vr[3]);
        }
    }
    if (tid < 32) {
        const float inv = 1.0f / l_i;
        bf16* orow = out + (size_t)slot * nho + head * 128 + tid * 4;
        orow[0] = f2bf(o0 * inv);
        orow[1] = f2bf(o1 * inv);
        orow[2] = f2bf(o2 * inv);
        orow[3] = f2bf(o3 * inv);
    }
}

// batch KV write: row r writes its k/v into slot slot_dev[r]'s region at position pos[r].
// kvk/kvv are the layer's region bases (slot stride = cap*256). grid (m,), 128 threads.
__global__ void k_kv_write_slot(const bf16* __restrict__ proj, bf16* __restrict__ kvk, bf16* __restrict__ kvv,
                                const int* __restrict__ slot_dev, int qd, int stride,
                                const int* __restrict__ pos, int cap) {
    const int row = blockIdx.x;
    const int p = pos[row];
    const int slot = slot_dev[row];
    if (p >= cap) return;
    const bf16* src = proj + (size_t)row * stride + qd;
    bf16* dk = kvk + ((size_t)slot * cap + p) * 256;
    bf16* dv = kvv + ((size_t)slot * cap + p) * 256;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        dk[i] = src[i];
        dv[i] = src[256 + i];
    }
}

// batch rope: row r uses pos[r] (already per-row). Same as k_rope_strided but reads pos per row.
// (k_rope_strided already indexes pos[row], so it works for batch rows as-is.)

// ---------------------------------------------------------------- decode attention (GQA, one row)

// One block (256 threads) per q head: scores over KV rows [lo, n) with a block-reduced dot (like
// k_attn_pf), online softmax, threads 0..31 accumulate the 128 output dims. KV rows [cap][NKV*128];
// q head h uses kv head h / (NH/NKV). out [NH][128] bf16.
template <bool SLIDING>
__global__ void k_attn_dec_old(const bf16* __restrict__ q, const bf16* __restrict__ K, const bf16* __restrict__ V,
                           bf16* __restrict__ out, int n, int lo, float kq_scale, int head0 = 0,
                           int nho = 32 * 128) {
    const int head = blockIdx.x;
    constexpr int NKV_ = 2, RATIO = 32 / NKV_;  // GQA ratio is global (32 q / 2 kv heads)
    const int kvh = (head0 + head) / RATIO;
    const int tid = threadIdx.x;
    const bf16* qh = q + head * 128;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    float m_i = -1e30f, l_i = 0.f;
    __shared__ float sred[8];
    for (int r = lo; r < n; r++) {
        const bf16* kr = K + (size_t)r * (NKV_ * 128) + kvh * 128;
        float s = 0.f;
        if (tid < 128) s = bf2f(qh[tid]) * bf2f(kr[tid]);
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if ((tid & 31) == 0) sred[tid >> 5] = s;
        __syncthreads();
        s = sred[0] + sred[1] + sred[2] + sred[3] + sred[4] + sred[5] + sred[6] + sred[7];
        __syncthreads();
        const float m_new = fmaxf(m_i, s * kq_scale);
        const float sc = __expf(m_i - m_new);
        const float p = __expf(s * kq_scale - m_new);
        l_i = l_i * sc + p;
        m_i = m_new;
        if (tid < 32) {
            const bf16* vr = V + (size_t)r * (NKV_ * 128) + kvh * 128 + tid * 4;
            o0 = o0 * sc + p * bf2f(vr[0]);
            o1 = o1 * sc + p * bf2f(vr[1]);
            o2 = o2 * sc + p * bf2f(vr[2]);
            o3 = o3 * sc + p * bf2f(vr[3]);
        }
    }
    if (tid < 32) {
        const float inv = 1.0f / l_i;
        bf16* orow = out + head * 128 + tid * 4;  // decode: single row, no slot stride
        orow[0] = f2bf(o0 * inv);
        orow[1] = f2bf(o1 * inv);
        orow[2] = f2bf(o2 * inv);
        orow[3] = f2bf(o3 * inv);
    }
}

// ---------------------------------------------------------------- decode attention (GQA, one row)
//
// Warp-level split-K: one block (256 threads = 8 warps) per q head. The KV rows [lo, n) are split
// into 8 contiguous segments, one per warp; each warp runs its own online softmax over its segment
// with a warp-reduced dot (32 lanes x 4 dims = 128) and accumulates its 128 output dims in
// registers -- no __syncthreads inside the row loop (the old block-reduced version paid two syncs
// per KV row, which dominated long contexts). The 8 per-warp (m, l, o) partials are merged once at
// the end with the flash-attention split formula:
//   M = max_w m_w;  L = sum_w l_w * exp(m_w - M);  O = sum_w o_w * exp(m_w - M) / L.
// Eight warps read eight different KV segments concurrently, so the weight/KV reads of one head
// overlap across the card's memory system instead of serialising on a per-row barrier.

// one warp's online-softmax pass over KV rows [r0, r1) of one kv head; qh = the 128 q dims.
// Returns the warp's partial (m, l) and writes its 128 accumulated output dims to o[128].
__device__ __forceinline__ void attn_warp_seg(const bf16* qh, const bf16* K, const bf16* V, int kvh, int r0, int r1,
                                              float kq_scale, float* m_o, float* l_o, float* o) {
    const int lane = threadIdx.x & 31;
    float m_i = -1e30f, l_i = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    const bf16* q4 = qh + lane * 4;
    const float q0 = bf2f(q4[0]), q1 = bf2f(q4[1]), q2 = bf2f(q4[2]), q3 = bf2f(q4[3]);
    for (int r = r0; r < r1; r++) {
        const bf16* kr = K + (size_t)r * (NKV * HD) + kvh * HD + lane * 4;
        float s = q0 * bf2f(kr[0]) + q1 * bf2f(kr[1]) + q2 * bf2f(kr[2]) + q3 * bf2f(kr[3]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        const float m_new = fmaxf(m_i, s * kq_scale);
        const float sc = __expf(m_i - m_new);
        const float p = __expf(s * kq_scale - m_new);
        l_i = l_i * sc + p;
        m_i = m_new;
        const bf16* vr = V + (size_t)r * (NKV * HD) + kvh * HD + lane * 4;
        o0 = o0 * sc + p * bf2f(vr[0]);
        o1 = o1 * sc + p * bf2f(vr[1]);
        o2 = o2 * sc + p * bf2f(vr[2]);
        o3 = o3 * sc + p * bf2f(vr[3]);
    }
    *m_o = m_i;
    *l_o = l_i;
    o[lane * 4 + 0] = o0;
    o[lane * 4 + 1] = o1;
    o[lane * 4 + 2] = o2;
    o[lane * 4 + 3] = o3;
}

// One block (256 threads = 8 warps) per q head: warp w takes KV segment w of [lo, n).
template <bool SLIDING>
__global__ void k_attn_dec(const bf16* __restrict__ q, const bf16* __restrict__ K, const bf16* __restrict__ V,
                           bf16* __restrict__ out, int n, int lo, float kq_scale, int head0 = 0,
                           int nho = 32 * 128) {
    const int head = blockIdx.x;
    constexpr int RATIO = NH / NKV;
    const int kvh = (head0 + head) / RATIO;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bf16* qh = q + head * HD;
    // split [lo, n) into 8 contiguous segments (warp w -> segment w)
    const int tot = n - lo;
    const int per = (tot + 7) / 8;
    const int r0 = lo + warp * per;
    const int r1 = min(r0 + per, n);
    // per-warp partials live in shared memory (the warp's 32 lanes fill so[warp][0..127] together;
    // a per-thread local array would leave most elements unwritten)
    __shared__ float sm[8], sl[8], so[8][HD];
    float m_w = -1e30f, l_w = 0.f;
    attn_warp_seg(qh, K, V, kvh, r0, r1, kq_scale, &m_w, &l_w, so[warp]);
    if (lane == 0) {
        sm[warp] = m_w;
        sl[warp] = l_w;
    }
    __syncthreads();
    float M = sm[0];
#pragma unroll
    for (int w = 1; w < 8; w++) M = fmaxf(M, sm[w]);
    // each thread sums the rescaled partials for its output dims
    if (threadIdx.x < HD) {
        const int i = threadIdx.x;
        float L = 0.f, O = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            const float scale = __expf(sm[w] - M);
            L += sl[w] * scale;
            O += so[w][i] * scale;
        }
        out[head * HD + i] = f2bf(O / L);
    }
}

// ---------------------------------------------------------------- prefill attention (causal, one row)

// Naive causal attention for a prompt chunk: one block (256 threads) per (row, q head); scores over
// [lo, row] (lo = row-2047 for sliding layers) in LOCAL row coordinates; K/V rows are absolute
// (base + r). K/V [cap][NKV*128] bf16 (already normed + rope'd). Q [m][32][128], out [m][32][128].
// All threads share the score (block-reduced dot); threads 0..31 accumulate the 128 output dims.
template <bool SLIDING>
__global__ void k_attn_pf(const bf16* __restrict__ Q, const bf16* __restrict__ K, const bf16* __restrict__ V,
                          bf16* __restrict__ out, int base, int qstride, float kq_scale, int head0 = 0,
                          int nho = 32 * 128) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    constexpr int NKV_ = 2, RATIO = 32 / NKV_;  // GQA ratio is global (32 q / 2 kv heads)
    const int kvh = (head0 + head) / RATIO;
    const int lo = SLIDING ? max(0, row - 2047) : 0;
    const int tid = threadIdx.x;
    const bf16* qh = Q + (size_t)row * qstride + head * 128;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    float m_i = -1e30f, l_i = 0.f;
    __shared__ float sred[8];
    for (int r = lo; r <= row; r++) {
        const bf16* kr = K + (size_t)(base + r) * (NKV_ * 128) + kvh * 128;
        float s = 0.f;
        if (tid < 128) s = bf2f(qh[tid]) * bf2f(kr[tid]);
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if ((tid & 31) == 0) sred[tid >> 5] = s;
        __syncthreads();
        s = sred[0] + sred[1] + sred[2] + sred[3] + sred[4] + sred[5] + sred[6] + sred[7];
        __syncthreads();
        const float m_new = fmaxf(m_i, s * kq_scale);
        const float sc = __expf(m_i - m_new);
        const float p = __expf(s * kq_scale - m_new);
        l_i = l_i * sc + p;
        m_i = m_new;
        if (tid < 32) {
            const bf16* vr = V + (size_t)(base + r) * (NKV_ * 128) + kvh * 128 + tid * 4;
            o0 = o0 * sc + p * bf2f(vr[0]);
            o1 = o1 * sc + p * bf2f(vr[1]);
            o2 = o2 * sc + p * bf2f(vr[2]);
            o3 = o3 * sc + p * bf2f(vr[3]);
        }
    }
    if (tid < 32) {
        const float inv = 1.0f / l_i;
        bf16* orow = out + (size_t)row * nho + head * 128 + tid * 4;
        orow[0] = f2bf(o0 * inv);
        orow[1] = f2bf(o1 * inv);
        orow[2] = f2bf(o2 * inv);
        orow[3] = f2bf(o3 * inv);
    }
}

// ---------------------------------------------------------------- decode GEMV (Q4_K native)

// y[n] = sum_k W[n][k] * x[k], W Q4_K [N][K] (K multiple of 256), x bf16 [K], y fp32 [N].
// One block (256 threads = 8 warps) per output row; warp w covers Q4_K blocks w, w+8, ...
// Each lane dequantizes 8 values of a block and FMAs against x. Multi-row: R rows of x at once.
// OUT = float (default) or bf16: the accumulated row is stored as OUT (bf16 rounds at store).
// xrows: valid rows in x / y (r < xrows); rows >= xrows are neither read nor written (0 = R).
template <int R, typename OUT = float>
__global__ void k_gemv_q4k(const uint8_t* __restrict__ W, const bf16* __restrict__ x, OUT* __restrict__ y,
                           int N, int K, int ldy = 0, int xrows = 0) {
    if (ldy == 0) ldy = N;   // output row stride (0 = packed [R][N])
    if (xrows == 0) xrows = R;
    const int row = blockIdx.x;
    const int nblk = K / 256;
    const int warp = threadIdx.y, lane = threadIdx.x;
    const uint8_t* wrow = W + (long long)row * nblk * 144;
    const int il = lane >> 3, ir = lane & 7;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int b = warp; b < nblk; b += 8) {
        const uint8_t* blk = wrow + (long long)b * 144;
        float wv[8];
        deq_q4k_block(blk, lane, wv);
        const bf16* xlo = x + (long long)b * 256 + 64 * il + 4 * ir;
        const bf16* xhi = xlo + 32;
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (r >= xrows) break;
            const bf16* xr = xlo + (long long)r * K;
            const bf16* xrh = xhi + (long long)r * K;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[r] += wv[j] * bf2f(xr[j]);
                acc[r] += wv[4 + j] * bf2f(xrh[j]);
            }
        }
    }
    // warp reduce each acc
#pragma unroll
    for (int r = 0; r < R; r++)
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
    __shared__ float sh[8][R];
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < R; r++) sh[warp][r] = acc[r];
    __syncthreads();
    if (threadIdx.x == 0 && warp == 0) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (r >= xrows) break;
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) s += sh[w][r];
            if constexpr (std::is_same<OUT, bf16>::value) y[(long long)r * ldy + row] = f2bf(s);
            else y[(long long)r * ldy + row] = s;
        }
    }
}

// Q4_K self-test data: the dequant reference (ggml-quants.c semantics) and a small GEMV check kernel
// input. Kept in kernels.cuh so the .so carries it (build-time verified by glimmer_run --selftest).

// ---------------------------------------------------------------- sampling helpers

// argmax over logits (fp32 [V]) -> single int (block per nothing: one block, grid-stride)
__global__ void k_argmax(const float* __restrict__ logits, int V, int* __restrict__ out_tok) {
    __shared__ float bv[256];
    __shared__ int bi[256];
    float bm = -1e30f;
    int ai = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        if (logits[i] > bm) {
            bm = logits[i];
            ai = i;
        }
    }
    bv[threadIdx.x] = bm;
    bi[threadIdx.x] = ai;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off && bv[threadIdx.x + off] > bv[threadIdx.x]) {
            const float t = bv[threadIdx.x];
            bv[threadIdx.x] = bv[threadIdx.x + off];
            bv[threadIdx.x + off] = t;
            const int ti = bi[threadIdx.x];
            bi[threadIdx.x] = bi[threadIdx.x + off];
            bi[threadIdx.x + off] = ti;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_tok = bi[0];
}

// ---------------------------------------------------------------- small helpers (decode path)

// fp32 -> bf16 pack (n elements)
__global__ void k_pack_f32_bf16(const float* __restrict__ in, bf16* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(in[i]);
}

// QK-norm on the packed decode projection row layout [q 32x128 | k 2x128 | v 2x128] (stride elements).
// grid (34, m), 32 threads. q heads [0, nqh), k heads [nqh, nqh+nkh).
__global__ void k_qknorm_strided(bf16* __restrict__ proj, const bf16* __restrict__ qw, int nqh,
                                 const bf16* __restrict__ kw, int nkh, int stride, float eps) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    bf16* t;
    const bf16* w;
    if (head < nqh) {
        t = proj + (size_t)row * stride + head * 128;
        w = qw;
    } else {
        t = proj + (size_t)row * stride + nqh * 128 + (head - nqh) * 128;
        w = kw;
    }
    float acc = 0.f;
#pragma unroll
    for (int i = threadIdx.x; i < 128; i += 32) {
        const float v = bf2f(t[i]);
        acc += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    const float rms = rsqrtf(__shfl_sync(0xffffffffu, acc, 0) / 128.f + eps);
#pragma unroll
    for (int i = threadIdx.x; i < 128; i += 32) {
        const float v = bf2f(t[i]) * rms;
        t[i] = f2bf(w ? v * bf2f(w[i]) : v);
    }
}

// RoPE on the packed projection layout (local layers only). grid (34, m), 64 threads.
__global__ void k_rope_strided(bf16* __restrict__ proj, const int* __restrict__ pos, int nqh, int nkh, int stride,
                               float theta) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const float pf = (float)pos[row];
    bf16* t = head < nqh ? proj + (size_t)row * stride + head * 128
                         : proj + (size_t)row * stride + nqh * 128 + (head - nqh) * 128;
    const int j = threadIdx.x;  // [0, 64)
    const float inv = 1.0f / powf(theta, (2.0f * (float)j) / 128.0f);
    const float ang = pf * inv;
    const float s = __sinf(ang), c = __cosf(ang);
    const float x0 = bf2f(t[j]), x1 = bf2f(t[j + 64]);
    t[j] = f2bf(x0 * c - x1 * s);
    t[j + 64] = f2bf(x1 * c + x0 * s);
}

// write the k and v parts of the packed projection rows into the layer KV cache at absolute positions.
// proj rows: [.. | k 256 | v 256 | ..] stride elements; k at offset qd, v at qd + 256. grid (m,), 128 threads.
// write the k and v parts of the packed projection rows into the layer KV cache at absolute
// positions: K -> kvk + p*256, V -> kvv + p*256 (separate regions). grid (m,), 128 threads.
__global__ void k_kv_write(const bf16* __restrict__ proj, bf16* __restrict__ kvk, bf16* __restrict__ kvv, int qd,
                           int stride, const int* __restrict__ pos, int cap) {
    const int row = blockIdx.x;
    const int p = pos[row];
    if (p >= cap) return;
    const bf16* src = proj + (size_t)row * stride + qd;  // k 256 then v 256
    bf16* dk = kvk + (size_t)p * 256;
    bf16* dv = kvv + (size_t)p * 256;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        dk[i] = src[i];
        dv[i] = src[256 + i];
    }
}

// decode gate: out = sigmoid(g_fp32) * a_bf16 (n elements)
__global__ void k_sigmoid_mul_pack(const float* __restrict__ g, const bf16* __restrict__ a, bf16* __restrict__ out,
                                   int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(1.0f / (1.0f + __expf(-g[i])) * bf2f(a[i]));
}

// prefill gate: out = sigmoid(g_bf16) * a_bf16
__global__ void k_sigmoid_mul_bf16(const bf16* __restrict__ g, const bf16* __restrict__ a, bf16* __restrict__ out,
                                   long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = bf2f(g[i]);
        out[i] = f2bf((1.0f / (1.0f + __expf(-gv))) * bf2f(a[i]));
    }
}

// decode FFN: out = silu(g_fp32) * u_fp32
__global__ void k_silu_pack(const float* __restrict__ g, const float* __restrict__ u, bf16* __restrict__ out,
                            int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        out[i] = f2bf(gv / (1.0f + __expf(-gv)) * u[i]);
    }
}

// batched embedding dequant: rows tok[0..m) of the Q4_K [VOCAB][H] table -> out [m][H] bf16.
// one block (256 threads) per row.
__global__ void k_deq_emb_rows(const uint8_t* __restrict__ emb, const int* __restrict__ tok, bf16* __restrict__ out,
                               int H) {
    const int row = blockIdx.x;
    const int nblk = H / 256;
    const uint8_t* w = emb + (long long)tok[row] * nblk * 144;
    // 8 warps x 32 lanes; warp w covers blocks w, w+8, ...
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int il = lane >> 3, ir = lane & 7;
    for (int b = warp; b < nblk; b += 8) {
        float y[8];
        deq_q4k_block(w + (long long)b * 144, lane, y);
        bf16* o = out + (long long)row * H + (long long)b * 256 + 64 * il + 4 * ir;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            o[j] = f2bf(y[j]);
            o[32 + j] = f2bf(y[4 + j]);
        }
    }
}

// final logit transform: l = cap * tanh(l * scale / cap)
__global__ void k_softcap(float* __restrict__ logits, int V, float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < V) {
        const float x = logits[i] * scale / cap;
        logits[i] = cap * tanhf(x);
    }
}

// ---------------------------------------------------------------- TP2 tensor-parallel collectives
//
// Slim all-reduce fused with the residual add and the next RMSNorm (Glimmer's post-attn / post-ffw
// post-norms: x = resid + norm(sublayer(x))). Arithmetic contract -- identical on every rank:
//   v  = own + peer partial            (fp32 add is commutative -> bitwise identical on both)
//   xb = bf16(v)                       (the single-card path stores projection outputs as bf16)
//   xn = bf16(rmsnorm(xb) * w)         (w may be null)
//   res += xn
// ngpu == 1 never launches these (the host runs the v1 single-card chain instead).
//
// Transport (ngpu == 2, P2P over the peer-access patch; 26.3 GB/s measured SM-store):
// this rank SM-stores its partial rows into the PEER's receive buffer, raises the peer's flag;
// the peer spins on its LOCAL flag, reads its LOCAL buffer, sums, then raises THIS rank's cons
// word so the next write generation may overwrite. Two slots per direction (parity of the call
// index) so a fast rank may run one collective ahead while the slow rank still reads the other
// slot -- the peer-to-peer flag / cons words are compared with == against the call index (exact
// match), never <, so a rank that lags more than one slot simply waits (no false release, no
// buffer overwrite race).
// Call index: a HOST-side counter, identical on both ranks because the host issues the two
// ranks' kernels of one layer in lock-step (rank 0's AR then rank 1's AR, alternating per layer).
// The index is passed as a kernel argument -- no device-side sequence to drift.
// Per-rank control words, all in this rank's memory (the peer writes flag/cons over P2P):
//   ctl[0] flag[2]  peer's partial for call idx (slot idx%2) is ready   (peer sets; I spin ==)
//   ctl[1] cons[2]  the peer finished reading my call idx's rows        (peer sets; I spin ==)
//   ctl[2] doneW    write-phase block arrival counter   (local)
//   ctl[3] doneR    read-phase block arrival counter    (local)
// grid: few blocks, all resident; each block grid-strides over rows and owns whole rows (per-row
// rmsnorm needs no cross-block reduction).

struct TpCtl {
    unsigned* w;         // [4] flag[2], cons[2], doneW, doneR (device memory of this rank)
    void* peer_recv;     // the peer's receive buffer for this collective (I store my rows there)
    unsigned* peer_ctl;  // the peer's ctl word array (I raise peer flag/cons over P2P)
    unsigned idx;        // this collective's call index (host-side, identical on both ranks)
};

__device__ __forceinline__ void st_rel_sys(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acq_sys(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// one row of quads (H/4) from src to dst (P2P or local), thread-strided
template <bool FP32>
__device__ __forceinline__ void tp_copy_row(char* __restrict__ dst, const char* __restrict__ src, size_t off, int n4) {
    if constexpr (FP32) {
        const float4* s4 = reinterpret_cast<const float4*>(src + off);
        float4* d4 = reinterpret_cast<float4*>(dst + off);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        const uint2* s2 = reinterpret_cast<const uint2*>(src + off);
        uint2* d2 = reinterpret_cast<uint2*>(dst + off);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) d2[i] = s2[i];
    }
}
// read quad i of one row from a local buffer
template <bool FP32>
__device__ __forceinline__ float4 tp_load_q4(const char* buf, size_t off, int i) {
    if constexpr (FP32) return reinterpret_cast<const float4*>(buf + off)[i];
    const uint2 u = reinterpret_cast<const uint2*>(buf + off)[i];
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

// All-reduce fused: resid += bf16(own + peer partial); xn = bf16(rmsnorm(xb) * norm_w).
// partial: [m][H] (FP32 ? fp32 : bf16). my_recv: this rank's receive buffer (the peer stores there).
template <bool FP32, bool HAS_NORM>
__global__ void k_ar_fused(bf16* resid, const char* partial, int m, int H,
                           char* my_recv, TpCtl tp, const bf16* norm_w, float eps,
                           bf16* xn) {
#ifdef GLIMMER_AR_ENTRY
    if (blockIdx.x == 0 && threadIdx.x == 0) resid[0] = f2bf(123.f);  // "kernel ran" marker
#endif
    const unsigned s = tp.idx;       // call index (host-side, exact)
    const int slot = s & 1;          // two slots per direction
    const int n4 = H / 4;            // quads per row
    const size_t rowb = FP32 ? (size_t)H * 4 : (size_t)H * 2;  // bytes per row
    const size_t slotoff = (size_t)slot * m * rowb;  // slot stride in the receive buffer
    // ---- write phase: wait the peer's cons for the slot I am about to overwrite (the peer must
    // have finished reading it -- cons[slot] == s-2, or the slot was never used: s < 2),
    // then store my rows into the peer's recv slot; the last block raises the peer's flag.
    if (threadIdx.x == 0) {
        const unsigned need = s >= 2 ? s - 2 : 0;  // cons values seen: 0 (init) then s-2, s-1, ...
        unsigned spins = 0;
        while (ld_acq_sys(tp.w + 2 + slot) != need) {
            if (++spins > 50000000u) {  // ~seconds of spinning: report and give up
                printf("[ardbg] W-stall idx=%u slot=%d need=%u cons=%u\n", s, slot, need,
                       ld_acq_sys(tp.w + 2 + slot));
                break;
            }
            __nanosleep(64);
        }
    }
    __syncthreads();
    for (int r = blockIdx.x; r < m; r += gridDim.x)
        tp_copy_row<FP32>((char*)tp.peer_recv + slotoff, partial, (size_t)r * rowb, n4);
    // every writing thread fences its own stores, then the block syncs, so the flag raised by
    // thread 0 (after all blocks arrived) orders ALL of this block's peer writes -- a fence by
    // thread 0 alone would not cover the other threads' stores.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(tp.w + 4, 1u) == gridDim.x - 1) {
            tp.w[4] = 0;
            st_rel_sys(tp.peer_ctl + slot, s);  // peer flag[slot] = s
        }
    }
    // ---- read phase: wait my flag[slot] == s (the peer's rows are here), sum.
    if (threadIdx.x == 0) {
        unsigned spins = 0;
        while (ld_acq_sys(tp.w + slot) != s) {
            if (++spins > 50000000u) {
                printf("[ardbg] R-stall idx=%u slot=%d flag=%u\n", s, slot, ld_acq_sys(tp.w + slot));
                break;
            }
            __nanosleep(64);
        }
    }
    __syncthreads();
    // per-row staging of xb (bf16-rounded fp32) so the norm pass needs no second peer read
    extern __shared__ float sv[];  // [H] floats when HAS_NORM
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        const size_t off = (size_t)r * rowb;
        bf16* rr = resid + (size_t)r * H;
        float q = 0.f;  // sum of squares of xb (per row)
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            // (inline-repro formulation: float* indexing, no char* arithmetic)
            const float4* prow = reinterpret_cast<const float4*>(partial + off);
            const float4* rrow = reinterpret_cast<const float4*>(my_recv + slotoff + off);
            float4 v = prow[i];
            {
                const float4 peer = rrow[i];
#ifdef GLIMMER_AR_DBG
                {  // debug: xn = own (cols 0-3) | peer (cols 4-7) | my_recv ptr bits (cols 8-11)
                    __nv_bfloat162* xo = reinterpret_cast<__nv_bfloat162*>(xn + (size_t)r * H);
                    const int c = 4 * i;
                    if (c < 12) {
                        if (c < 4) { xo[c / 2] = __floats2bfloat162_rn(v.x, v.y); }
                        else if (c < 8) { xo[c / 2] = __floats2bfloat162_rn(peer.x, peer.y); }
                        else {
                            // write the raw peer value into resid so nothing overwrites it later
                            const float4 praw = tp_load_q4<FP32>(my_recv + slotoff, (size_t)r * rowb, i);
                            float* rr2 = reinterpret_cast<float*>(resid) + (size_t)r * H + 4 * i;
                            rr2[0] = praw.x; rr2[1] = praw.y; rr2[2] = praw.z; rr2[3] = praw.w;
                        }
                    }
                }
#endif
                v = make_float4(v.x + peer.x, v.y + peer.y, v.z + peer.z, v.w + peer.w);
            }
            const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
            const float2 flo = __bfloat1622float2(lo), fhi = __bfloat1622float2(hi);
            if constexpr (HAS_NORM) {
                sv[4 * i + 0] = flo.x;
                sv[4 * i + 1] = flo.y;
                sv[4 * i + 2] = fhi.x;
                sv[4 * i + 3] = fhi.y;
            } else {
                rr[4 * i + 0] = f2bf(bf2f(rr[4 * i + 0]) + flo.x);
                rr[4 * i + 1] = f2bf(bf2f(rr[4 * i + 1]) + flo.y);
                rr[4 * i + 2] = f2bf(bf2f(rr[4 * i + 2]) + fhi.x);
                rr[4 * i + 3] = f2bf(bf2f(rr[4 * i + 3]) + fhi.y);
            }
            q += flo.x * flo.x + flo.y * flo.y + fhi.x * fhi.x + fhi.y * fhi.y;
        }
        if constexpr (HAS_NORM) {
            // ---- pass 2: xn = bf16(rmsnorm(xb) * w); resid += xn  (Glimmer's post-norm residual)
            __shared__ float sred[8];
            for (int o = 16; o > 0; o >>= 1) q += __shfl_down_sync(0xffffffffu, q, o);
            if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = q;
            __syncthreads();
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) tot += sred[w];
            const float rms = rsqrtf(tot / (float)H + eps);
            bf16* xo = xn + (size_t)r * H;
            for (int i = threadIdx.x; i < H; i += blockDim.x) {
                const bf16 xnv = f2bf(sv[i] * rms * bf2f(norm_w[i]));
                xo[i] = xnv;
                rr[i] = f2bf(bf2f(rr[i]) + bf2f(xnv));
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        if (atomicAdd(tp.w + 5, 1u) == gridDim.x - 1) {  // read phase done -> release the peer
            tp.w[5] = 0;
            st_rel_sys(tp.peer_ctl + 2 + slot, s);  // peer cons[slot]: I have read call s
        }
    }
}

// Local all-reduce reduce phase (DMA transport): resid += bf16(own + peer); xn = bf16(rmsnorm(xb)*w).
// own: [m][H] (FP32 ? fp32 : bf16); peer: the peer's rows, already copied into this card's memory
// (same layout). One block per row (grid-strided), per-row norm in two passes (xb staged in shared).
template <bool FP32>
__global__ void k_ar_reduce(bf16* __restrict__ resid, const char* __restrict__ own, const char* __restrict__ peer,
                            int m, int H, const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ xn) {
    const int n4 = H / 4;
    const size_t rowb = FP32 ? (size_t)H * 4 : (size_t)H * 2;
    extern __shared__ float sv[];  // [H] floats
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        const size_t off = (size_t)r * rowb;
        bf16* rr = resid + (size_t)r * H;
        float q = 0.f;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 a = tp_load_q4<FP32>(own, off, i);
            const float4 b = tp_load_q4<FP32>(peer, off, i);
#ifdef GLIMMER_RT_DBG
            if (blockIdx.x == 0 && threadIdx.x == 0 && i == 0)
                printf("k_ar_reduce r=%d i=%d own=(%f,%f,%f,%f) peer=(%f,%f,%f,%f)\n", r, i, a.x, a.y, a.z, a.w,
                       b.x, b.y, b.z, b.w);
#endif
            const float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
            const float2 flo = __bfloat1622float2(lo), fhi = __bfloat1622float2(hi);
            sv[4 * i + 0] = flo.x;
            sv[4 * i + 1] = flo.y;
            sv[4 * i + 2] = fhi.x;
            sv[4 * i + 3] = fhi.y;
            q += flo.x * flo.x + flo.y * flo.y + fhi.x * fhi.x + fhi.y * fhi.y;
        }
        __shared__ float sred[8];
        for (int o = 16; o > 0; o >>= 1) q += __shfl_down_sync(0xffffffffu, q, o);
        if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = q;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += sred[w];
        const float rms = rsqrtf(tot / (float)H + eps);
        bf16* xo = xn + (size_t)r * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const bf16 xnv = f2bf(sv[i] * rms * bf2f(norm_w[i]));
            xo[i] = xnv;
            rr[i] = f2bf(bf2f(rr[i]) + bf2f(xnv));
        }
        __syncthreads();
    }
}

// DMA all-gather assembly: full[r][0..Vh) = my half, full[r][Vh..2Vh) = the peer's half (already
// copied into this card's memory). mine / peer_half: [m][Vh] fp32; full: [m][2*Vh] fp32.
__global__ void k_ag_assemble(const float* __restrict__ mine, const float* __restrict__ peer_half,
                              float* __restrict__ full, int m, int Vh) {
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < (long long)m * 2 * Vh;
         idx += (long long)gridDim.x * blockDim.x) {
        const int r = (int)(idx / (2 * Vh));
        const int i = (int)(idx % (2 * Vh));
        full[idx] = i < Vh ? mine[(size_t)r * Vh + i] : peer_half[(size_t)r * Vh + (i - Vh)];
    }
}

// lm-head all-gather (TP): this rank's half of the vocab logits -> the peer's aggregate buffer
// over P2P; then the peer's half (already in my buffer) completes my full rows. `mine` and
// `my_agg` are [m][Vh] (row-major, Vh = local vocab rows); `full` is [m][2*Vh] assembled per row
// as [my half | peer half], preserving vocab order. Same flag/cons protocol as k_ar_fused.
__global__ void k_ag_logits(const float* __restrict__ mine, float* __restrict__ full, int m, int Vh,
                            float* __restrict__ my_agg, TpCtl tp) {
    const unsigned s = tp.idx;
    const int slot = s & 1;
    const long long n = (long long)m * Vh;
    const size_t slotoff = (size_t)slot * n * 4;
    if (threadIdx.x == 0) {
        const unsigned need = s >= 2 ? s - 2 : 0;
        while (ld_acq_sys(tp.w + 2 + slot) != need) __nanosleep(64);
    }
    __syncthreads();
    float* peer_agg = (float*)((char*)tp.peer_recv + slotoff);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        peer_agg[i] = mine[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(tp.w + 4, 1u) == gridDim.x - 1) {
            tp.w[4] = 0;
            st_rel_sys(tp.peer_ctl + slot, s);
        }
    }
    if (threadIdx.x == 0)
        while (ld_acq_sys(tp.w + slot) != s) __nanosleep(64);
    __syncthreads();
    // per-row assembly: full[r][0..Vh) = my half, full[r][Vh..2Vh) = the peer's half.
    // full == nullptr (the non-sampling rank): skip the assembly, the collective still runs.
    if (full != nullptr)
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < (long long)m * 2 * Vh;
             idx += (long long)gridDim.x * blockDim.x) {
            const int r = (int)(idx / (2 * Vh));
            const int i = (int)(idx % (2 * Vh));
            full[idx] = i < Vh ? mine[(size_t)r * Vh + i] : my_agg[(size_t)r * Vh + (i - Vh)];
        }
    if (threadIdx.x == 0) {
        if (atomicAdd(tp.w + 5, 1u) == gridDim.x - 1) {
            tp.w[5] = 0;
            st_rel_sys(tp.peer_ctl + 2 + slot, s);
        }
    }
}

}  // namespace glimmer