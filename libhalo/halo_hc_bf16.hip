/* Derived from libr4d/r4d_hc_bf16.hip by the libhalo rename transform (2026-10-26),
 * then ported to gfx1151; see libhalo/README.md. */
// halo_hc_bf16.hip -- the gated residual (hyper-connections): hc_enter, hc_read,
// hc_write and hc_project.
//
// Qwen4-Exp carries a residual stream `hc` times the model width, with no pre-norm and no residual
// add: every block reads a data-dependent mix of the hc sub-streams and writes its output back into
// all of them with hc data-dependent gains. Schema: docs/OPS.md; composition:
// arch/common/rad_block_hc.h.
//
// ============================== hc_read is two kernels ==============================
//
// The read is
//
//     N   = grouped_rmsnorm(h)                     [HN]   HN = hc * n
//     d   = silu(W_down @ N / hc)                  [LR]   LR = lowrank
//     x   = mean_c( sigmoid(W_up @ d)[c] * N[c] )  [n]
//     inj = 2 * sigmoid(W_inj @ N / hc)            [hc]
//
// `x` depends on all of `d`, so no workgroup can produce a channel of `x` before every column of
// `d` exists. The kernel boundary serves as the grid-wide barrier, without cooperative launch.
//
// Weight traffic, not arithmetic, decides the decomposition. At Qwen3.8-Flash-Next's shape
// (n 2560, hc 4, LR 320) each mixing matrix is 6.55 MB and there are 96 connections: 1.27 GB per
// step, a 2.1 ms floor at ~600 GB/s, against a negligible 6.6M MACs per token. So each weight byte
// must be read once per step:
//
//   kernel A   grid (ceil(LR/64), T). A workgroup owns 64 columns of W_down and reads all of h
//              for the norm, so W_down is read once and h ceil(LR/64) times per row (100 KB
//              against 1.3 MB of W_down per workgroup).
//   kernel B   grid (n/128, T). A workgroup owns 128 channels (hc*128 rows of W_up), so W_up is
//              read once, and `u` is never materialised because the workgroup holds all hc rows of
//              a channel and does the mean itself.
//
// 128 channels are exactly one fp8 scale group, so kernel B also quantises `x` to fp8 with no
// extra pass or launch (a separate quant_act_fp8 at 96 connections would cost ~0.43 ms of launch
// overhead).
//
// Tiled path: above ~8 rows the per-row kernels would re-read both matrices per row, so the
// products run tiled. A tile over the flattened channel index (64 consecutive `j`) covers one
// sub-stream, putting a channel's hc terms in different workgroups; `u` must then go through
// `ubuf` and a third kernel (`hc_mix`), costing a launch and a 1.28 MB round trip per connection.
//
// `hc_up_mix_tiled_kernel` instead tiles over (sub-stream, channel) pairs: the same W_up bytes in
// hc runs of NT/hc rows, with all hc terms of a channel in one workgroup. A workgroup then owns
// NT/hc = 16 channels of a 128-wide scale group, so an arrival counter lets the last of the eight
// workgroups covering a group quantise it (1-2% of the step at multi-sequence decode, same
// output). At the 128-row prefill tile the same pairing is `hc_up_mix_wide_kernel`, which keeps a
// channel's sub-streams in one lane's accumulators instead of LDS.
//
// ============================== matching the reference ==============================
//
// libref/ref_hc.cpp is the oracle. torch's grouped norm returns `.type_as(x)`, so the reference
// model reads a bf16 N in both matrix products and the final multiply. This kernel narrows N, `d`
// and sigmoid(u) in the same places. Sums of squares are f32 here and f64 there, within bf16
// tolerance.
#include <hip/hip_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdlib>
#include <mutex>
#include "halo.h"
#include "halo_emit.h"
#include "halo_gdn_args.h"
#include "halo_common.h"
#include "halo_chain.h"
#include "halo_gdn_wmma.h"
#include "halo_fwht.h"
#include "halo_hc_fp8.h"
#include "halo_q8.h"

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8
constexpr int kDownTAMax = 64;   // columns of W_down a workgroup owns, at most
constexpr int kUpRows  = 64;     // rows of W_up a workgroup owns
constexpr int kWantWG  = 64;     // workgroups worth launching, when the CU count cannot be read

/* Returns WGPs, not CUs: `hipDeviceProp_t::multiProcessorCount` reports WGPs on RDNA, two CUs
 * each (the R9700 has 64 CUs in 32 WGPs). Left as is on purpose: it is a floor on workgroups worth
 * launching, and here grids of 40, 80 and 160 perform the same. Halving `ta` only doubles redundant
 * work, since each workgroup re-reads all of `h` and the norm weight (60 KiB here) before its own
 * W_down columns (4.8 MB of re-read at ta=4, 2.4 MB at ta=8). A kernel short of blocks should
 * double the number at its own call site. */
static inline int want_wg() {
    static const int v = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return kWantWG;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return kWantWG;
        return pr.multiProcessorCount > 0 ? pr.multiProcessorCount : kWantWG;
    }();
    return v;
}

constexpr int kUpTB    = 128;    // CHANNELS a workgroup owns -- and one fp8 scale group
constexpr int kFp8Grp  = 128;
constexpr int kDotU    = 4;      // 512-byte loads a wave keeps in flight over a long weight row

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v)    { return v * sigmoidf_(v); }
__device__ __forceinline__ float nbf(float v)       { return bf2f(f2bf(v)); }

/* bf16 in whole registers. gfx12's compiler holds a 16-bit value in a register half: shorts written
 * through a union cost a half move each before the pack, and a lone d16 load leaves the other half
 * live, waiting on that register's last write. These helpers keep values 32 bits wide (pairs packed
 * with f2bf2, same rounding as f2bf; halves read by shift and mask; lone bf16 loaded zero-extended)
 * and give the same bits. */
__device__ __forceinline__ uint4 f2bf8(const float (&f)[8]) {
    return make_uint4(f2bf2(f[0], f[1]), f2bf2(f[2], f[3]), f2bf2(f[4], f[5]), f2bf2(f[6], f[7]));
}
__device__ __forceinline__ void bf8_f(uint4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}
__device__ __forceinline__ void bf8_f(halo_u32x4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}
/* Read through a global pointer; through a generic one the load is still flat_load_d16_b16. */
typedef __attribute__((address_space(1))) const unsigned short* hc_gu16;
__device__ __forceinline__ uint32_t bfw(const unsigned short* p) { return *(hc_gu16)p; }
__device__ __forceinline__ float    bfw_f(uint32_t w)            { return __uint_as_float(w << 16); }

/* ---- E4M3 mixing matrices (halo_hc_fp8.h) ------------------------------------------------
 *
 * Every kernel reading mix_down or mix_up has an F8 form, selected by the stored dtype: a row is
 * its codes then its f32 group scales, `ld` bytes apart. Per-row kernels multiply codes in f32 and
 * scale each group's partial sum; tiled kernels decode into their bf16 staging tile with the scale
 * applied and keep the bf16 WMMA. The bf16 form compiles from the same text with F8 false. */

/* Eight E4M3 codes, two dwords of them, to f32 in order: v_cvt_pk_f32_fp8, two a time. */
__device__ __forceinline__ void e4m3x8(uint32_t lo, uint32_t hi, float* f) {
    const v2f a = __builtin_amdgcn_cvt_pk_f32_fp8((int)lo, false);
    const v2f b = __builtin_amdgcn_cvt_pk_f32_fp8((int)lo, true);
    const v2f c = __builtin_amdgcn_cvt_pk_f32_fp8((int)hi, false);
    const v2f d = __builtin_amdgcn_cvt_pk_f32_fp8((int)hi, true);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

/* Eight bf16 of a uint4 to f32, in order. */
__device__ __forceinline__ void bf16x8(const uint4& v, float* f) {
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i]     = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

/* Eight codes of an E4M3 row, decoded and scaled into the bf16 a tiled kernel stages. */
__device__ __forceinline__ uint4 e4m3x8_bf16(const unsigned char* __restrict__ codes, float sc) {
    const uint2 c = *(const uint2*)codes;
    float f[8];
    e4m3x8(c.x, c.y, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] *= sc;
    return f2bf8(f);
}

/* A wave's dot of the natural-order LDS vector with one E4M3 row of mix_down. A lane takes sixteen
 * consecutive codes of every 512-element step (one 16-byte load, so a wave requests 512 bytes like
 * the bf16 dots). The sixteen share one 128-group, whose scale multiplies the lane's partial sum
 * for the step. kU steps are loaded before the first is summed. K is a multiple of 512. */
constexpr long kHc8Step = kWave * 16;

__device__ __forceinline__ float hc8_dot16(const unsigned short* __restrict__ sv, uint4 c) {
    float wf[16], nf[16];
    e4m3x8(c.x, c.y, wf);
    e4m3x8(c.z, c.w, wf + 8);
    bf16x8(*(const uint4*)sv, nf);
    bf16x8(*(const uint4*)(sv + 8), nf + 8);
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) p = fmaf(wf[t], nf[t], p);
    return p;
}

template <int kU>
__device__ __forceinline__ float hc8_dot_down(const unsigned short* __restrict__ sv,
                                              const unsigned char* __restrict__ wr, long K,
                                              int lane) {
    const float* __restrict__ sr = (const float*)(wr + K);
    float acc = 0.0f;
    long  j = 0;
    for (; j + kHc8Step * kU <= K; j += kHc8Step * kU) {
        uint4 c[kU];
        float s[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            c[u] = *(const uint4*)(wr + e);
            s[u] = sr[e / halo_hc8::kDownGroup];
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            acc = fmaf(hc8_dot16(sv + e, c[u]), s[u], acc);
        }
    }
    for (; j < K; j += kHc8Step) {
        const long e = j + lane * 16;
        acc = fmaf(hc8_dot16(sv + e, *(const uint4*)(wr + e)), sr[e / halo_hc8::kDownGroup], acc);
    }
    return acc;
}

/* One thread's quarter of an E4M3 row of mix_up against RG rows of `d` in LDS. The quarter is the
 * row's scale group (halo_hc8::up_group), so its partial sums are complete before scaling, and four
 * threads' sums make the row. All of a quarter's sixteen-code loads issue before the first is used
 * (five at lowrank 320); kUpMaxQ bounds lowrank at 512. */
constexpr int kUpMaxQ = 8;
template <int RG>
__device__ __forceinline__ void hc8_dot_up(const float* __restrict__ sd, long lr,
                                           const unsigned char* __restrict__ wr, int q4,
                                           float* acc) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
    uint4 c[kUpMaxQ];
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i)
        if (i < nq) c[i] = *(const uint4*)(wr + k0 + 16 * i);
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i) {
        if (i >= nq) break;
        float wf[16];
        e4m3x8(c[i].x, c[i].y, wf);
        e4m3x8(c[i].z, c[i].w, wf + 8);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float* dr = sd + (long)r * lr + k0 + 16 * i;
#pragma unroll
            for (int t = 0; t < 16; ++t) acc[r] = fmaf(wf[t], dr[t], acc[r]);
        }
    }
    const float sc = ((const float*)(wr + lr))[q4];
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float a = acc[r] * sc;
        a += __shfl_xor(a, 1);
        a += __shfl_xor(a, 2);
        acc[r] = a;
    }
}

/* On the VALU, not the LDS crossbar (halo_common.h). The norm prologue reduces `hc + 1`
 * accumulators back to back with a runtime `hc`, so the exchanges form one long dependency chain.
 * Bit-identical: same lanes, same order. */
__device__ __forceinline__ float wave_sum(float v) { return halo_wave_sum(v); }

/* ============================================================== hc_enter
 *
 * h[c][i] = x[i] for every stream. One launch per step; its own op because the embedding lookup's
 * weight is [vocab, n] and a wide output would need a different weight shape. */
__global__ __launch_bounds__(kThreads)
void hc_enter_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ h,
                     long rows, long n, int hc, long xrow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const unsigned short v = xp[i];
        for (int c = 0; c < hc; ++c) hp[(long)c * n + i] = v;
    }
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
__device__ __forceinline__ void hc_write_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

/* hc_write_kernel's chained form (halo_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    if (CH::on) halo_chain_wait();
    hc_write_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    if (CH::on) halo_chain_done();
}

/* ============================================================== hc_project
 *
 * The control vector (core/cvec.h): h[s] -= scale * (h[s] . v_s) * v_s for each of the hc streams of
 * a row whose `on` flag is 1 -- llama.cpp's `--cvec-mode project`, issued after a layer's write into
 * the stream. `vsep` selects the direction's layout: 0 is ONE direction for every stream (the dot is
 * per stream against the same v, the original behaviour), and a nonzero `vsep` (the direction
 * stride, `n`) is a PER-STREAM table, where stream s reads its own direction at v + s*n. Hy4's four
 * hyper-connection streams carry the refusal signal differently (cosines 0.1-0.6), so the published
 * refusal vector is per-stream (docs/HY4-FLASH.md in alesha-pro/Hy4-flash-Uncensored-GGUF).
 * One workgroup per (row, stream), and a zero flag is not read and not written, so an unprojected
 * request's stream is the stock model's. */
__global__ __launch_bounds__(kThreads)
void hc_project_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                       const int32_t* __restrict__ on, long rows, long n, long hrow, float scale,
                       long vsep) {
    const long r = blockIdx.y;
    if (r >= rows || on[r] == 0) return;   /* a row's switch: the whole workgroup takes it */
    const long s = (long)blockIdx.x;
    const float* vs = v + s * vsep;
    unsigned short* hp = h + r * hrow + s * n;

    float acc = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) acc += bf2f(hp[i]) * vs[i];
    /* A wave sums itself and the waves meet in LDS, at kWave 32: the shuttle is the wave's own
     * width here, not the 64 a 64-wide __shfl_down would assume but gfx12 does not run. */
    __shared__ float s_g[kWaves];
    const float w = halo_wave_sum(acc);
    if ((threadIdx.x % kWave) == 0) s_g[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int k = 0; k < kWaves; ++k) g += s_g[k];
        s_g[0] = g * scale;
    }
    __syncthreads();

    const float g = s_g[0];
    for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) - g * vs[i]);
}

/* ============================================================== hc_add
 *
 * Additive control vector (core/cvec.h, mode="add"): h[s] += scale * v_s for each of the hc
 * streams of a row whose `on` flag is nonzero. `vsep` = 0 shares one vector across all streams;
 * `vsep` = n reads stream s's own row at v + s*n. Single-pass, no LDS or reduction needed; a row
 * whose flag is 0 returns immediately without reading or writing `h`. */
__global__ __launch_bounds__(kThreads)
void hc_add_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                   const int32_t* __restrict__ on, long rows, long n, long hrow, float scale,
                   long vsep) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const int32_t flag = on[r];
    if (flag == 0) return;   /* a row's switch: the whole workgroup takes it */
    const float rscale = (flag > 0) ? scale : (scale * ((float)(-flag) * 1e-4f));
    const long s = (long)blockIdx.x;
    const float* vs = v + s * vsep;
    unsigned short* hp = h + r * hrow + s * n;

    for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) + rscale * vs[i]);
}

/* ============================================================== hc_token_gate_eval
 *
 * CAST v2/v3 Variant A per-token soft-ramp multi-gate evaluator: runs on gate_layer BEFORE any
 * steering on gate_layer. One workgroup per (gate g, row r). Zero D2H syncs. */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_eval_kernel(const unsigned short* __restrict__ h,
                               const float* __restrict__ gtbl,
                               const float* __restrict__ gcfg,
                               const int32_t* __restrict__ on,
                               float* __restrict__ row_gates,
                               long rows, long n, int hc, long hrow,
                               int n_gates, long rgrow,
                               int eval_mask, int raw_mode) {
    const int g = (int)blockIdx.x;
    const long r = (long)blockIdx.y;
    if (g >= n_gates || r >= rows) return;
    if (((eval_mask >> g) & 1) == 0) return;

    const int32_t flag = on[r];
    const int phase = flag & 0xF;
    const float* cfg = gcfg + (long)g * 5;
    const int pmask = (int)cfg[4];
    if (phase < 2 || phase > 4) {
        if (threadIdx.x == 0) row_gates[r * rgrow + g] = 0.0f;
        return;
    }
    if (pmask <= 0 || ((pmask >> (phase - 2)) & 1) == 0) {
        if (threadIdx.x == 0) row_gates[r * rgrow + g] = raw_mode ? -1.0f : 0.0f;
        return;
    }

    const long hn = (long)hc * n;
    const unsigned short* hp = h + r * hrow;
    const float* mu = gtbl + (long)g * hn;
    const float* c  = gtbl + (long)(n_gates + g) * hn;

    float ss = 0.0f;
    float dot = 0.0f;
    for (long j = threadIdx.x; j < hn; j += kThreads) {
        const float d = bf2f(hp[j]) - mu[j];
        ss  += d * d;
        dot += d * c[j];
    }
    __shared__ float s_ss[kWaves];
    __shared__ float s_dot[kWaves];
    const float wss  = halo_wave_sum(ss);
    const float wdot = halo_wave_sum(dot);
    if ((threadIdx.x % kWave) == 0) {
        const int wid = threadIdx.x / kWave;
        s_ss[wid]  = wss;
        s_dot[wid] = wdot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot_ss = 0.0f, tot_dot = 0.0f;
        for (int k = 0; k < kWaves; ++k) {
            tot_ss  += s_ss[k];
            tot_dot += s_dot[k];
        }
        const float inv_norm = rsqrtf(tot_ss + 1e-12f);
        const float s      = tot_dot * inv_norm;
        const float tau_lo = cfg[0];
        const float tau_hi = cfg[1];
        const float gscale = cfg[2];
        const float gsign  = cfg[3];
        const float v      = gsign * s;
        float e_raw;
        if (tau_hi > tau_lo) {
            const float t = (v - tau_lo) / (tau_hi - tau_lo);
            e_raw = fminf(fmaxf(t, 0.0f), 1.0f);
        } else {
            e_raw = (v >= tau_lo) ? 1.0f : 0.0f;
        }
        row_gates[r * rgrow + g] = raw_mode ? e_raw : (e_raw * gscale);
    }
}

/* ============================================================== hc_token_gate_pid
 *
 * CAST v3 DFly2-safe card-side rolling-window leaky-PID controller.
 * One block per (seq i, gate g). */
__global__ __launch_bounds__(1)
void hc_token_gate_pid_kernel(float* __restrict__ row_gates,
                              const float* __restrict__ pid_cfg,
                              const float* __restrict__ gcfg,
                              const int32_t* __restrict__ on,
                              const int32_t* __restrict__ cu,
                              const int32_t* __restrict__ num_accepted,
                              float* __restrict__ pid_state,
                              long rows, int n_gates, int max_slots, int pid_hist,
                              long rgrow, long psrow, int eval_mask) {
    const int i = (int)blockIdx.x;
    const int g = (int)blockIdx.y;
    if (g >= n_gates) return;
    if (((eval_mask >> g) & 1) == 0) return;

    const int32_t row0 = cu[i];
    const int32_t row1 = cu[i + 1];
    if (row0 < 0 || row0 >= row1 || row0 >= rows) return;
    const int32_t rend = (row1 < rows) ? row1 : (int32_t)rows;
    const int32_t f0 = on[row0];
    const int32_t fl = on[rend - 1];
    if ((f0 & 0xF) < 2 && (fl & 0xF) < 2) return;
    const int32_t active_flag = ((f0 & 0xF) >= 2) ? f0 : fl;
    if ((active_flag & 0xF) > 4) return;
    const int32_t slot = (active_flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;

    const float* cfg = pid_cfg + (long)g * 5;
    const float kp = cfg[0], ki = cfg[1], kd = cfg[2], gamma = cfg[3], i_max = cfg[4];
    const float gscale = gcfg[(long)g * 5 + 2];

    const int32_t n_acc = num_accepted ? num_accepted[i] : 1;
    int32_t prev_idx = n_acc - 1;
    if (prev_idx < 0) prev_idx = 0;
    if (prev_idx >= pid_hist) prev_idx = pid_hist - 1;

    float* hist = pid_state + (long)slot * psrow + (long)g * pid_hist * 2;
    float I_prev = hist[(long)prev_idx * 2 + 0];
    float e_prev = hist[(long)prev_idx * 2 + 1];
    const int32_t q_len = rend - row0;
    const bool is_prefill_chunk = ((f0 & 0x20) != 0) || ((fl & 0x20) != 0) ||
                                  ((f0 & 0xF) < 2) || (q_len > pid_hist);

    for (int32_t j = 0; j < q_len; ++j) {
        const int32_t r = row0 + j;
        const int32_t flg = on[r];
        if (flg & 0x10) { I_prev = 0.0f; e_prev = 0.0f; }
        const int32_t ph = flg & 0xF;
        float* cell = row_gates + (long)r * rgrow + g;
        const float e_t = *cell;
        if (ph < 2 || ph > 4 || e_t < 0.0f) {
            *cell = 0.0f;
            if (!is_prefill_chunk && j < pid_hist) {
                hist[(long)j * 2 + 0] = I_prev;
                hist[(long)j * 2 + 1] = e_prev;
            }
            continue;
        }
        const float u_t = kp * e_t + ki * I_prev + kd * (e_t - e_prev);
        const float I_next = fminf(fmaxf(gamma * I_prev + e_t, 0.0f), i_max);
        const float alpha = fminf(fmaxf(u_t, 0.0f), 1.0f) * gscale;
        *cell = alpha;
        I_prev = I_next;
        e_prev = e_t;
        if (!is_prefill_chunk && j < pid_hist) {
            hist[(long)j * 2 + 0] = I_next;
            hist[(long)j * 2 + 1] = e_t;
        }
    }
    if (is_prefill_chunk) {
        hist[0] = I_prev;
        hist[1] = e_prev;
    }
}

/* ============================================================== hc_token_gate_add
 *
 * CAST v2/v3 multi-gate steering: early-exits without touching `h` or `v` when
 * all masked row_gates[r, 0..K-1] are 0.0f. Supports additive (mode=0), norm_preserving (mode=1),
 * and clamped_norm_preserving (mode=2) with Wave32 single-pass register caching (n <= 4096)
 * and 2-pass fallback (n > 4096). */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_add_kernel(unsigned short* __restrict__ h,
                              const float* __restrict__ v,
                              const float* __restrict__ row_gates,
                              const float* __restrict__ gsteer,
                              long rows, long n, int hc, long hrow,
                              int n_gates, long rgrow, float scale,
                              int gate_mask) {
    const long r = (long)blockIdx.y;
    if (r >= rows) return;
    const float* rg = row_gates + r * rgrow;
    float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
    bool any = false;
    bool any_np = false;
    #pragma unroll
    for (int g = 0; g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
        float ag = 0.0f;
        if (g < n_gates && ((gate_mask >> g) & 1) != 0) {
            const float active = gsteer ? gsteer[(long)g * 4 + 0] : 1.0f;
            if (active != 0.0f) ag = rg[g];
        }
        alpha[g] = ag;
        if (ag != 0.0f) {
            any = true;
            if (gsteer && (int)gsteer[(long)g * 4 + 1] != 0) any_np = true;
        }
    }
    if (!any) return;

    const long s = (long)blockIdx.x;
    unsigned short* hp = h + r * hrow + s * n;

    if (!any_np) {
        for (long i = threadIdx.x; i < n; i += kThreads) {
            float delta = 0.0f;
            #pragma unroll
            for (int g = 0; g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
                if (g < n_gates && alpha[g] != 0.0f)
                    delta += alpha[g] * v[((long)g * hc + s) * n + i];
            }
            hp[i] = f2bf(bf2f(hp[i]) + scale * delta);
        }
        return;
    }

    constexpr int kMaxReg = 16;
    __shared__ float s_red[3 * kWaves];

    if (n <= (long)kMaxReg * kThreads) {
        float h_reg[kMaxReg];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const long i = threadIdx.x + (long)k * kThreads;
            float hv = (i < n) ? bf2f(hp[i]) : 0.0f;
            h_reg[k] = hv;
            ss += hv * hv;
        }
        const float wss = halo_wave_sum(ss);
        if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = wss;
        __syncthreads();
        __shared__ float s_ss_tot;
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < kWaves; ++w) tot += s_red[w];
            s_ss_tot = tot;
        }
        __syncthreads();
        if (s_ss_tot <= 1e-24f) return;

        bool modified = false;
        for (int g = 0; g < n_gates; ++g) {
            const float frac = scale * alpha[g];
            if (fabsf(frac) <= 1e-12f) continue;
            const float* vg = v + ((long)g * hc + s) * n;
            const int mode = gsteer ? (int)gsteer[(long)g * 4 + 1] : 0;
            if (mode == 0) {
                #pragma unroll
                for (int k = 0; k < kMaxReg; ++k) {
                    const long i = threadIdx.x + (long)k * kThreads;
                    if (i < n) h_reg[k] += frac * vg[i];
                }
                modified = true;
                continue;
            }
            float cur_ss = 0.0f, hv_dot = 0.0f, vv = 0.0f;
            #pragma unroll
            for (int k = 0; k < kMaxReg; ++k) {
                const long i = threadIdx.x + (long)k * kThreads;
                const float hv = h_reg[k];
                const float vi = (i < n) ? vg[i] : 0.0f;
                cur_ss += hv * hv;
                hv_dot += hv * vi;
                vv     += vi * vi;
            }
            const float w0 = halo_wave_sum(cur_ss);
            const float w1 = halo_wave_sum(hv_dot);
            const float w2 = halo_wave_sum(vv);
            if ((threadIdx.x % kWave) == 0) {
                const int wid = threadIdx.x / kWave;
                s_red[wid]              = w0;
                s_red[kWaves + wid]     = w1;
                s_red[2 * kWaves + wid] = w2;
            }
            __syncthreads();
            __shared__ float s_a, s_b, s_t_ss, s_step_frac;
            __shared__ int s_skip, s_recompute;
            if (threadIdx.x == 0) {
                float t_ss = 0.0f, t_hv = 0.0f, t_vv = 0.0f;
                for (int w = 0; w < kWaves; ++w) {
                    t_ss += s_red[w];
                    t_hv += s_red[kWaves + w];
                    t_vv += s_red[2 * kWaves + w];
                }
                s_skip = 1;
                s_recompute = 0;
                if (t_ss > 1e-24f && t_vv > 1e-24f) {
                    const float ss_d = frac * frac * t_vv;
                    const float dot_hd = frac * t_hv;
                    if (ss_d > 1e-24f) {
                        float step_frac = 1.0f;
                        if (mode == 2) {
                            const float h_norm = sqrtf(t_ss);
                            const float L_d = sqrtf(ss_d);
                            const float p = dot_hd / L_d;
                            const float target = gsteer[(long)g * 4 + 2];
                            const bool is_cos  = gsteer[(long)g * 4 + 3] != 0.0f;
                            const float t_star = is_cos ? (target * h_norm) : target;
                            step_frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
                        }
                        if (step_frac > 1e-12f) {
                            const float new_ss = t_ss + 2.0f * step_frac * dot_hd + step_frac * step_frac * ss_d;
                            if (new_ss <= 1e-4f * fmaxf(t_ss, step_frac * step_frac * ss_d)) {
                                s_t_ss = t_ss;
                                s_step_frac = step_frac;
                                s_recompute = 1;
                            } else if (new_ss > 1e-24f) {
                                s_a = sqrtf(t_ss) * rsqrtf(new_ss);
                                s_b = s_a * step_frac * frac;
                                s_skip = 0;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (s_recompute) {
                float ss_u = 0.0f;
                const float sf = s_step_frac * frac;
                #pragma unroll
                for (int k = 0; k < kMaxReg; ++k) {
                    const long i = threadIdx.x + (long)k * kThreads;
                    const float u = (i < n) ? (h_reg[k] + sf * vg[i]) : 0.0f;
                    ss_u += u * u;
                }
                const float wu = halo_wave_sum(ss_u);
                if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = wu;
                __syncthreads();
                if (threadIdx.x == 0) {
                    float u_tot = 0.0f;
                    for (int w = 0; w < kWaves; ++w) u_tot += s_red[w];
                    if (u_tot > 1e-24f) {
                        s_a = sqrtf(s_t_ss) * rsqrtf(u_tot);
                        s_b = s_a * sf;
                        s_skip = 0;
                    }
                }
                __syncthreads();
            }
            if (!s_skip) {
                const float ca = s_a, cb = s_b;
                #pragma unroll
                for (int k = 0; k < kMaxReg; ++k) {
                    const long i = threadIdx.x + (long)k * kThreads;
                    if (i < n) h_reg[k] = ca * h_reg[k] + cb * vg[i];
                }
                modified = true;
            }
        }
        if (modified) {
            #pragma unroll
            for (int k = 0; k < kMaxReg; ++k) {
                const long i = threadIdx.x + (long)k * kThreads;
                if (i < n) hp[i] = f2bf(h_reg[k]);
            }
        }
    } else {
        /* Clean 2-pass fallback for n > 4096. */
        for (int g = 0; g < n_gates; ++g) {
            const float frac = scale * alpha[g];
            if (fabsf(frac) <= 1e-12f) continue;
            const float* vg = v + ((long)g * hc + s) * n;
            const int mode = gsteer ? (int)gsteer[(long)g * 4 + 1] : 0;
            if (mode == 0) {
                for (long i = threadIdx.x; i < n; i += kThreads)
                    hp[i] = f2bf(bf2f(hp[i]) + frac * vg[i]);
                __syncthreads();
                continue;
            }
            float cur_ss = 0.0f, hv_dot = 0.0f, vv = 0.0f;
            for (long i = threadIdx.x; i < n; i += kThreads) {
                const float hv = bf2f(hp[i]);
                const float vi = vg[i];
                cur_ss += hv * hv;
                hv_dot += hv * vi;
                vv     += vi * vi;
            }
            const float w0 = halo_wave_sum(cur_ss);
            const float w1 = halo_wave_sum(hv_dot);
            const float w2 = halo_wave_sum(vv);
            if ((threadIdx.x % kWave) == 0) {
                const int wid = threadIdx.x / kWave;
                s_red[wid]              = w0;
                s_red[kWaves + wid]     = w1;
                s_red[2 * kWaves + wid] = w2;
            }
            __syncthreads();
            __shared__ float s_a, s_b, s_t_ss, s_step_frac;
            __shared__ int s_skip, s_recompute;
            if (threadIdx.x == 0) {
                float t_ss = 0.0f, t_hv = 0.0f, t_vv = 0.0f;
                for (int w = 0; w < kWaves; ++w) {
                    t_ss += s_red[w];
                    t_hv += s_red[kWaves + w];
                    t_vv += s_red[2 * kWaves + w];
                }
                s_skip = 1;
                s_recompute = 0;
                if (t_ss > 1e-24f && t_vv > 1e-24f) {
                    const float ss_d = frac * frac * t_vv;
                    const float dot_hd = frac * t_hv;
                    if (ss_d > 1e-24f) {
                        float step_frac = 1.0f;
                        if (mode == 2) {
                            const float h_norm = sqrtf(t_ss);
                            const float L_d = sqrtf(ss_d);
                            const float p = dot_hd / L_d;
                            const float target = gsteer[(long)g * 4 + 2];
                            const bool is_cos  = gsteer[(long)g * 4 + 3] != 0.0f;
                            const float t_star = is_cos ? (target * h_norm) : target;
                            step_frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
                        }
                        if (step_frac > 1e-12f) {
                            const float new_ss = t_ss + 2.0f * step_frac * dot_hd + step_frac * step_frac * ss_d;
                            if (new_ss <= 1e-4f * fmaxf(t_ss, step_frac * step_frac * ss_d)) {
                                s_t_ss = t_ss;
                                s_step_frac = step_frac;
                                s_recompute = 1;
                            } else if (new_ss > 1e-24f) {
                                s_a = sqrtf(t_ss) * rsqrtf(new_ss);
                                s_b = s_a * step_frac * frac;
                                s_skip = 0;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (s_recompute) {
                float ss_u = 0.0f;
                const float sf = s_step_frac * frac;
                for (long i = threadIdx.x; i < n; i += kThreads) {
                    const float u = bf2f(hp[i]) + sf * vg[i];
                    ss_u += u * u;
                }
                const float wu = halo_wave_sum(ss_u);
                if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = wu;
                __syncthreads();
                if (threadIdx.x == 0) {
                    float u_tot = 0.0f;
                    for (int w = 0; w < kWaves; ++w) u_tot += s_red[w];
                    if (u_tot > 1e-24f) {
                        s_a = sqrtf(s_t_ss) * rsqrtf(u_tot);
                        s_b = s_a * sf;
                        s_skip = 0;
                    }
                }
                __syncthreads();
            }
            if (!s_skip) {
                const float ca = s_a, cb = s_b;
                for (long i = threadIdx.x; i < n; i += kThreads)
                    hp[i] = f2bf(ca * bf2f(hp[i]) + cb * vg[i]);
            }
            __syncthreads();
        }
    }
}

/* A wave's dot product of the LDS vector with a contiguous bf16 row, using 512-byte loads but

/* hc_read, its scratch sizing and mtp_enter are the rest of libr4d's r4d_hc_bf16.hip:
 * the split-K down product, the tiled up product, the fused mix/quantise finisher and the
 * fp8 trunk (kHcReadAStaticLds' 64 KiB LDS budget is a gfx12 figure). They are not ported
 * yet, so their entries (and mtp_enter's) stay in halo_stubs.cpp. */

}  // namespace

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H };
enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };


static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow) {
    *n  = halo_geti_or(a, "n", 0);
    *hc = halo_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc <= 1 || *hc > kHcMax) return HALO_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = halo_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return HALO_NO(RAD_E_STRIDE);
    return RAD_OK;
}

extern "C" int halo_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = halo_opt(a, HCE_X);
    const RadTensor* h = halo_opt(a, HCE_H);
    if (!x || !h) return HALO_NO(RAD_E_INVAL);
    HALO_DT(x, RAD_BF16); HALO_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long xrows = 0;
    const long long xrow = halo_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return HALO_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_enter_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)s, (const unsigned short*)x->data, (unsigned short*)h->data,
                       (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow);
    return (int)hipGetLastError();
}

extern "C" int halo_rad_hc_write(const RadArgs* a, RadStream stream) {
    const RadTensor* y   = halo_opt(a, HCW_Y);
    const RadTensor* inj = halo_opt(a, HCW_INJ);
    const RadTensor* h   = halo_opt(a, HCW_H);
    if (!y || !inj || !h) return HALO_NO(RAD_E_INVAL);
    HALO_DT(y, RAD_BF16); HALO_DT(inj, RAD_BF16); HALO_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long yrows = 0, irows = 0;
    const long long yrow = halo_rows_pitch(y, n, &yrows);
    const long long irow = halo_rows_pitch(inj, hc, &irows);
    if (yrow < 0 || irow < 0 || yrows < rows || irows < rows) return HALO_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    /* The chained form (halo_chain.h) where the row resolved with `chain`. */
#define HALO_HCW(CH)                                                                              \
    HALO_EMIT(stream, hc_write_kernel<CH>, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,       \
              (const unsigned short*)y->data, (const unsigned short*)inj->data,                   \
              (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)yrow, (long)irow,      \
              (long)hrow)
    const int erc = halo_geti_or(a, "chain", 0) != 0 && rows <= 64 ? HALO_HCW(r4dchain)
                                                                  : HALO_HCW(HaloUnchained);
#undef HALO_HCW
    return erc;
}

enum { HCP_H = 0, HCP_V, HCP_ON };

/* The control vector's projection. `v` is one layer's unit direction, [n], used for EVERY stream
 * (the dot is per stream against the same direction): a [hc, n] table is refused UNLESS the op
 * declares `vsep` = n, which is the per-stream layout and is then required, so neither layout can be
 * read as the other by accident. */
extern "C" int halo_rad_hc_project(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = halo_opt(a, HCP_H);
    const RadTensor* v  = halo_opt(a, HCP_V);
    const RadTensor* on = halo_opt(a, HCP_ON);
    if (!h || !v || !on) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(v, RAD_F32); HALO_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const long long vsep = halo_geti_or(a, "vsep", 0);
    if (vsep != 0 && vsep != n) return HALO_NO(RAD_E_INVAL);
    long long vrows = 0, onrows = 0;
    if (halo_rows_pitch(v, n, &vrows) < 0) return HALO_NO(RAD_E_STRIDE);
    if (vrows != (vsep != 0 ? hc : 1)) return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return HALO_NO(RAD_E_STRIDE);

    return HALO_EMIT(stream, hc_project_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long)rows, (long)n, (long)hrow,
                    (float)halo_getf(a, "scale", 1.0), (long)vsep);
}

/* Additive control vector: h[s] += scale * v_s where on[r] != 0. Same operands and vsep contract
 * as halo_rad_hc_project. */
extern "C" int halo_rad_hc_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = halo_opt(a, HCP_H);
    const RadTensor* v  = halo_opt(a, HCP_V);
    const RadTensor* on = halo_opt(a, HCP_ON);
    if (!h || !v || !on) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(v, RAD_F32); HALO_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const long long vsep = halo_geti_or(a, "vsep", 0);
    if (vsep != 0 && vsep != n) return HALO_NO(RAD_E_INVAL);
    long long vrows = 0, onrows = 0;
    if (halo_rows_pitch(v, n, &vrows) < 0) return HALO_NO(RAD_E_STRIDE);
    if (vrows != (vsep != 0 ? hc : 1)) return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return HALO_NO(RAD_E_STRIDE);

    return HALO_EMIT(stream, hc_add_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long)rows, (long)n, (long)hrow,
                    (float)halo_getf(a, "scale", 1.0), (long)vsep);
}

extern "C" int halo_rad_hc_token_gate_eval(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = halo_opt(a, 0);
    const RadTensor* gtbl      = halo_opt(a, 1);
    const RadTensor* gcfg      = halo_opt(a, 2);
    const RadTensor* on        = halo_opt(a, 3);
    const RadTensor* row_gates = halo_opt(a, 4);
    if (!h || !gtbl || !gcfg || !on || !row_gates) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(gtbl, RAD_F32); HALO_DT(gcfg, RAD_F32);
    HALO_DT(on, RAD_I32); HALO_DT(row_gates, RAD_F32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const int n_gates = (int)halo_geti_or(a, "n_gates", 0);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return HALO_NO(RAD_E_INVAL);
    long long tblelems = 0, cfgrows = 0, onrows = 0, rgrows = 0;
    if (halo_rows_pitch(gtbl, 1, &tblelems) < 0 || tblelems < 2LL * n_gates * hc * n)
        return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(gcfg, 5, &cfgrows) < 0 || cfgrows < n_gates)
        return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(on, 1, &onrows) < 0 || onrows < rows)
        return HALO_NO(RAD_E_STRIDE);
    const long long rgrow = halo_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return HALO_NO(RAD_E_STRIDE);
    const int eval_mask = (int)halo_geti_or(a, "eval_mask", -1);
    const int raw_mode  = (int)halo_geti_or(a, "raw_mode", 0);

    return HALO_EMIT(stream, hc_token_gate_eval_kernel, dim3((unsigned)n_gates, (unsigned)rows),
                    dim3(kThreads), 0, (const unsigned short*)h->data, (const float*)gtbl->data,
                    (const float*)gcfg->data, (const int32_t*)on->data, (float*)row_gates->data,
                    (long)rows, (long)n, (int)hc, (long)hrow, n_gates, (long)rgrow,
                    eval_mask, raw_mode);
}

extern "C" int halo_rad_hc_token_gate_pid(const RadArgs* a, RadStream stream) {
    const RadTensor* row_gates    = halo_opt(a, 0);
    const RadTensor* pid_cfg      = halo_opt(a, 1);
    const RadTensor* gcfg         = halo_opt(a, 2);
    const RadTensor* on           = halo_opt(a, 3);
    const RadTensor* cu           = halo_opt(a, 4);
    const RadTensor* num_accepted = halo_opt(a, 5);
    const RadTensor* pid_state    = halo_opt(a, 6);
    if (!row_gates || !pid_cfg || !gcfg || !on || !cu || !pid_state)
        return HALO_NO(RAD_E_INVAL);
    HALO_DT(row_gates, RAD_F32); HALO_DT(pid_cfg, RAD_F32); HALO_DT(gcfg, RAD_F32);
    HALO_DT(on, RAD_I32); HALO_DT(cu, RAD_I32); HALO_DT(pid_state, RAD_F32);
    if (num_accepted) HALO_DT(num_accepted, RAD_I32);
    const int n_gates   = (int)halo_geti_or(a, "n_gates", 0);
    const int max_slots = (int)halo_geti_or(a, "max_slots", 0);
    const int pid_hist  = (int)halo_geti_or(a, "pid_hist", RAD_CONTROL_VECTOR_PID_HIST);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return HALO_NO(RAD_E_INVAL);
    if (max_slots < 1 || pid_hist < 1) return HALO_NO(RAD_E_INVAL);
    long long rgrows = 0, psrows = 0, pcrows = 0, gcrows = 0, onrows = 0, curows = 0, narows = 0;
    const long long rgrow = halo_rows_pitch(row_gates, n_gates, &rgrows);
    const long long psrow = halo_rows_pitch(pid_state, (long long)n_gates * pid_hist * 2, &psrows);
    if (rgrow < 0 || rgrows < 1) return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(cu, 1, &curows) < 0 || curows < 2) return HALO_NO(RAD_E_STRIDE);
    const long long rows  = rgrows;
    const long long n_seq = curows - 1;
    if (psrow < 0 || psrows < max_slots) return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(pid_cfg, 5, &pcrows) < 0 || pcrows < n_gates) return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(gcfg, 5, &gcrows) < 0 || gcrows < n_gates) return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return HALO_NO(RAD_E_STRIDE);
    if (num_accepted && (halo_rows_pitch(num_accepted, 1, &narows) < 0 || narows < n_seq))
        return HALO_NO(RAD_E_STRIDE);
    const int eval_mask = (int)halo_geti_or(a, "eval_mask", -1);

    return HALO_EMIT(stream, hc_token_gate_pid_kernel, dim3((unsigned)n_seq, (unsigned)n_gates), dim3(1), 0,
                     (float*)row_gates->data, (const float*)pid_cfg->data, (const float*)gcfg->data,
                     (const int32_t*)on->data, (const int32_t*)cu->data,
                     num_accepted ? (const int32_t*)num_accepted->data : nullptr,
                     (float*)pid_state->data, (long)rows, n_gates, max_slots,
                     pid_hist, (long)rgrow, (long)psrow, eval_mask);
}

extern "C" int halo_rad_hc_token_gate_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = halo_opt(a, 0);
    const RadTensor* v         = halo_opt(a, 1);
    const RadTensor* row_gates = halo_opt(a, 2);
    const RadTensor* gsteer    = halo_opt(a, 3);
    if (!h || !v || !row_gates) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(v, RAD_F32); HALO_DT(row_gates, RAD_F32);
    if (gsteer) HALO_DT(gsteer, RAD_F32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const int n_gates = (int)halo_geti_or(a, "n_gates", 0);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return HALO_NO(RAD_E_INVAL);
    long long vrows = 0, rgrows = 0;
    if (halo_rows_pitch(v, n, &vrows) < 0 || vrows < (long long)n_gates * hc)
        return HALO_NO(RAD_E_STRIDE);
    const long long rgrow = halo_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return HALO_NO(RAD_E_STRIDE);
    if (gsteer) {
        long long gsrows = 0;
        if (halo_rows_pitch(gsteer, 4, &gsrows) < 0 || gsrows < n_gates)
            return HALO_NO(RAD_E_STRIDE);
    }
    const int gate_mask = (int)halo_geti_or(a, "gate_mask", -1);

    return HALO_EMIT(stream, hc_token_gate_add_kernel, dim3((unsigned)hc, (unsigned)rows),
                    dim3(kThreads), 0, (unsigned short*)h->data, (const float*)v->data,
                    (const float*)row_gates->data, gsteer ? (const float*)gsteer->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_gates, (long)rgrow, (float)halo_getf(a, "scale", 1.0), gate_mask);
}
