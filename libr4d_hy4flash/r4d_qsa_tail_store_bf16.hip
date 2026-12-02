// The QSA indexer's tail: raw index keys of tokens that have not yet completed a block (a block key
// needs all `ratio` raw keys, and at decode most of them come from earlier steps).
//
// The tail is a per-layer linear KV state owned by the sequence (allocated zeroed, kept for the
// sequence's life, checkpointed with the linear state), not a plane indexed by the step-local batch
// row (arch/common/rad_qsa.h's Wire). `state` is one layer's cache, [slots, 1, ring, n]; `sidx`
// names the sequence's slot; position p lands at row p % ring.
//
// The ring is ratio + n_spec, not ratio: the next step restarts at the first rejected position, so
// a step may still owe positions back to p0 - ratio + 1 while writing up to p0 + n_spec. With that
// ring length a row is only overwritten by a position past any step that could still need it.
//
// A token's sequence comes from cu_seqlens (slot_mapping is a flat KV slot and does not identify
// the sequence); a linear scan suffices for a handful of sequences.
//
// Only the last `ring` tokens of a sequence's chunk write: positions p and p + ring share a row, so
// writing all of a prefill chunk would race. The last `ring` positions hit distinct rows, giving
// what a token-by-token loop would leave; older tokens' blocks are built from the chunk itself.
//
// Returns a RAD status rather than throwing, for the reason given in r4d_gemm_fp8a8.hip.

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_emit.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

#define QSA_TAIL_STORE_PARAMS                                                                   \
    const uint16_t* __restrict__ k, const int32_t* __restrict__ pos,                            \
    const int32_t* __restrict__ cu, const int32_t* __restrict__ sidx,                           \
    uint16_t* __restrict__ state, int T, int n, int ring, int seqs, int slots, int k_ld,        \
    int s_slot, int s_row, int sidx_ld

/* The step metadata the body reads before it touches a key: which sequence the token is in, its
 * tail slot and the row it lands on. All of it is uploaded by the host (`pos`, `cu`, `sidx` are
 * input operands, and no op of a pass writes an input), so a chained launch reads it in front of
 * its wait, which then hides the scan's dependent round trips (K-29). The body reads nothing here
 * itself, so both forms copy the same rows. */
struct QsaTailMeta {
    size_t dst;   /* the row this token's key copies to; `on` says whether it copies at all */
    bool on;
};

__device__ __forceinline__ QsaTailMeta qsa_tail_store_meta(QSA_TAIL_STORE_PARAMS) {

    QsaTailMeta m = { 0, false };
    const int t = (int)blockIdx.x;
    if (t >= T) return m;

    /* This token's sequence, by a linear scan in every thread (cheaper than LDS plus a barrier). */
    int s = -1;
    for (int i = 0; i < seqs; ++i)
        if (t >= cu[i] && t < cu[i + 1]) { s = i; break; }
    if (s < 0) return m;

    /* Only the last `ring` tokens of this sequence's chunk -- see the header. */
    if (t < cu[s + 1] - ring) return m;

    /* Column 0 is the committed slot; -1 marks a sequence with no state. A slot past the
     * state plane's would write past its allocation. */
    const int si = sidx[(size_t)s * sidx_ld];
    if (si < 0 || si >= slots) return m;

    const int p = pos[t];
    if (p < 0) return m;
    const int row = p % ring;
    m.dst = (size_t)si * s_slot + (size_t)row * s_row;
    m.on = true;
    return m;
}

__device__ __forceinline__ void qsa_tail_store_body(QSA_TAIL_STORE_PARAMS, const QsaTailMeta& m) {

    if (!m.on) return;
    const size_t src = (size_t)blockIdx.x * k_ld;
    for (int d = (int)threadIdx.x; d < n; d += kThreads) state[m.dst + d] = k[src + d];
}

/* The kernel around the body, whose blocks and threads return where their work ends: CH `r4dchain`
 * is the chained form (r4d_chain.h). */
template <class CH>
__global__ __launch_bounds__(kThreads)
void qsa_tail_store_kernel(QSA_TAIL_STORE_PARAMS) {
    /* K-29: the step's metadata in front of the wait, which then hides its round trips (see
     * QsaTailMeta). */
    const QsaTailMeta m = qsa_tail_store_meta(k, pos, cu, sidx, state, T, n, ring, seqs, slots, k_ld,
                                              s_slot, s_row, sidx_ld);
    if (CH::on) r4d_chain_wait();
    qsa_tail_store_body(k, pos, cu, sidx, state, T, n, ring, seqs, slots, k_ld, s_slot, s_row,
                        sidx_ld, m);
    if (CH::on) r4d_chain_done();
}
#undef QSA_TAIL_STORE_PARAMS

}  // namespace

//   k      [T][n]                bf16, `k_ld` elements a row (0 = n)
//   pos    [T]                   i32, each token's position in its sequence
//   cu     [seqs + 1]            i32, cu_seqlens
//   sidx   [seqs][sidx_ld]       i32, the tail group's state row; column 0 is the committed slot
//   state  [slots][ring][n]      bf16, this layer's tail cache; written only, untargeted rows
//                                keep their contents
static int r4d_qsa_tail_store_bf16_emit(long k, long pos, long cu, long sidx, long state, int T,
                                       int n, int ring, int seqs, int slots, int k_ld, int s_slot,
                                       int s_row, int sidx_ld, RadStream stream,
                                       bool chain) {
    if (!k || !pos || !cu || !sidx || !state) return R4D_NO(RAD_E_INVAL);
    if (T <= 0 || n <= 0 || ring <= 0 || seqs <= 0 || slots <= 0) return R4D_NO(RAD_E_SHAPE);
    if (!k_ld) k_ld = n;
    if (!s_row) s_row = n;
    if (!sidx_ld) sidx_ld = 1;
    /* Each form named at its own launch: a test reads the kernel a launch site names. */
#define R4D_QTAIL(CH_)                                                                          \
    R4D_EMIT(stream, qsa_tail_store_kernel<CH_>, dim3((unsigned)T), dim3(kThreads), 0,          \
             (const uint16_t*)k, (const int32_t*)pos, (const int32_t*)cu, (const int32_t*)sidx, \
             (uint16_t*)state, T, n, ring, seqs, slots, k_ld, s_slot, s_row, sidx_ld)
    const int rc = chain ? R4D_QTAIL(r4dchain) : R4D_QTAIL(R4dUnchained);
#undef R4D_QTAIL
    return rc;
}

// ============================================================== the plugin ABI entry point

enum { QT_K = 0, QT_POS = 1, QT_CU = 2, QT_STATE = 3, QT_SIDX = 4 };

extern "C" int r4d_rad_qsa_tail_store(const RadArgs* a, RadStream stream) {
    const RadTensor* k  = r4d_opt(a, QT_K);
    const RadTensor* po = r4d_opt(a, QT_POS);
    const RadTensor* cu = r4d_opt(a, QT_CU);
    const RadTensor* st = r4d_opt(a, QT_STATE);
    const RadTensor* sx = r4d_opt(a, QT_SIDX);
    if (!k || !po || !cu || !st || !sx) return R4D_NO(RAD_E_INVAL);
    if (k->dtype != RAD_BF16 || st->dtype != RAD_BF16 || po->dtype != RAD_I32 ||
        cu->dtype != RAD_I32 || sx->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    if (k->rank != 2) return R4D_NO(RAD_E_SHAPE);
    /* The state arrives as the group declared it: [slots, heads, ring, n], heads 1
     * (core/engine_bringup.cpp). */
    if (st->rank != 4 || st->shape[0] < 1 || st->shape[1] != 1) return R4D_NO(RAD_E_SHAPE);
    if (st->stride[3] != 1) return R4D_NO(RAD_E_STRIDE);
    const long long n     = r4d_geti_or(a, "n", 0);
    const long long ratio = r4d_geti_or(a, "ratio", 0);
    const long long ring  = r4d_geti_or(a, "ring", 0);
    if (n <= 0 || ratio <= 0 || ring < ratio) return R4D_NO(RAD_E_INVAL);
    const long long T = k->shape[0];
    if (T < 1 || k->shape[1] != n) return R4D_NO(RAD_E_SHAPE);
    if (st->shape[2] < ring || st->shape[3] != n) return R4D_NO(RAD_E_SHAPE);
    long long st_s0_min = 0;
    if (st->stride[2] < n || !r4d_mul_ok(st->shape[2], st->stride[2], &st_s0_min) ||
        st->stride[0] < st_s0_min)
        return R4D_NO(RAD_E_STRIDE);
    /* The sequence count comes from cu_seqlens, not the state's slot count (the declared
     * max_seqs). */
    if (cu->rank != 1 || cu->shape[0] < 2 || !r4d_contig(cu) || !r4d_contig(po))
        return R4D_NO(RAD_E_SHAPE);
    const long long seqs = r4d_numel(cu) - 1;
    if (seqs < 1 || r4d_numel(po) < T) return R4D_NO(RAD_E_SHAPE);
    long long sxp = 1;
    if (sx->rank >= 2) {
        if (sx->shape[0] < seqs) return R4D_NO(RAD_E_SHAPE);
        sxp = r4d_row_pitch(sx);
        if (sxp < sx->shape[1]) return R4D_NO(RAD_E_STRIDE);
    } else if (sx->rank == 1) {
        if (sx->shape[0] < seqs) return R4D_NO(RAD_E_SHAPE);
        if (!r4d_contig(sx)) return R4D_NO(RAD_E_STRIDE);
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    const long long kp = r4d_row_pitch(k);
    if (kp < n) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_i32_ok(T) || !r4d_i32_ok(n) || !r4d_i32_ok(ring) || !r4d_i32_ok(seqs) ||
        !r4d_i32_ok(st->shape[0]) || !r4d_i32_ok(kp) || !r4d_i32_ok(st->stride[0]) ||
        !r4d_i32_ok(st->stride[2]) || !r4d_i32_ok(sxp))
        return R4D_NO(RAD_E_SHAPE);
    return r4d_qsa_tail_store_bf16_emit(r4d_addr(k), r4d_addr(po), r4d_addr(cu), r4d_addr(sx),
                                        r4d_addr(st), (int)T, (int)n, (int)ring, (int)seqs,
                                        (int)st->shape[0], (int)kp, (int)st->stride[0],
                                        (int)st->stride[2], (int)sxp, stream,
                                        r4d_geti_or(a, "chain", 0) != 0);
}

