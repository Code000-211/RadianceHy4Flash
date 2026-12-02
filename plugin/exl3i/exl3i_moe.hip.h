// exl3i_moe.hip.h -- the routed-expert GEMMs (moe_exl3_gate_up, moe_exl3_down; include/exl3i_moe_abi.h) over exl3i
// experts on gfx1201's f16 matrix cores, with the trellis decode a template parameter R, a rate policy
// (exl3i_rate.hip.h) -- THE CODEBOOK HOOK: nothing in this file knows a codebook. Included by a codebook's translation
// unit (exl3i_moe_mad.hip), which instantiates it and exports the launch.
//
// LINEAGE. radiance-exl3's exl3r4d MoE library (Dylan Johnston, Apache-2.0; skeleton tcclaviger's libr4d fork), as this
// fork carried it until 9ddc84aa cut it to the dense linear, and as mikoskinen/r9700-exact-serving and
// Dad_Vibes/radiance-ds4.1-vibes (exl3/kernels/exl3r4d) continued it. Kept, function for function, through the device
// code that survived the cut (exl3r4d_common.hip.h): rotate128, the transposed wmma(weight, activation) with decode in
// registers, the 128-point output rotation (had16_lane, had_tiles), EPI 1 (h = f16(silu(gate) * up), and its h_rot
// rotation by down's suh), EPI 2 (bf16 y), WTAB addressing (planes_of: a pointer an expert a plane, two parity
// classes), a workgroup owning one expert's run. moe_pass below is that library's moe_pass in the form the dense
// linear's nt_pass kept (buffer loads, PF stages, MT tiles a workgroup).
//
// WHAT IS DIFFERENT FROM THAT LIBRARY:
//   * the weight is the exl3i record at any rate (R), not an integer-K uK plane with K a template int and three
//     codebooks; the mad-only shortcuts of the dense decode form (DQ: grid indices into the WMMA) are NOT used here,
//     so a codebook is exactly R::decode;
//   * UNITS in prefill, IN-KERNEL unit discovery in decode: in prefill (MT > 1), a small kernel (exl3i_moe_units_kernel)
//     turns expert_offset into a table of units (expert, row range of at most rw rows) once a launch and zeroes the
//     rows no expert owns; in decode (MT == 1, rw == 16), exl3i_moe_units_prep_go skips both the units and prep
//     dispatches, every GEMM workgroup finds its unit directly from expert_offset via moe_find_unit, and idle blocks
//     (u >= nu) zero unowned rows via moe_zero_unowned (one dispatch per op, no cross-launch state);
//   * two forms only: DECODE (a pass of <= 16 tokens: one 16-row tile a workgroup, the workgroup discovers its unit,
//     rotates its own rows into the shared region, and zeroes unowned rows in idle blocks -- 1 dispatch per op) and
//     PREFILL (EXL3I_MOE_MT tiles a workgroup, units built once and rows rotated once by exl3i_moe_prep_kernel). Not
//     ported: the fused gate_up_down, prep_gu / a_rot, the _mod4 (four-class) builds, the staged / stream K loops,
//     the persistent (WGB / WGQ / PDN) launches, SwiGLU limit, classes of different width.
//
// THE ARITHMETIC of a row is the dense linear's (exl3i_nt.hip.h nt_pass): the same rotate128, the same decode, one
// WMMA a 16 k in ascending order from zero, epilogue_block. gate_up: EPI 1 (MATS 2); down: EPI 2 with EPIC.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "exl3r4d_common.hip.h"
#include "exl3i_rate.hip.h"
#include "exl3i_moe_dev.h"
#include "exl3i_chain.hip.h"
#include "rad_w2.h"

static __device__ __forceinline__ uint32_t exl3i_w2_sys_load(const uint32_t* p) {
  return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

static __device__ __forceinline__ void exl3i_w2_reloc(const RadW2Layer* L, int e, Planes& w, float* lds,
                                                      bool count_stats, bool first_cb) {
  if (!L || e < 0 || e >= RAD_W2_MAX_EXPERT) return;
  const uint32_t m = (uint32_t)L->mask[e];
  if (m < RAD_W2_COPY0) return;
  const uint32_t j = m - RAD_W2_COPY0;
  if (j >= RAD_W2_MAX_COPY) return;
  const uint64_t base = L->copy[j].base, dst = L->copy[j].dst, bytes = L->copy[j].bytes;
  const uint32_t seq = L->seq;
  if (!bytes || !seq) return;
  const auto in_slot = [&](const void* ptr) -> bool {
    const uint64_t u = (uint64_t)ptr;
    return ptr != nullptr && u >= base && (u - base) < bytes;
  };
  if (!in_slot(w.codes) && !in_slot(w.suh) && !in_slot(w.suh1) && !in_slot(w.svh) && !in_slot(w.dn_suh)) {
    if (count_stats && first_cb && threadIdx.x == 0 && L->stats) atomicAdd(&L->stats->late, 1u);
    return;
  }
  uint32_t* s_done = (uint32_t*)lds;
  if (threadIdx.x == 0) s_done[0] = exl3i_w2_sys_load(L->done);
  lds_barrier();
  const uint32_t d = __builtin_amdgcn_readfirstlane(s_done[0]);
  lds_barrier();
  const bool landed = ((d >> RAD_W2_DONE_BITS) == (seq & (0xffffffffu >> RAD_W2_DONE_BITS))) &&
                      ((d & ((1u << RAD_W2_DONE_BITS) - 1u)) > j);
  if (!landed) {
    if (count_stats && first_cb && threadIdx.x == 0 && L->stats) atomicAdd(&L->stats->late, 1u);
    return;
  }
  const auto reloc = [&](const void* ptr) -> const void* {
    const uint64_t u = (uint64_t)ptr;
    return (ptr != nullptr && u >= base && (u - base) < bytes) ? (const void*)(dst + (u - base)) : ptr;
  };
  w.codes  = (const unsigned*)reloc(w.codes);
  w.suh    = (const _Float16*)reloc(w.suh);
  w.suh1   = (const _Float16*)reloc(w.suh1);
  w.svh    = (const _Float16*)reloc(w.svh);
  w.dn_suh = (const _Float16*)reloc(w.dn_suh);
  if (count_stats && first_cb && threadIdx.x == 0 && L->stats) {
    atomicAdd(&L->stats->landed, 1u);
    const uint32_t nc = L->n_copy;
    if (nc <= RAD_W2_MAX_COPY) atomicAdd(&L->stats->landed_n[nc], 1u);
  }
}

#ifndef EXL3I_MOE_NPW     // column tiles a wave: gate_up 16 waves a workgroup (two matrices), down 4
#define EXL3I_MOE_NPW 2
#endif
#ifndef EXL3I_MOE_PF      // load stages of the K loop
#define EXL3I_MOE_PF 2
#endif

#ifdef EXL3I_MOE_SHARED_IMPL
// ----------------------------------------------------------------------------- the unit table, and the zero rows
// Workgroup 0: units from expert_offset -- each thread counts its experts' units, an LDS prefix gives its first slot,
// it writes them. Workgroups 1..: rows [8 (b - 1), 8 b) zeroed when no expert owns them (i < off[0] or i >=
// off[n_expert]); a dropped row inside a run is the GEMM epilogue's (live = false).
template <class CH = R4dUnchained>
__global__ void __launch_bounds__(256) exl3i_moe_units_kernel(Exl3iMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  const Exl3r4dGemm& p = q.q.g;
  const int tid = (int)threadIdx.x;
  const int ne = p.n_expert, rw = q.rw;
  const RadW2Layer* w2L = (const RadW2Layer*)q.w2;
  const bool w2_tail = w2L != nullptr && q.w2_tail != 0;
  if (blockIdx.x > 0) {
    if (!w2_tail) {
      const int row = ((int)blockIdx.x - 1) * 8 + tid / WAVE32, l = tid % WAVE32;
      if (row < p.T) {
        const int o0 = p.off[0], o1 = p.off[ne];
        if (row < o0 || row >= o1) {
          unsigned short* yr = (unsigned short*)p.y + (size_t)row * p.y_pitch;
          for (int c = 0; c < p.y_cols; c += 128) *(v2u*)(yr + c + 4 * l) = (v2u)(0u);
        }
      }
    }
  } else {
    const int C = (ne + 255) / 256;
    int sum = 0;
    for (int i = 0; i < C; i++) {
      const int e = tid * C + i;
      if (e < ne) {
        const int len = p.off[e + 1] - p.off[e];
        if (len > 0 && (!w2_tail || (e < RAD_W2_MAX_EXPERT && w2L->mask[e] != RAD_W2_RESIDENT)))
          sum += (len + rw - 1) / rw;
      }
    }
    const int lane = tid % WAVE32;
    const int wave = tid / WAVE32;
    int inc = sum;
#pragma unroll
    for (int off = 1; off < WAVE32; off <<= 1) {
      const int prev = __shfl_up(inc, off, WAVE32);
      if (lane >= off) inc += prev;
    }
    __shared__ int s_wave[8];
    if (lane == WAVE32 - 1) s_wave[wave] = inc;
    __syncthreads();
    int wbase = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) wbase += w < wave ? s_wave[w] : 0;
    int base = wbase + inc - sum;
    if (tid == 255) q.units[0] = min(base + sum, q.max_units);
    for (int i = 0; i < C; i++) {
      const int e = tid * C + i;
      if (e >= ne) break;
      if (w2_tail && !(e < RAD_W2_MAX_EXPERT && w2L->mask[e] != RAD_W2_RESIDENT)) continue;
      const int o = p.off[e], o1 = p.off[e + 1];
      for (int r = o; r < o1; r += rw) {
        if (base >= q.max_units) break;   // a malformed offset table: never past the scratch
        int* u = q.units + EXL3I_MOE_UNIT_HEAD + 4 * base;
        u[0] = e;
        u[1] = r;
        u[2] = min(r + rw, o1);
        u[3] = 0;
        base++;
      }
    }
  }
  if constexpr (CH::on) r4d_chain_done();
}
#endif

/* The input rotation of a unit's rows (shared by exl3i_moe_prep_kernel and decode GEMM TUs). */
template <int MATS, bool TOK_X = (MATS == 2)>
static __device__ __forceinline__ void moe_rotate(const Exl3r4dGemm& p, const Planes& w, int rc, int nrows, int wave,
                                                  int nwaves, int lane) {
  constexpr int NB = 4;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const int blocks = w.cols / 128, per_row = MATS * blocks, tasks = nrows * per_row;
  const gu8 xb = (gu8)(const unsigned char*)p.x;
  _Float16* xo = (_Float16*)p.xr;
  for (int t0 = wave; t0 < tasks; t0 += NB * nwaves) {
    int bi[NB], bm[NB], bk[NB], bt[NB];
    v2u bx[NB], bs[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int t1 = t0 + b * nwaves, tsk = t1 < tasks ? t1 : t0;
      bi[b] = tsk / per_row;
      const int rem = tsk - bi[b] * per_row;
      bm[b] = rem / blocks;
      bk[b] = rem - bm[b] * blocks;
      bt[b] = p.sorted[rc + bi[b]];
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int xrow = TOK_X ? min(bt[b] / p.top_k, p.n_tok - 1) : rc + bi[b];
      bx[b] = *(gv2)(xb + ((size_t)(bt[b] >= 0 ? xrow : 0) * p.x_pitch + bk[b] * 128 + 4 * lane) * 2);
      bs[b] = *(gv2)((gu8)(const unsigned char*)(bm[b] ? w.suh1 : w.suh) + (size_t)(bk[b] * 128 + 4 * lane) * 2);
    }
#pragma unroll
    for (int b = 0; b < NB; b++)
      if (t0 + b * nwaves < tasks) {   // wave-uniform
        const v2u o = bt[b] >= 0 ? rotate128_math(bx[b], bs[b], p.x_bf16 == 0, lane) : (v2u)(0u);
        *(v2u*)(xo + (size_t)(rc + bi[b]) * p.xr_pitch + bm[b] * w.cols + bk[b] * 128 + 4 * lane) = o;
      }
  }
}

#ifdef EXL3I_MOE_SHARED_IMPL
template <int WV, int RW>
static __device__ __forceinline__ bool moe_find_unit(const Exl3iMoe& q, int u, float* lds, int& e_out, int& rc_out,
                                                     int& r1_out, int& nu_out);

/* The prefill form's rotation: one workgroup a unit, before the GEMM (stream-ordered). */
template <int MATS, bool TOK_X = (MATS == 2), class CH = R4dUnchained>
__global__ void __launch_bounds__(256) exl3i_moe_prep_kernel(Exl3iMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  const Exl3r4dGemm& p = q.q.g;
  const int u = (int)blockIdx.x;
  if (u < __builtin_amdgcn_readfirstlane(q.units[0])) {
    const int* un = q.units + EXL3I_MOE_UNIT_HEAD + 4 * u;
    const int e = __builtin_amdgcn_readfirstlane(un[0]), rc = __builtin_amdgcn_readfirstlane(un[1]);
    const int r1 = __builtin_amdgcn_readfirstlane(un[2]);
    const RadW2Layer* w2L = (const RadW2Layer*)q.w2;
    const bool skip = w2L != nullptr && q.w2_tail == 0 && e >= 0 && e < RAD_W2_MAX_EXPERT &&
                      w2L->mask[e] != RAD_W2_RESIDENT;
    if (!skip) {
      Planes w = planes_of(p, e);
      __shared__ float s_w2[4];
      if (w2L != nullptr && q.w2_tail != 0) exl3i_w2_reloc(w2L, e, w, s_w2, false, false);
      const int lane = (int)threadIdx.x % WAVE32;
      const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
      moe_rotate<MATS, TOK_X>(p, w, rc, r1 - rc, wave, 256 / WAVE32, lane);
    }
  }
  if constexpr (CH::on) r4d_chain_done();
}

/* Decode form's rotation: one workgroup per active unit (in-kernel unit discovery, no moe_units launch),
 * avoiding 16x redundant moe_rotate + global p.xr write contention across the GEMM's column blocks. */
template <int MATS, bool TOK_X = (MATS == 2), class CH = R4dUnchained>
__global__ void __launch_bounds__(256) exl3i_moe_decode_prep_kernel(Exl3iMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  __shared__ float lds[16];
  const Exl3r4dGemm& p = q.q.g;
  const int u = (int)blockIdx.x;
  int e = 0, rc = 0, r1 = 0, nu = 0;
  if (moe_find_unit<8, 16>(q, u, lds, e, rc, r1, nu)) {
    const RadW2Layer* w2L = (const RadW2Layer*)q.w2;
    const bool skip = w2L != nullptr && q.w2_tail == 0 && e >= 0 && e < RAD_W2_MAX_EXPERT &&
                      w2L->mask[e] != RAD_W2_RESIDENT;
    if (!skip) {
      Planes w = planes_of(p, e);
      if (w2L != nullptr && q.w2_tail != 0) exl3i_w2_reloc(w2L, e, w, lds, false, false);
      const int lane = (int)threadIdx.x % WAVE32;
      const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
      moe_rotate<MATS, TOK_X>(p, w, rc, r1 - rc, wave, 256 / WAVE32, lane);
    }
  }
  if constexpr (CH::on) r4d_chain_done();
}
#else
extern "C" int exl3i_moe_units_prep_go(const Exl3iMoe* a, void* stream);
#endif

#ifdef EXL3I_MOE_SHARED_IMPL
extern "C" int exl3i_moe_units_prep_go(const Exl3iMoe* a, void* stream) {
  const Exl3r4dGemm& g = a->q.g;
  const bool gate_up = a->gate_up != 0, up = a->up != 0, decode = a->rw == 16, rot = a->rot != 0;
  const bool ch = a->chain != 0;
  Exl3iMoe q = *a;
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  if (decode) {
    if (!rot) return RAD_OK;
    const void* pf = gate_up ? (ch ? (const void*)exl3i_moe_decode_prep_kernel<2, true, r4dchain>
                                   : (const void*)exl3i_moe_decode_prep_kernel<2, true, R4dUnchained>)
                             : up ? (ch ? (const void*)exl3i_moe_decode_prep_kernel<1, true, r4dchain>
                                        : (const void*)exl3i_moe_decode_prep_kernel<1, true, R4dUnchained>)
                                  : (ch ? (const void*)exl3i_moe_decode_prep_kernel<1, false, r4dchain>
                                        : (const void*)exl3i_moe_decode_prep_kernel<1, false, R4dUnchained>);
    if (hipLaunchKernel(pf, dim3((unsigned)a->max_units), dim3(256), args, 0, st) != hipSuccess) return RAD_E_DEVICE;
    return RAD_OK;
  }
  const void* uf = ch ? (const void*)exl3i_moe_units_kernel<r4dchain>
                      : (const void*)exl3i_moe_units_kernel<R4dUnchained>;
  if (hipLaunchKernel(uf, dim3(1u + (unsigned)((g.T + 7) / 8)), dim3(256), args, 0, st) !=
      hipSuccess)
    return RAD_E_DEVICE;
  if (!decode && rot) {
    const void* pf = gate_up ? (ch ? (const void*)exl3i_moe_prep_kernel<2, true, r4dchain>
                                   : (const void*)exl3i_moe_prep_kernel<2, true, R4dUnchained>)
                             : up ? (ch ? (const void*)exl3i_moe_prep_kernel<1, true, r4dchain>
                                        : (const void*)exl3i_moe_prep_kernel<1, true, R4dUnchained>)
                                  : (ch ? (const void*)exl3i_moe_prep_kernel<1, false, r4dchain>
                                        : (const void*)exl3i_moe_prep_kernel<1, false, R4dUnchained>);
    if (hipLaunchKernel(pf, dim3((unsigned)a->max_units), dim3(256), args, 0, st) != hipSuccess) return RAD_E_DEVICE;
  }
  return RAD_OK;
}
#endif

// ----------------------------------------------------------------------------- one unit x one 128-column block
// The workgroup: 8 MATS / NPW waves, wave c holding local tiles c NPW .. c NPW + NPW - 1 of the block's 8 MATS (gate's
// 8, then up's 8); MT 16-row tiles of the unit's rows [rc, r1). ROT: the workgroup rotates its rows first (decode form).
template <class R, int NPW, int MATS, int MT, bool ROT, bool TOK_X = (MATS == 2), bool RELU2 = false>
static __device__ __forceinline__ void moe_pass(const Exl3r4dGemm& p, const Planes& w, int cb, int rc, int r1, float* lds,
                                                int m) {
  constexpr int NW = R::NW;
  const int WORDS = R::words(m);
  constexpr int PF = EXL3I_MOE_PF;
  constexpr int WV = 8 * MATS / NPW;
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int col_local = wave;
  const int h = lane >> 4, nl = lane & 15;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;   // the output's columns
  const int ntiles = w.rows / 16, ksteps = w.cols / 16;   // the record's tiles along n (both matrices), k steps
  const int vl = col_local * NPW;
  const int mat = vl / 8;
  const int nt0 = mat * (width / 16) + cb * 8 + vl % 8;

  if constexpr (ROT) {
    moe_rotate<MATS, TOK_X>(p, w, rc, min(EXL3_BLOCK * MT, r1 - rc), wave, WV, lane);
    __syncthreads();   // the workgroup's release / acquire on global: its rows are visible to its reads
  }

  const R plan(lane, m);
  const unsigned* wexp = w.codes;
  const int kps = ksteps;
  const size_t kbytes = (size_t)ntiles * WORDS * 4;

  // Tile t's rows: rc + 16 t + nl; a row past the run reads the run's first row (valid memory) and is not stored.
  int row[MT];
  bool in_run[MT], live[MT];
  unsigned avo[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    row[t] = rc + EXL3_BLOCK * t + nl;
    in_run[t] = row[t] < r1;
    live[t] = in_run[t] && p.sorted[in_run[t] ? row[t] : rc] >= 0;
    avo[t] = (unsigned)((size_t)(in_run[t] ? row[t] : rc) * p.xr_pitch + 4 * h) * 2;
  }
  const gu8 abase = (gu8)(const unsigned char*)((const _Float16*)p.xr + (size_t)mat * w.cols);

  v8f acc[MT][NPW];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int j = 0; j < NPW; j++) acc[t][j] = (v8f)(0.f);

  const __amdgpu_buffer_rsrc_t wrs = __builtin_amdgcn_make_buffer_rsrc((void*)wexp, (short)0, 0x7fffffff, 0x31004000);
  const __amdgpu_buffer_rsrc_t ars = __builtin_amdgcn_make_buffer_rsrc((void*)abase, (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = (unsigned)((size_t)nt0 * WORDS * 4);

#define MOE_LOAD(ks, W_, A_)                                                       \
  do {                                                                               \
    const unsigned so_ = bso + (unsigned)(ks) * (unsigned)kbytes;                    \
    _Pragma("unroll") for (int j = 0; j < NPW; j++)                                  \
      _Pragma("unroll") for (int r = 0; r < 2; r++)                                  \
        _Pragma("unroll") for (int x = 0; x < NW; x++)                               \
          W_[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * WORDS * 4, so_, 0); \
    _Pragma("unroll") for (int t = 0; t < MT; t++) {                                 \
      const v2u x0_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t], (unsigned)(ks) * 32u, 0);       \
      const v2u x1_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t] + 16u, (unsigned)(ks) * 32u, 0); \
      const v4u x4_ = {x0_[0], x0_[1], x1_[0], x1_[1]};                              \
      A_[t] = __builtin_bit_cast(v8h, x4_);                                          \
    }                                                                                \
  } while (0)
#define MOE_COMPUTE(W_, A_)                                                        \
  do {                                                                               \
    constexpr bool DQ_ = (R::CBV == EXL3I_DEV_CB_MAD);                               \
    _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
      const v8h wf = plan.template decode<DQ_>(W_[j]); /* THE CODEBOOK HOOK (DQ) */  \
      _Pragma("unroll") for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, A_[t], acc[t][j]); \
    }                                                                                \
  } while (0)

  // The loads are unconditional (the step index clamps to the last one).
  unsigned wb[PF][NPW][2][NW];
  v8h ab[PF][MT];
#pragma unroll
  for (int u = 0; u < PF - 1; u++) MOE_LOAD(u < kps ? u : kps - 1, wb[u], ab[u]);
  int ks = 0;
  for (; ks + PF <= kps; ks += PF) {
#pragma unroll
    for (int u = 0; u < PF; u++) {
      const int ls = ks + u + PF - 1 < kps ? ks + u + PF - 1 : kps - 1;
      MOE_LOAD(ls, wb[(u + PF - 1) % PF], ab[(u + PF - 1) % PF]);
      MOE_COMPUTE(wb[u], ab[u]);
    }
  }
#pragma unroll
  for (int u = 0; u < PF - 1; u++)
    if (ks + u < kps) MOE_COMPUTE(wb[u], ab[u]);
#undef MOE_LOAD
#undef MOE_COMPUTE

  if constexpr (R::CBV == EXL3I_DEV_CB_MAD) {
    const float step = (float)__builtin_bit_cast(_Float16, (unsigned short)EXL3I_I8_STEP);
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++) acc[t][j] *= step;
  }

#pragma unroll
  for (int t = 0; t < MT; t++)
    epilogue_block<NPW, MATS, false, false, true, RELU2>(p, w, acc[t], col_local, 0, lane, cb, row[t], in_run[t], live[t], lds);
}

static_assert(EXL3I_MOE_MT > 1 && EXL3I_MOE_GU_MT > 1, "MT == 1 uniquely identifies decode");

// Decode (MT == 1) in-kernel unit discovery: scans p.off[0..n_expert] in chunks of WV * WAVE32 experts using
// (int*)lds (s_wave[WV] + s_found[4] <= 48 B at NPW = 2, inside >= 8192 B smem). Returns true iff block u < nu
// and sets scalar-uniform (e_out, rc_out, r1_out); otherwise returns false and sets nu_out == nu (= base at end).
template <int WV, int RW>
static __device__ __forceinline__ bool moe_find_unit(const Exl3iMoe& q, int u, float* lds, int& e_out, int& rc_out,
                                                     int& r1_out, int& nu_out) {
  constexpr int BDIM = WV * WAVE32;
  const Exl3r4dGemm& p = q.q.g;
  const int tid = (int)threadIdx.x;
  const int lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int ne = p.n_expert;
  if (ne <= 0) {
    nu_out = 0;
    return false;
  }
  int* s_wave = (int*)lds;
  int* s_found = s_wave + WV;
  if (tid == 0) s_found[0] = 0;

  int base = 0;
  const RadW2Layer* w2L = (const RadW2Layer*)q.w2;
  const bool w2_tail = w2L != nullptr && q.w2_tail != 0;
  for (int b = 0; b < ne; b += BDIM) {
    const int e = b + tid;
    int o0 = 0, o1 = 0, sum = 0;
    if (e < ne) {
      o0 = p.off[e];
      o1 = p.off[e + 1];
      const int len = o1 - o0;
      if (len > 0 && (!w2_tail || (e < RAD_W2_MAX_EXPERT && w2L->mask[e] != RAD_W2_RESIDENT)))
        sum = (len + RW - 1) / RW;
    }
    int inc = sum;
#pragma unroll
    for (int off = 1; off < WAVE32; off <<= 1) {
      const int prev = __shfl_up(inc, off, WAVE32);
      if (lane >= off) inc += prev;
    }
    if (lane == WAVE32 - 1) s_wave[wave] = inc;
    lds_barrier();

    int wbase = 0, tot = 0;
#pragma unroll
    for (int w = 0; w < WV; w++) {
      const int sw = s_wave[w];
      if (w < wave) wbase += sw;
      tot += sw;
    }
    const int my_base = base + wbase + inc - sum;
    const int utot = __builtin_amdgcn_readfirstlane(tot);
    if (u >= base && u < base + utot) {
      if (sum > 0 && u >= my_base && u < my_base + sum) {
        const int rc = o0 + (u - my_base) * RW;
        s_found[0] = 1;
        s_found[1] = e;
        s_found[2] = rc;
        s_found[3] = min(rc + RW, o1);
      }
      lds_barrier();
      break;
    }
    base += utot;
    lds_barrier();
  }

  const int found = __builtin_amdgcn_readfirstlane(s_found[0]);
  if (found) {
    e_out = __builtin_amdgcn_readfirstlane(s_found[1]);
    rc_out = __builtin_amdgcn_readfirstlane(s_found[2]);
    r1_out = __builtin_amdgcn_readfirstlane(s_found[3]);
  } else {
    nu_out = base;
  }
  lds_barrier();
  return found != 0;
}

// Decode (MT == 1) idle-block unowned-row zeroing over [0, lo) U [hi, p.T) for column slice cb = blockIdx.x.
// Whenever owned < p.T, nu <= max_units - 1 so n_idle = gridDim.y - nu >= 1 is guaranteed.
template <int WV, int BUF>
static __device__ __forceinline__ void moe_zero_unowned(const Exl3r4dGemm& p, int u, int nu, int n_idle, int cb,
                                                        int tid) {
  const int lo = max(0, min(p.off[0], p.T));
  const int hi = max(lo, min(p.off[p.n_expert], p.T));
  const int n_unowned = lo + (p.T - hi);
  if (n_unowned <= 0) return;
  const int wave = tid / WAVE32, lane = tid % WAVE32;
  const int col = cb * 128 + 4 * lane;
  const int stride = n_idle * WV;
  for (int k = (u - nu) * WV + wave; k < n_unowned; k += stride) {
    const int row = k < lo ? k : hi + (k - lo);
    unsigned short* yr = (unsigned short*)p.y + (size_t)row * p.y_pitch + col;
    st_row<BUF>(yr, (v2u)(0u));
  }
}

template <class R, int NPW, int MATS, int MT, bool ROT, bool TOK_X = (MATS == 2), bool RELU2 = false, class CH = R4dUnchained>
__global__ void __launch_bounds__(8 * MATS / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu((MATS == 2 && MT > 1) ? 4 : 6, (MATS == 2 && MT > 1) ? 4 : 6)))
exl3i_moe_gemm_kernel(Exl3iMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  extern __shared__ float lds[];
  const Exl3r4dGemm& p = q.q.g;
  const int u = (int)blockIdx.y;
  constexpr int WV = 8 * MATS / NPW;
  int e = 0, rc = 0, r1 = 0, nu = 0;
  bool active = false;
  if constexpr (MT == 1) {
    active = moe_find_unit<WV, 16>(q, u, lds, e, rc, r1, nu);
  } else {
    nu = __builtin_amdgcn_readfirstlane(q.units[0]);
    active = u < nu;
    if (active) {
      const int* un = q.units + EXL3I_MOE_UNIT_HEAD + 4 * u;
      e = __builtin_amdgcn_readfirstlane(un[0]);
      rc = __builtin_amdgcn_readfirstlane(un[1]);
      r1 = __builtin_amdgcn_readfirstlane(un[2]);
    }
  }
  const RadW2Layer* w2L = (const RadW2Layer*)q.w2;
  if (active) {
    const bool skip = w2L != nullptr && q.w2_tail == 0 && e >= 0 && e < RAD_W2_MAX_EXPERT &&
                      w2L->mask[e] != RAD_W2_RESIDENT;
    if (!skip) {
      Planes w = planes_of(p, e);
      if (w2L != nullptr && q.w2_tail != 0)
        exl3i_w2_reloc(w2L, e, w, lds, (MATS == 2 || RELU2), (int)blockIdx.x == 0);
      moe_pass<R, NPW, MATS, MT, ROT, TOK_X, RELU2>(p, w, (int)blockIdx.x, rc, r1, lds, q.q.m);
    }
  } else if constexpr (MT == 1) {
    if (q.w2_tail == 0)
      moe_zero_unowned<WV, (MATS == 2 || RELU2) ? kStH : kStY>(
          p, u, nu, (int)gridDim.y - nu, (int)blockIdx.x, (int)threadIdx.x);
  }
  if constexpr (CH::on) r4d_chain_done();
}

template <class R, class CH>
static const void* moe_fn_ch(bool gate_up, bool up, bool decode, bool rot) {
  constexpr int NPW = EXL3I_MOE_NPW, MT = EXL3I_MOE_MT, GU_MT = EXL3I_MOE_GU_MT;
  (void)rot;
  if (gate_up) return decode ? (const void*)exl3i_moe_gemm_kernel<R, NPW, 2, 1, false, true, false, CH>
                             : (const void*)exl3i_moe_gemm_kernel<R, NPW, 2, GU_MT, false, true, false, CH>;
  if (up) return decode ? (const void*)exl3i_moe_gemm_kernel<R, NPW, 1, 1, false, true, true, CH>
                        : (const void*)exl3i_moe_gemm_kernel<R, NPW, 1, MT, false, true, true, CH>;
  return decode ? (const void*)exl3i_moe_gemm_kernel<R, NPW, 1, 1, false, false, false, CH>
                : (const void*)exl3i_moe_gemm_kernel<R, NPW, 1, MT, false, false, false, CH>;
}

template <class R>
static const void* moe_fn(bool gate_up, bool up, bool decode, bool rot, bool chain) {
  return chain ? moe_fn_ch<R, r4dchain>(gate_up, up, decode, rot)
               : moe_fn_ch<R, R4dUnchained>(gate_up, up, decode, rot);
}

// One op at rate policy R: the units kernel, the prep kernel (prefill form, when the op rotates), the GEMM.
template <class R>
static int exl3i_moe_launch_t(const Exl3iMoe* a, void* stream) {
  const Exl3r4dGemm& g = a->q.g;
  const bool gate_up = a->gate_up != 0, up = a->up != 0, decode = a->rw == 16, rot = a->rot != 0;
  if (gate_up && up) return RAD_E_INVAL;
  const int mats = gate_up ? 2 : 1;
  const int pre_rw = 16 * (gate_up ? EXL3I_MOE_GU_MT : EXL3I_MOE_MT);
  if (a->rw != 16 && a->rw != pre_rw) return RAD_E_INVAL;
  if (g.T < 1 || a->max_units < 1 || a->max_units > 65535) return RAD_E_UNSUPPORTED;
  if (g.cls[0].cols % 128 || g.y_cols % 128 || !a->units || !g.xr) return RAD_E_SHAPE;
  const int prc = exl3i_moe_units_prep_go(a, stream);
  if (prc != RAD_OK) return prc;
  Exl3iMoe q = *a;
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  // the epilogue's tiles: 8 MATS x 1 KB, and EPI 1's / up's h stage past them (kHrotStage + 4 KB)
  const size_t smem = (gate_up || up) ? (size_t)kHrotStage + 4096 : (size_t)8 * 256 * 4;
  const dim3 grid((unsigned)(g.y_cols / 128), (unsigned)a->max_units);
  const dim3 block((unsigned)(8 * mats / EXL3I_MOE_NPW * WAVE32));
  if (hipLaunchKernel(moe_fn<R>(gate_up, up, decode, rot, a->chain != 0), grid, block, args, smem, st) != hipSuccess)
    return RAD_E_DEVICE;
  return RAD_OK;
}

template <int CB>
static int exl3i_moe_launch_cb_int(const Exl3iMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 16 || m > 128 || m % 16) return RAD_E_DTYPE;
  switch (m / 16) {
    case 1: return exl3i_moe_launch_t<RateInt<1, CB>>(a, stream);
    case 2: return exl3i_moe_launch_t<RateInt<2, CB>>(a, stream);
    case 3: return exl3i_moe_launch_t<RateInt<3, CB>>(a, stream);
    case 4: return exl3i_moe_launch_t<RateInt<4, CB>>(a, stream);
    case 5: return exl3i_moe_launch_t<RateInt<5, CB>>(a, stream);
    case 6: return exl3i_moe_launch_t<RateInt<6, CB>>(a, stream);
    case 7: return exl3i_moe_launch_t<RateInt<7, CB>>(a, stream);
    default: return exl3i_moe_launch_t<RateInt<8, CB>>(a, stream);
  }
}

template <int CB>
static int exl3i_moe_launch_cb_frac(const Exl3iMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 2 || m > 128 || m % 2 || m % 16 == 0) return RAD_E_DTYPE;
  if (m < 16) return exl3i_moe_launch_t<RateFrac<CB, 1>>(a, stream);
  if (m < 80) return exl3i_moe_launch_t<RateFrac<CB, 0>>(a, stream);
  return exl3i_moe_launch_t<RateFrac<CB, 2>>(a, stream);
}
