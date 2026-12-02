// exl3i_moe_fused.hip.h -- fused routed-expert moe_exl3_gate_up_down kernel (decode M <= 16, W <= 2944) for gfx1201.
//
// One workgroup per unit (256 threads = 8 waves, grid = (1, max_units)):
//   1. r4d_chain_wait() (includes s_dcache_inv + s_wait_kmcnt 0 under __GFX12__ when CH == r4dchain).
//   2. moe_find_unit<8, RW> discovers (e, rc, r1); idle blocks (u >= nu) zero all D/128 slices of unowned rows via
//      moe_zero_unowned_all<8>.
//   3. Active blocks rotate input rows once (moe_rotate<2, true> -> p.xr), iterate cb = 0 .. W/128 - 1 with R_gu,
//      apply glu (silu / gelu_tanh) + swiglu_limit (limit > 0), reuse lds[0..4096) after barrier, rotate h with
//      w_dn.suh into lds_h at byte 16384 (H_PITCH = W + 8 halfs, dropped slots zeroed).
//   4. 2 x 4 waves process 2 x 128 output cols/iter of down with R_dn reading lds_h via frag_lds, writing bf16 y [T, D].
//   5. Unconditional r4d_chain_done() on every block.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "exl3r4d_common.hip.h"
#include "exl3i_rate.hip.h"
#include "exl3i_moe_dev.h"
#include "exl3i_chain.hip.h"
#include "exl3i_moe.hip.h"

static __device__ __forceinline__ Planes dn_planes_of(const Exl3iMoeFused& q, int e) {
  Planes w;
  const Exl3r4dGemm& p = q.base.q.g;
  const int c = e % p.n_class, j = e / p.n_class;
  const Exl3iMoeDnCls& C0 = q.dn_cls[0];
  const Exl3iMoeDnCls& C1 = q.dn_cls[1];
  w.codes = (const unsigned*)entry_at(c ? C1.codes : C0.codes, c ? C1.codes_s0 : C0.codes_s0, j);
  w.suh = (const _Float16*)entry_at(c ? p.cls[1].dn_suh : p.cls[0].dn_suh,
                                    c ? p.cls[1].dn_suh_s0 : p.cls[0].dn_suh_s0, j);
  w.suh1 = w.suh;
  w.svh = (const _Float16*)entry_at(c ? C1.svh : C0.svh, c ? C1.svh_s0 : C0.svh_s0, j);
  w.dn_suh = w.suh;
  w.rows = p.y_cols;
  w.cols = q.W;
  return w;
}

template <int WV>
static __device__ __forceinline__ void moe_zero_unowned_all(const Exl3r4dGemm& p, int u, int nu, int n_idle, int tid) {
  const int lo = max(0, min(p.off[0], p.T));
  const int hi = max(lo, min(p.off[p.n_expert], p.T));
  const int n_unowned = lo + (p.T - hi);
  if (n_unowned <= 0) return;
  const int wave = tid / WAVE32, lane = tid % WAVE32;
  const int stride = n_idle * WV;
  const int y_cols = p.y_cols;
  for (int k = (u - nu) * WV + wave; k < n_unowned; k += stride) {
    const int row = k < lo ? k : hi + (k - lo);
    unsigned short* yr = (unsigned short*)p.y + (size_t)row * p.y_pitch + 4 * lane;
    for (int c = 0; c < y_cols; c += 128) st_row<kStY>(yr + c, (v2u)(0u));
  }
}

template <class R_gu, class R_dn, int RW, class CH = R4dUnchained>
__global__ void __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu((R_gu::NW == 2 && R_dn::NW == 2) ? 6 : 4,
                                   (R_gu::NW == 2 && R_dn::NW == 2) ? 6 : 4)))
exl3i_moe_fused_kernel(Exl3iMoeFused q) {
  if constexpr (CH::on) r4d_chain_wait();
  extern __shared__ float lds[];
  const Exl3r4dGemm& p = q.base.q.g;
  const int u = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  int e = 0, rc = 0, r1 = 0, nu = 0;
  if (moe_find_unit<8, RW>(q.base, u, lds, e, rc, r1, nu)) {
    const int nrows = r1 - rc;
    const int W = q.W, D = p.y_cols;
    const int h_pitch = W + 8;
    _Float16* const lds_h = (_Float16*)((unsigned char*)lds + kHrotStage);
    const Planes w_gu = planes_of(p, e);
    const Planes w_dn = dn_planes_of(q, e);
    const int h = lane >> 4, nl = lane & 15;
    const int row = rc + nl;
    const bool in_run = row < r1;
    const bool live = in_run && p.sorted[in_run ? row : rc] >= 0;
    constexpr float RS = 0.08838834764831845f;

    moe_rotate<2, true>(p, w_gu, rc, nrows, wave, 8, lane);
    __syncthreads();

    // ------------------------------------------------------------------------- Stage 1: gate_up -> lds_h
    {
      constexpr int NW_gu = R_gu::NW;
      constexpr int PF = EXL3I_MOE_PF;
      const int WORDS_gu = R_gu::words(q.base.q.m);
      const R_gu plan_gu(lane, q.base.q.m);
      const int ntiles_gu = (2 * W) / 16, ksteps_gu = D / 16;
      const size_t kbytes_gu = (size_t)ntiles_gu * WORDS_gu * 4;
      const int vl = wave * 2, mat = vl / 8;
      const unsigned avo = (unsigned)((size_t)(in_run ? row : rc) * p.xr_pitch + 4 * h) * 2;
      const gu8 abase = (gu8)(const unsigned char*)((const _Float16*)p.xr + (size_t)mat * D);
      const __amdgpu_buffer_rsrc_t wrs_gu =
          __builtin_amdgcn_make_buffer_rsrc((void*)w_gu.codes, (short)0, 0x7fffffff, 0x31004000);
      const __amdgpu_buffer_rsrc_t ars_gu =
          __builtin_amdgcn_make_buffer_rsrc((void*)abase, (short)0, 0x7fffffff, 0x31004000);
      const int n_cb_w = W / 128;

      for (int cb = 0; cb < n_cb_w; cb++) {
        const int nt0 = mat * (W / 16) + cb * 8 + (vl % 8);
        const unsigned bso = (unsigned)((size_t)nt0 * WORDS_gu * 4);
        v8f acc[2] = {(v8f)(0.f), (v8f)(0.f)};

#define FUSED_GU_LOAD(ks, W_, A_)                                                                              \
  do {                                                                                                         \
    const unsigned so_ = bso + (unsigned)(ks) * (unsigned)kbytes_gu;                                           \
    _Pragma("unroll") for (int j = 0; j < 2; j++)                                                              \
      _Pragma("unroll") for (int r = 0; r < 2; r++)                                                            \
        _Pragma("unroll") for (int x = 0; x < NW_gu; x++)                                                      \
          W_[j][r][x] =                                                                                        \
              __builtin_amdgcn_raw_buffer_load_b32(wrs_gu, 4u * (unsigned)plan_gu.woff[r][x] + j * WORDS_gu * 4, so_, 0); \
    const v2u x0_ = __builtin_amdgcn_raw_buffer_load_b64(ars_gu, avo, (unsigned)(ks) * 32u, 0);                \
    const v2u x1_ = __builtin_amdgcn_raw_buffer_load_b64(ars_gu, avo + 16u, (unsigned)(ks) * 32u, 0);          \
    const v4u x4_ = {x0_[0], x0_[1], x1_[0], x1_[1]};                                                          \
    A_ = __builtin_bit_cast(v8h, x4_);                                                                         \
  } while (0)

#define FUSED_GU_COMPUTE(W_, A_)                                                                               \
  do {                                                                                                         \
    _Pragma("unroll") for (int j = 0; j < 2; j++) {                                                            \
      const v8h wf = plan_gu.decode(W_[j]);                                                                    \
      acc[j] = mma(wf, A_, acc[j]);                                                                            \
    }                                                                                                          \
  } while (0)

        unsigned wb[PF][2][2][NW_gu];
        v8h ab[PF];
#pragma unroll
        for (int u_ = 0; u_ < PF - 1; u_++) FUSED_GU_LOAD(u_ < ksteps_gu ? u_ : ksteps_gu - 1, wb[u_], ab[u_]);
        int ks = 0;
        for (; ks + PF <= ksteps_gu; ks += PF) {
#pragma unroll
          for (int u_ = 0; u_ < PF; u_++) {
            const int ls = ks + u_ + PF - 1 < ksteps_gu ? ks + u_ + PF - 1 : ksteps_gu - 1;
            FUSED_GU_LOAD(ls, wb[(u_ + PF - 1) % PF], ab[(u_ + PF - 1) % PF]);
            FUSED_GU_COMPUTE(wb[u_], ab[u_]);
          }
        }
#pragma unroll
        for (int u_ = 0; u_ < PF - 1; u_++)
          if (ks + u_ < ksteps_gu) FUSED_GU_COMPUTE(wb[u_], ab[u_]);
#undef FUSED_GU_LOAD
#undef FUSED_GU_COMPUTE

        const float sgn_h = h ? -1.f : 1.f;
#pragma unroll
        for (int j = 0; j < 2; j++) {
          float v[8];
#pragma unroll
          for (int e_ = 0; e_ < 8; e_++) v[e_] = acc[j][e_];
          had16_lane(v, sgn_h);
          lds_put(lds + (wave * 2 + j) * 256 + lane * 8, v);
        }
        lds_barrier();

        v4u out_u = (v4u)(0u);
        if (in_run) {
          const int n0 = cb * 128 + 16 * wave + 8 * h;
          float g[8], u_[8], sg[8], su[8];
          had_tiles(lds, wave, lane, g);
          had_tiles(lds + 8 * 256, wave, lane, u_);
          load_h8(w_gu.svh + n0, sg);
          load_h8(w_gu.svh + W + n0, su);
          v8h out_hv;
#pragma unroll
          for (int e_ = 0; e_ < 8; e_++) {
            float gv = (g[e_] * RS) * sg[e_], uv = (u_[e_] * RS) * su[e_];
            if (p.limit > 0.0f) {
              gv = fminf(gv, p.limit);
              uv = fminf(fmaxf(uv, -p.limit), p.limit);
            }
            const float av = p.glu ? 0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)))
                                   : gv * (1.0f / (1.0f + expf(-gv)));
            out_hv[e_] = live ? (_Float16)(av * uv) : (_Float16)0.f;
          }
          out_u = __builtin_bit_cast(v4u, out_hv);
        }
        lds_barrier();   // all waves finished reading lds[0..16384); reuse lds[0..4096) for out_u
        if (in_run) *(v4u*)((_Float16*)lds + nl * 128 + 16 * wave + 8 * h) = out_u;
        lds_barrier();

        {
          typedef const __attribute__((address_space(1))) v2u* gv2;
          const v2u sr = *(gv2)((const unsigned char*)w_dn.suh + (size_t)(cb * 128 + 4 * lane) * 2);
          for (int i = wave; i < nrows; i += 8) {
            const bool li = p.sorted[rc + i] >= 0;
            const v2u xr = *(const v2u*)((const _Float16*)lds + i * 128 + 4 * lane);
            const v2u o = li ? rotate128_math(xr, sr, true, lane) : (v2u)(0u);
            *(v2u*)(lds_h + (size_t)i * h_pitch + cb * 128 + 4 * lane) = o;
          }
        }
        lds_barrier();   // make lds_h visible to next cb / down stage
      }
    }

    // ------------------------------------------------------------------------- Stage 2: down (2 x 4 waves) -> bf16 y
    {
      constexpr int NW_dn = R_dn::NW;
      constexpr int PF = EXL3I_MOE_PF;
      const int WORDS_dn = R_dn::words(q.m_dn);
      const R_dn plan_dn(lane, q.m_dn);
      const int grp = __builtin_amdgcn_readfirstlane(wave >> 2);
      const int col_local_dn = __builtin_amdgcn_readfirstlane(wave & 3);
      float* const xs_dn = lds + grp * 2048;   // 2 * 8192 = 16384 B, strictly below lds_h
      const int ntiles_dn = D / 16, ksteps_dn = W / 16;
      const size_t kbytes_dn = (size_t)ntiles_dn * WORDS_dn * 4;
      const _Float16* const h_row = lds_h + (size_t)(in_run ? nl : 0) * h_pitch + 4 * h;
      const __amdgpu_buffer_rsrc_t wrs_dn =
          __builtin_amdgcn_make_buffer_rsrc((void*)w_dn.codes, (short)0, 0x7fffffff, 0x31004000);
      const int n_cb_d = D / 128;

      for (int cb_d0 = 0; cb_d0 < n_cb_d; cb_d0 += 2) {
        const int cb_d = cb_d0 + grp;
        const bool has_cb = cb_d < n_cb_d;
        const int cb_safe = has_cb ? cb_d : n_cb_d - 1;
        const int nt0_dn = cb_safe * 8 + col_local_dn * 2;
        const unsigned bso_dn = (unsigned)((size_t)nt0_dn * WORDS_dn * 4);
        v8f acc[2] = {(v8f)(0.f), (v8f)(0.f)};

#define FUSED_DN_LOAD(ks, W_, A_)                                                                              \
  do {                                                                                                         \
    const unsigned so_ = bso_dn + (unsigned)(ks) * (unsigned)kbytes_dn;                                        \
    _Pragma("unroll") for (int j = 0; j < 2; j++)                                                              \
      _Pragma("unroll") for (int r = 0; r < 2; r++)                                                            \
        _Pragma("unroll") for (int x = 0; x < NW_dn; x++)                                                      \
          W_[j][r][x] =                                                                                        \
              __builtin_amdgcn_raw_buffer_load_b32(wrs_dn, 4u * (unsigned)plan_dn.woff[r][x] + j * WORDS_dn * 4, so_, 0); \
    A_ = frag_lds(h_row + (size_t)(ks) * 16);                                                                  \
  } while (0)

#define FUSED_DN_COMPUTE(W_, A_)                                                                               \
  do {                                                                                                         \
    _Pragma("unroll") for (int j = 0; j < 2; j++) {                                                            \
      const v8h wf = plan_dn.decode(W_[j]);                                                                    \
      acc[j] = mma(wf, A_, acc[j]);                                                                            \
    }                                                                                                          \
  } while (0)

        unsigned wb[PF][2][2][NW_dn];
        v8h ab[PF];
#pragma unroll
        for (int u_ = 0; u_ < PF - 1; u_++) FUSED_DN_LOAD(u_ < ksteps_dn ? u_ : ksteps_dn - 1, wb[u_], ab[u_]);
        int ks = 0;
        for (; ks + PF <= ksteps_dn; ks += PF) {
#pragma unroll
          for (int u_ = 0; u_ < PF; u_++) {
            const int ls = ks + u_ + PF - 1 < ksteps_dn ? ks + u_ + PF - 1 : ksteps_dn - 1;
            FUSED_DN_LOAD(ls, wb[(u_ + PF - 1) % PF], ab[(u_ + PF - 1) % PF]);
            FUSED_DN_COMPUTE(wb[u_], ab[u_]);
          }
        }
#pragma unroll
        for (int u_ = 0; u_ < PF - 1; u_++)
          if (ks + u_ < ksteps_dn) FUSED_DN_COMPUTE(wb[u_], ab[u_]);
#undef FUSED_DN_LOAD
#undef FUSED_DN_COMPUTE

        const float sgn_h = h ? -1.f : 1.f;
#pragma unroll
        for (int j = 0; j < 2; j++) {
          float v[8];
#pragma unroll
          for (int e_ = 0; e_ < 8; e_++) v[e_] = acc[j][e_];
          had16_lane(v, sgn_h);
          lds_put(xs_dn + (col_local_dn * 2 + j) * 256 + lane * 8, v);
        }
        lds_barrier();

        if (has_cb && in_run) {
          float epc_e[8], epc_o[8];
          const int t_even = col_local_dn * 2;
#pragma unroll
          for (int e_ = 0; e_ < 8; e_++) { epc_e[e_] = 0.f; epc_o[e_] = 0.f; }
#pragma unroll
          for (int t2 = 0; t2 < 8; t2++) {
            const float sg = (__builtin_popcount(t_even & t2) & 1) ? -1.f : 1.f;
            const v4f a = *(const v4f*)(xs_dn + t2 * 256 + lane * 8);
            const v4f b = *(const v4f*)(xs_dn + t2 * 256 + lane * 8 + 4);
            float* acc8 = (t2 & 1) ? epc_o : epc_e;
#pragma unroll
            for (int e_ = 0; e_ < 4; e_++) {
              acc8[e_] = fmaf(sg, a[e_], acc8[e_]);
              acc8[4 + e_] = fmaf(sg, b[e_], acc8[4 + e_]);
            }
          }
#pragma unroll
          for (int o = 0; o < 2; o++) {
            const int t = t_even + o;
            const int n0 = cb_d * 128 + 16 * t + 8 * h;
            float r[8], sv[8];
#pragma unroll
            for (int e_ = 0; e_ < 8; e_++) r[e_] = o == 0 ? epc_e[e_] + epc_o[e_] : epc_e[e_] - epc_o[e_];
            load_h8(w_dn.svh + n0, sv);
            v4u out;
#pragma unroll
            for (int q_ = 0; q_ < 4; q_++)
              out[q_] = live ? (unsigned)f32_to_bf16((r[2 * q_] * RS) * sv[2 * q_]) |
                                   ((unsigned)f32_to_bf16((r[2 * q_ + 1] * RS) * sv[2 * q_ + 1]) << 16)
                             : 0u;
            st_row<kStY>((unsigned short*)p.y + (size_t)row * p.y_pitch + n0, out);
          }
        }
        lds_barrier();
      }
    }
  } else {
    moe_zero_unowned_all<8>(p, u, nu, (int)gridDim.y - nu, tid);
  }
  if constexpr (CH::on) r4d_chain_done();
}

template <class R_gu, class R_dn, int RW>
static int exl3i_moe_fused_launch_rw(const Exl3iMoeFused* a, void* stream) {
  const Exl3r4dGemm& g = a->base.q.g;
  if (g.T < 1 || a->base.max_units < 1 || a->base.max_units > 65535) return RAD_E_UNSUPPORTED;
  if (a->W < 128 || a->W % 128 || a->W > EXL3I_MOE_FUSED_MAX_W || g.y_cols < 128 || g.y_cols % 128 || !g.xr)
    return RAD_E_SHAPE;
  if (a->base.rw != RW) return RAD_E_INVAL;
  Exl3iMoeFused q = *a;
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  const size_t smem = (size_t)kHrotStage + (size_t)RW * (size_t)(a->W + 8) * sizeof(_Float16);
  const dim3 grid(1u, (unsigned)a->base.max_units);
  const dim3 block(256u);
  const void* fn = a->base.chain
                       ? (const void*)exl3i_moe_fused_kernel<R_gu, R_dn, RW, r4dchain>
                       : (const void*)exl3i_moe_fused_kernel<R_gu, R_dn, RW, R4dUnchained>;
  if (hipLaunchKernel(fn, grid, block, args, smem, st) != hipSuccess) return RAD_E_DEVICE;
  return RAD_OK;
}

template <int M_GU, int M_DN>
static int exl3i_moe_fused_launch_pair(const Exl3iMoeFused* a, void* stream) {
  const int rw = exl3i_moe_fused_rw(a->W);
  if (rw == 16) return exl3i_moe_fused_launch_rw<RateAny<EXL3I_DEV_CB_MAD, M_GU>, RateAny<EXL3I_DEV_CB_MAD, M_DN>, 16>(a, stream);
  return exl3i_moe_fused_launch_rw<RateAny<EXL3I_DEV_CB_MAD, M_GU>, RateAny<EXL3I_DEV_CB_MAD, M_DN>, 8>(a, stream);
}
