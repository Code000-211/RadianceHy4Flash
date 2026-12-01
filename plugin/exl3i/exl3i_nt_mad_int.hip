// exl3i_nt_mad_int.hip -- integer-rate dense EXL3-V3 kernels (codebook mad) plus shared prep, T2,
// mad_rows, and counter table; delegates fractional rates to exl3i_nt_mad_frac.hip.
#define EXL3I_NT_SHARED_IMPL 1
#include "exl3i_mad.hip.h"

extern "C" int exl3i_launch_nt_mad_frac(const Exl3iGemm* a, int npw, void* stream);
extern "C" int exl3i_launch_mad_gemv_frac(const Exl3iGemm* a, int npw, void* stream);

extern "C" int exl3i_launch_nt_mad(const Exl3iGemm* a, int npw, void* stream) {
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if (m % 16 == 0) return exl3i_launch_cb_int<EXL3I_DEV_CB_MAD>(a, npw, stream);
  return exl3i_launch_nt_mad_frac(a, npw, stream);
}

extern "C" int exl3i_launch_mad_gemv(const Exl3iGemm* a, int npw, void* stream) {
  (void)npw;
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if (m % 16 == 0) return exl3i_mad_launch_int(a, EXL3I_MAD_NPW, stream);
  return exl3i_launch_mad_gemv_frac(a, EXL3I_MAD_NPW, stream);
}
