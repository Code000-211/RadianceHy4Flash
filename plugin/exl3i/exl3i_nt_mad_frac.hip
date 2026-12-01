// exl3i_nt_mad_frac.hip -- fractional-rate dense EXL3-V3 kernels (codebook mad).
#include "exl3i_mad.hip.h"

extern "C" int exl3i_launch_nt_mad_frac(const Exl3iGemm* a, int npw, void* stream) {
  return exl3i_launch_cb_frac<EXL3I_DEV_CB_MAD>(a, npw, stream);
}

extern "C" int exl3i_launch_mad_gemv_frac(const Exl3iGemm* a, int npw, void* stream) {
  return exl3i_mad_launch_frac(a, npw, stream);
}
