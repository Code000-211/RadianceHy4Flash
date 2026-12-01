// exl3i_moe_mad_int.hip -- integer-rate routed-expert EXL3-V3 kernels (codebook mad) plus shared
// units/prep kernels; delegates fractional rates to exl3i_moe_mad_frac.hip.
#define EXL3I_MOE_SHARED_IMPL 1
#include "exl3i_moe.hip.h"

extern "C" int exl3i_launch_moe_mad_frac(const Exl3iMoe* a, void* stream);

extern "C" int exl3i_launch_moe_mad(const Exl3iMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if (m % 16 == 0) return exl3i_moe_launch_cb_int<EXL3I_DEV_CB_MAD>(a, stream);
  return exl3i_launch_moe_mad_frac(a, stream);
}
