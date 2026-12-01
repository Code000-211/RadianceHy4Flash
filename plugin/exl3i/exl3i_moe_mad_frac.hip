// exl3i_moe_mad_frac.hip -- fractional-rate routed-expert EXL3-V3 kernels (codebook mad).
#include "exl3i_moe.hip.h"

extern "C" int exl3i_launch_moe_mad_frac(const Exl3iMoe* a, void* stream) {
  return exl3i_moe_launch_cb_frac<EXL3I_DEV_CB_MAD>(a, stream);
}
