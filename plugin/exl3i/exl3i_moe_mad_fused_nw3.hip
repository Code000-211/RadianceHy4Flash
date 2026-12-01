// exl3i_moe_mad_fused_nw3.hip -- fused moe_exl3_gate_up_down kernels for rate pairs where at least
// one projection uses NW=3 (m_gu >= 80 || m_dn >= 80), covering (0,2), (1,2), (2,0), (2,1), (2,2) x
// RW in {16, 8} x {R4dUnchained, r4dchain}.
#include "exl3i_moe_fused.hip.h"

extern "C" int exl3i_launch_moe_fused_mad_nw3(const Exl3iMoeFused* a, void* stream) {
  const int m_gu = a->base.q.m, m_dn = a->m_dn;
  if (m_gu < 2 || m_gu > 128 || (m_gu & 1) || m_dn < 2 || m_dn > 128 || (m_dn & 1)) return RAD_E_DTYPE;
  if (m_gu >= 80) {
    if (m_dn >= 80) return exl3i_moe_fused_launch_pair<2, 2>(a, stream);
    if (m_dn >= 16) return exl3i_moe_fused_launch_pair<2, 0>(a, stream);
    return exl3i_moe_fused_launch_pair<2, 1>(a, stream);
  }
  if (m_dn >= 80) {
    if (m_gu >= 16) return exl3i_moe_fused_launch_pair<0, 2>(a, stream);
    return exl3i_moe_fused_launch_pair<1, 2>(a, stream);
  }
  return RAD_E_DTYPE;
}
