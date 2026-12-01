// exl3i_moe_mad_fused_nw2.hip -- fused moe_exl3_gate_up_down kernels for NW=2 rate pairs
// (m_gu < 80 && m_dn < 80), covering MODE in {0, 1} x {0, 1} x RW in {16, 8} x {R4dUnchained, r4dchain}.
// Delegates pairs with m_gu >= 80 or m_dn >= 80 to exl3i_moe_mad_fused_nw3.hip.
#include "exl3i_moe_fused.hip.h"

extern "C" int exl3i_launch_moe_fused_mad_nw3(const Exl3iMoeFused* a, void* stream);

extern "C" int exl3i_launch_moe_fused_mad(const Exl3iMoeFused* a, void* stream) {
  const int m_gu = a->base.q.m, m_dn = a->m_dn;
  if (m_gu < 2 || m_gu > 128 || (m_gu & 1) || m_dn < 2 || m_dn > 128 || (m_dn & 1)) return RAD_E_DTYPE;
  if (m_gu >= 80 || m_dn >= 80) return exl3i_launch_moe_fused_mad_nw3(a, stream);
  if (m_gu >= 16) {
    if (m_dn >= 16) return exl3i_moe_fused_launch_pair<0, 0>(a, stream);
    return exl3i_moe_fused_launch_pair<0, 1>(a, stream);
  }
  if (m_dn >= 16) return exl3i_moe_fused_launch_pair<1, 0>(a, stream);
  return exl3i_moe_fused_launch_pair<1, 1>(a, stream);
}
