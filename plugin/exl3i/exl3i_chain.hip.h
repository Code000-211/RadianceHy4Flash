// exl3i_chain.hip.h -- chained-dispatch wait and completion for plugin/exl3i (RadKernelChainFn, abi/rad_abi.h).
//
// Self-contained header modeled on libr4d_hy4flash/r4d_chain.h (zero cross-plugin includes):
// `r4dchain` instantiates the chained form and places "r4dchain" in the mangled __global__ symbol name;
// `R4dUnchained` instantiates the plain form. Every block must reach r4d_chain_done() exactly once.
#pragma once
#include <hip/hip_runtime.h>
#include "rad_abi.h"

struct r4dchain     { static constexpr bool on = true; };
struct R4dUnchained { static constexpr bool on = false; };

#if !defined(__HIP__)
__device__ __forceinline__ void r4d_chain_wait() {}
__device__ __forceinline__ void r4d_chain_done() {}
#else

struct R4dChainRec {
    unsigned long long  magic, target;
    unsigned long long* ctr;
    unsigned long long  check;
};

__device__ __forceinline__ const R4dChainRec* r4d_chain_rec() {
    const R4dChainRec* r = (const R4dChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                RAD_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    const unsigned long long* ctr = r->ctr;
    if (magic != RAD_CHAIN_MAGIC ||
        check != (magic ^ target ^ (unsigned long long)(uintptr_t)ctr ^ RAD_CHAIN_CHECK))
        return nullptr;
    return r;
}

#ifndef R4D_CHAIN_FAST
#define R4D_CHAIN_FAST 8
#endif
#ifndef R4D_CHAIN_SLOW
#define R4D_CHAIN_SLOW 16
#endif
#ifndef R4D_CHAIN_TINY
#define R4D_CHAIN_TINY 16
#endif
#ifndef R4D_CHAIN_SMALL
#define R4D_CHAIN_SMALL 64
#endif
#ifndef R4D_CHAIN_MID
#define R4D_CHAIN_MID 4
#endif

__device__ __forceinline__ void r4d_chain_wait() {
    const R4dChainRec* r = r4d_chain_rec();
    if (!r) return;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        const unsigned long long target = r->target;
        unsigned long long* ctr = r->ctr;
        const unsigned nblk = gridDim.x * gridDim.y * gridDim.z;
        int n = 0;
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            if (n < R4D_CHAIN_FAST) {
                __builtin_amdgcn_s_sleep(1);
                ++n;
            } else if (nblk <= R4D_CHAIN_TINY) {
                __builtin_amdgcn_s_sleep(1);
            } else if (nblk <= R4D_CHAIN_SMALL) {
                __builtin_amdgcn_s_sleep(R4D_CHAIN_MID);
            } else {
                __builtin_amdgcn_s_sleep(R4D_CHAIN_SLOW);
            }
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#else
    asm volatile("s_dcache_inv" ::: "memory");
#endif
}

__device__ __forceinline__ void r4d_chain_done() {
    const R4dChainRec* r = r4d_chain_rec();
    if (!r) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
#endif  /* __HIP__ */
