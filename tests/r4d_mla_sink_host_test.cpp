/* Standalone CPU ASan+UBSan parity & multi-threaded Mock-HIP test for Item 7 (L11 & F26).
 * Compiled directly with g++ -std=c++20 -fsanitize=address,undefined -pthread against a Mock-HIP
 * header without modifying tests/CMakeLists.txt. When globbed by CMake without Mock-HIP, builds
 * cleanly as a host ABI check. */
#if __has_include(<hip/hip_runtime.h>)
#include <hip/hip_runtime.h>
#endif

#ifdef R4D_MOCK_HIP_HOST
#include <sanitizer/asan_interface.h>

#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" {
int r4d_rad_mla_attn_paged_sink(const RadArgs*, RadStream);
int r4d_rad_mla_attn_sel_sink(const RadArgs*, RadStream);
int64_t r4d_rad_mla_attn_paged_sink_scratch(const RadArgs*);
int64_t r4d_rad_mla_attn_sel_sink_scratch(const RadArgs*);
void r4d_mla_sink_pin_form(int);
void rad_plugin_freed(const void*, int64_t);

int r4d_rad_qsa_work(const RadArgs*, RadStream);
int r4d_rad_qsa_tail_store(const RadArgs*, RadStream);
int r4d_rad_idx_pool_gated(const RadArgs*, RadStream);
int r4d_rad_idx_pool_gated_fp8(const RadArgs*, RadStream);
int r4d_rad_idx_pool_gated_i8(const RadArgs*, RadStream);
int r4d_rad_qsa_work_pool_tail(const RadArgs*, RadStream);
int r4d_rad_qsa_norm_work_pool_tail(const RadArgs*, RadStream);
int r4d_rad_qsa_norm_work_pool_tail_fp8(const RadArgs*, RadStream);
int r4d_rad_qsa_norm_work_pool_tail_i8(const RadArgs*, RadStream);
}

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;

/* ---- Mock-HIP allocation & launch tracking ---------------------------------------------------- */
namespace {

std::mutex g_alloc_mu;
std::unordered_map<void*, size_t> g_allocs;
std::atomic<bool> g_fail_hip_malloc{ false };
std::atomic<int> g_total_alloc_calls{ 0 };

struct LaunchRec {
    std::string name;
    dim3 grid;
    dim3 block;
};
std::mutex g_launch_mu;
std::vector<LaunchRec> g_launches;

enum class BlockOrder { Forward, Reverse, Shuffled, EmptyLast };
bool g_concurrent_blocks = true;
bool g_wave_skew = false;
BlockOrder g_block_order = BlockOrder::Shuffled;
uint32_t g_order_seed = 42;

struct ScopedWaveSkew {
    bool prev;
    explicit ScopedWaveSkew(bool on) : prev(g_wave_skew) { g_wave_skew = on; }
    ~ScopedWaveSkew() { g_wave_skew = prev; }
};

}  // namespace

hipError_t mock_hip_malloc(void** p, size_t n) {
    ++g_total_alloc_calls;
    if (g_fail_hip_malloc.load(std::memory_order_relaxed)) {
        *p = nullptr;
        return 2;
    }
    void* mem = std::calloc(n ? n : 1, 1);
    if (!mem) return 2;
    {
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        g_allocs[mem] = n;
    }
    *p = mem;
    return hipSuccess;
}

hipError_t mock_hip_memset(void* p, int v, size_t n) {
    if (p) std::memset(p, v, n);
    return hipSuccess;
}

hipError_t mock_hip_free(void* p) {
    if (!p) return hipSuccess;
    {
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        auto it = g_allocs.find(p);
        if (it == g_allocs.end()) {
            std::fprintf(stderr, "mock_hip_free: double/unknown free %p\n", p);
            std::abort();
        }
        g_allocs.erase(it);
    }
    std::free(p);
    return hipSuccess;
}

static size_t mock_live_alloc_count() {
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    return g_allocs.size();
}

static bool mock_all_allocs_zeroed() {
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    for (const auto& [ptr, sz] : g_allocs) {
        const unsigned char* b = (const unsigned char*)ptr;
        for (size_t i = 0; i < sz; ++i)
            if (b[i] != 0) return false;
    }
    return true;
}

/* ---- Multi-threaded ASan-aware SIMT fiber runtime -------------------------------------------- */
extern "C" void emu_switch(void** save_sp, void* new_sp);
asm(R"(
.text
.globl emu_switch
.type emu_switch,@function
emu_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
)");

namespace {

constexpr size_t kStack = 64 * 1024;
struct Fiber {
    void* sp = nullptr;
    std::unique_ptr<char[]> stack;
    EmuIdx tid{};
    bool done = false;
    int waiting = 0;
    unsigned wait_gen = 0;
    void* fake = nullptr;
};

struct Sched {
    std::vector<Fiber> f;
    void* main_sp = nullptr;
    const void* main_bottom = nullptr;
    size_t main_size = 0;
    int cur = -1, nthreads = 0;
    EmuIdx bid{}, bdim{}, gdim{};
    void (*body)(void*) = nullptr;
    void* ctx = nullptr;
    int arrive = 0;
    unsigned gen = 0;
    int or_acc[3] = {};
    int warrive[64] = {};
    unsigned wgen[64] = {};
    int slot[64][2][32] = {};
    int tag[64][2][32] = {};
    unsigned xparity[1024] = {};
    int walive[64] = {};
    unsigned wdone[64] = {};
    unsigned xchecked[64][2] = {};
    int g_wmma_pending[64] = {};
    unsigned g_absent[64] = {};
    uint64_t progress = 0;
    short wa[64][2][32][8]{};
    short wb[64][2][32][8]{};
    uint8_t qa[64][2][32][8]{};
    uint8_t qb[64][2][32][8]{};
};

thread_local Sched S;

bool is_fiber_runnable(int t) {
    const Fiber& f = S.f[t];
    if (f.done) return false;
    if (f.waiting == 1) return f.wait_gen != S.gen;
    if (f.waiting == 2) return f.wait_gen != S.wgen[f.tid.x >> 5];
    return true;
}

/* Reverse-wave resume order (Wave 3 -> Wave 2 -> Wave 1 -> Wave 0) where each wave runs to its
 * next block barrier or completion before lower waves resume, exposing inter-wave LDS WAR races. */
int pick_skewed_fiber(int cur_t) {
    const int nwaves = (S.nthreads + 31) >> 5;
    const int cur_w = (cur_t >= 0) ? (cur_t >> 5) : -1;
    const int cur_l = (cur_t >= 0) ? (cur_t & 31) : -1;
    for (int w = nwaves - 1; w >= 0; --w) {
        const int base = w << 5;
        const int lim = std::min(32, S.nthreads - base);
        const int start = (w == cur_w) ? (cur_l + 1) : 0;
        for (int off = 0; off < lim; ++off) {
            const int l = (start + off) % lim;
            const int t = base + l;
            if (t != cur_t && is_fiber_runnable(t)) return t;
        }
    }
    return -1;
}

void yield_fiber() {
    Fiber& me = S.f[S.cur];
    if (g_wave_skew) {
        const int nxt = pick_skewed_fiber(S.cur);
        if (nxt >= 0) {
            const int prev = S.cur;
            S.cur = nxt;
            __sanitizer_start_switch_fiber(&S.f[prev].fake, S.f[nxt].stack.get(), kStack);
            emu_switch(&me.sp, S.f[nxt].sp);
            __sanitizer_finish_switch_fiber(S.f[prev].fake, nullptr, nullptr);
            return;
        }
    } else {
        for (int t = S.cur + 1; t < S.nthreads; ++t) {
            if (!S.f[t].done) {
                const int prev = S.cur;
                S.cur = t;
                __sanitizer_start_switch_fiber(&S.f[prev].fake, S.f[t].stack.get(), kStack);
                emu_switch(&me.sp, S.f[t].sp);
                __sanitizer_finish_switch_fiber(S.f[prev].fake, nullptr, nullptr);
                return;
            }
        }
    }
    const int prev = S.cur;
    __sanitizer_start_switch_fiber(&S.f[prev].fake, S.main_bottom, S.main_size);
    emu_switch(&me.sp, S.main_sp);
    __sanitizer_finish_switch_fiber(S.f[prev].fake, nullptr, nullptr);
}

extern "C" void emu_trampoline() {
    __sanitizer_finish_switch_fiber(S.f[S.cur].fake, &S.main_bottom, &S.main_size);
    S.body(S.ctx);
    const int me_idx = S.cur;
    Fiber& me = S.f[me_idx];
    me.done = true;
    const int w = (int)me.tid.x >> 5;
    --S.walive[w];
    S.wdone[w] |= 1u << ((int)me.tid.x & 31);
    ++S.progress;
    if (S.warrive[w] > 0 && S.warrive[w] == S.walive[w]) {
        if (S.g_wmma_pending[w]) {
            std::fprintf(stderr, "DEADLOCK/WMMA partial wave\n");
            std::abort();
        }
        S.g_absent[w] = S.wdone[w];
        S.warrive[w] = 0;
        ++S.wgen[w];
    }
    int nxt = -1;
    if (g_wave_skew) {
        nxt = pick_skewed_fiber(me_idx);
    } else {
        for (int t = me_idx + 1; t < S.nthreads; ++t)
            if (!S.f[t].done) { nxt = t; break; }
    }
    if (nxt >= 0) {
        S.cur = nxt;
        __sanitizer_start_switch_fiber(nullptr, S.f[nxt].stack.get(), kStack);
        emu_switch(&me.sp, S.f[nxt].sp);
    } else {
        __sanitizer_start_switch_fiber(nullptr, S.main_bottom, S.main_size);
        emu_switch(&me.sp, S.main_sp);
    }
    std::abort();
}

asm(R"(
.text
.globl emu_entry
.type emu_entry,@function
emu_entry:
    andq $-16, %rsp
    call emu_trampoline
    ud2
)");
extern "C" void emu_entry();

void wave_barrier(int w) {
    Fiber& me = S.f[S.cur];
    const unsigned g = S.wgen[w];
    ++S.progress;
    if (++S.warrive[w] == S.walive[w]) {
        S.g_absent[w] = S.wdone[w];
        S.warrive[w] = 0;
        ++S.wgen[w];
        S.g_wmma_pending[w] = 0;
        return;
    }
    me.waiting = 2;
    me.wait_gen = g;
    while (S.wgen[w] == g) yield_fiber();
    me.waiting = 0;
}

enum { kOpBpermute = 1 << 24, kOpReadlane = 2 << 24, kOpBallot = 3 << 24, kOpDpp = 4 << 24,
       kOpPermlanex16 = 5 << 24 };

const int* exchange(int v, int* lane, int tag) {
    const int t = (int)S.f[S.cur].tid.x, w = t >> 5;
    const unsigned par = S.xparity[t]++ & 1u;
    *lane = t & 31;
    S.slot[w][par][*lane] = v;
    S.tag[w][par][*lane] = tag;
    wave_barrier(w);
    if (S.xchecked[w][par] == S.wgen[w]) return S.slot[w][par];
    S.xchecked[w][par] = S.wgen[w];
    for (int i = 0; i < 32; ++i) {
        if ((S.g_absent[w] >> i) & 1u) {
            S.slot[w][par][i] = 0x7fbadbad;
            continue;
        }
        if (S.tag[w][par][i] != tag) {
            std::fprintf(stderr, "DIVERGENCE wave %d lane %d vs %d\n", w, *lane, i);
            std::abort();
        }
    }
    return S.slot[w][par];
}

void run_single_block(dim3 grid, dim3 block, EmuIdx bid, void (*body)(void*), void* ctx) {
    const int n = (int)(block.x * block.y * block.z);
    S.body = body;
    S.ctx = ctx;
    S.nthreads = n;
    S.bdim = EmuIdx{ block.x, block.y, block.z };
    S.gdim = EmuIdx{ grid.x, grid.y, grid.z };
    S.bid = bid;
    S.f.resize(n);
    for (auto& f : S.f) if (!f.stack) f.stack.reset(new char[kStack]);
    S.arrive = 0;
    S.gen = 0;
    for (int& a : S.or_acc) a = 0;
    for (int w = 0; w < 64; ++w) {
        S.warrive[w] = 0;
        S.wgen[w] = 0;
        S.g_wmma_pending[w] = 0;
        S.g_absent[w] = 0;
        S.walive[w] = std::max(0, std::min(32, n - 32 * w));
        S.wdone[w] = 0;
        S.xchecked[w][0] = S.xchecked[w][1] = ~0u;
    }
    for (int t = 0; t < n; ++t) {
        Fiber& f = S.f[t];
        f.done = false;
        f.waiting = 0;
        f.wait_gen = 0;
        f.fake = nullptr;
        f.tid = EmuIdx{ (unsigned)t, 0, 0 };
        S.xparity[t] = 0;
        void** top = (void**)(f.stack.get() + kStack - 64);
        *--top = (void*)&emu_entry;
        for (int r = 0; r < 6; ++r) *--top = nullptr;
        f.sp = top;
    }
    int live = n;
    while (live > 0) {
        const int live_before = live;
        const uint64_t p0 = S.progress;
        int first = -1;
        if (g_wave_skew) {
            first = pick_skewed_fiber(-1);
        } else {
            for (int t = 0; t < n; ++t) {
                if (!S.f[t].done) { first = t; break; }
            }
        }
        if (first < 0) {
            live = 0;
            for (int t = 0; t < n; ++t) live += !S.f[t].done;
            if (live > 0) {
                std::fprintf(stderr, "DEADLOCK in block (%u,%u,%u)\n", bid.x, bid.y, bid.z);
                std::abort();
            }
            break;
        }
        S.cur = first;
        void* fake = nullptr;
        __sanitizer_start_switch_fiber(&fake, S.f[first].stack.get(), kStack);
        emu_switch(&S.main_sp, S.f[first].sp);
        __sanitizer_finish_switch_fiber(fake, nullptr, nullptr);
        S.cur = -1;
        live = 0;
        for (int t = 0; t < n; ++t) live += !S.f[t].done;
        if (live > 0 && S.progress == p0 && live == live_before) {
            std::fprintf(stderr, "DEADLOCK in block (%u,%u,%u)\n", bid.x, bid.y, bid.z);
            std::abort();
        }
    }
}

}  // namespace

const char* emu_last_kernel = "";
EmuIdx& emu_thread_idx() { return S.f[S.cur].tid; }
EmuIdx& emu_block_idx() { return S.bid; }
EmuIdx& emu_block_dim() { return S.bdim; }
EmuIdx& emu_grid_dim() { return S.gdim; }

void __syncthreads() {
    Fiber& me = S.f[S.cur];
    const unsigned g = S.gen;
    ++S.progress;
    if (++S.arrive == S.nthreads) {
        S.arrive = 0;
        S.or_acc[(g + 1) % 3] = 0;
        ++S.gen;
        if (g_wave_skew && pick_skewed_fiber(S.cur) >= 0) {
            me.waiting = 0;
            yield_fiber();
        }
        return;
    }
    me.waiting = 1;
    me.wait_gen = g;
    while (S.gen == g) yield_fiber();
    me.waiting = 0;
}

int __syncthreads_or(int p) {
    const unsigned g = S.gen;
    if (p) S.or_acc[g % 3] = 1;
    __syncthreads();
    return S.or_acc[g % 3];
}

int emu_bpermute(int addr, int v) {
    int l;
    return exchange(v, &l, kOpBpermute)[(addr >> 2) & 31];
}
int emu_readlane(int v, int lane) {
    int l;
    return exchange(v, &l, kOpReadlane | (lane & 31))[lane & 31];
}
unsigned emu_ballot(bool p) {
    int l;
    const int* s = exchange(p ? 1 : 0, &l, kOpBallot);
    unsigned m = 0;
    for (int i = 0; i < 32; ++i) m |= (unsigned)(s[i] & 1) << i;
    return m;
}
int emu_update_dpp(int old, int src, int ctrl, int row_mask, int bank_mask, bool bound_ctrl) {
    (void)row_mask;
    (void)bank_mask;
    int l;
    const int* s = exchange(src, &l, kOpDpp | (ctrl & 0xffff));
    const int r = l & 15, k = ctrl & 15;
    int from;
    if (ctrl >= 0x100 && ctrl < 0x110) from = r + k < 16 ? l + k : -1;
    else if (ctrl >= 0x110 && ctrl < 0x120) from = r - k >= 0 ? l - k : -1;
    else if (ctrl >= 0x160 && ctrl < 0x170) from = (l & 16) | (r ^ k);
    else { std::abort(); }
    return from < 0 ? (bound_ctrl ? 0 : old) : s[from];
}
int emu_permlanex16(int, int src, unsigned sel_lo, unsigned sel_hi, bool, bool) {
    int l;
    const int* s = exchange(src, &l, kOpPermlanex16);
    const int r = l & 15;
    const unsigned sel = (r < 8 ? sel_lo >> (4 * r) : sel_hi >> (4 * (r - 8))) & 15u;
    return s[(16 - (l & 16)) | (int)sel];
}
int emu_cvt_pk_fp8(float a, float b, int old, bool hi) {
    const unsigned pk = (unsigned)rad_f32_to_fp8e4m3(a) | ((unsigned)rad_f32_to_fp8e4m3(b) << 8);
    const unsigned o = (unsigned)old;
    return (int)(hi ? ((o & 0xffffu) | (pk << 16)) : ((o & 0xffff0000u) | pk));
}
emu_v8f emu_wmma_bf16(emu_v8s a, emu_v8s b, emu_v8f c) {
    const int t = (int)S.f[S.cur].tid.x, w = t >> 5, l = t & 31;
    const unsigned par = S.xparity[t]++ & 1u;
    for (int e = 0; e < 8; ++e) {
        S.wa[w][par][l][e] = a[e];
        S.wb[w][par][l][e] = b[e];
    }
    S.g_wmma_pending[w] = 1;
    if (S.walive[w] != 32) std::abort();
    wave_barrier(w);
    const int N = l & 15, h = l >> 4;
    alignas(16) float at[16][8];
    float bt[16];
    for (int k = 0; k < 16; ++k) {
        const int sl = 16 * (k >> 3), el = k & 7;
        bt[k] = rad_bf16_to_f32((uint16_t)S.wb[w][par][N + sl][el]);
        for (int e = 0; e < 8; ++e) at[k][e] = rad_bf16_to_f32((uint16_t)S.wa[w][par][8 * h + e + sl][el]);
    }
    __m128 lo = _mm_setr_ps(c[0], c[1], c[2], c[3]), hi = _mm_setr_ps(c[4], c[5], c[6], c[7]);
    for (int k = 0; k < 16; ++k) {
        const __m128 bk = _mm_set1_ps(bt[k]);
        lo = _mm_add_ps(lo, _mm_mul_ps(_mm_load_ps(at[k]), bk));
        hi = _mm_add_ps(hi, _mm_mul_ps(_mm_load_ps(at[k] + 4), bk));
    }
    alignas(16) float out[8];
    _mm_store_ps(out, lo);
    _mm_store_ps(out + 4, hi);
    emu_v8f d;
    for (int e = 0; e < 8; ++e) d[e] = out[e];
    return d;
}
emu_v8f emu_wmma_f16(emu_v8h, emu_v8h, emu_v8f c) { return c; }
emu_v8f emu_wmma_fp8(emu_v2i, emu_v2i, emu_v8f c) { return c; }
emu_v8i emu_wmma_iu8(bool, emu_v2i, bool, emu_v2i, emu_v8i c, bool) { return c; }
emu_v8s emu_load_tr_b128(const void*) { std::abort(); }
emu_v2f emu_cvt_pk_f32_fp8(int w, bool hi) {
    const unsigned u = (unsigned)w >> (hi ? 16 : 0);
    emu_v2f r;
    r[0] = rad_fp8e4m3_to_f32((uint8_t)(u & 0xffu));
    r[1] = rad_fp8e4m3_to_f32((uint8_t)((u >> 8) & 0xffu));
    return r;
}

void emu_run_grid(dim3 grid, dim3 block, void (*body)(void*), void* ctx, size_t dyn_lds) {
    (void)dyn_lds;
    {
        std::lock_guard<std::mutex> lk(g_launch_mu);
        g_launches.push_back(LaunchRec{ emu_last_kernel ? emu_last_kernel : "", grid, block });
    }
    std::vector<EmuIdx> bids;
    bids.reserve((size_t)grid.x * grid.y * grid.z);
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx)
                bids.push_back(EmuIdx{ bx, by, bz });

    if (g_block_order == BlockOrder::Reverse) {
        std::reverse(bids.begin(), bids.end());
    } else if (g_block_order == BlockOrder::Shuffled) {
        std::mt19937 rng(g_order_seed++);
        std::shuffle(bids.begin(), bids.end(), rng);
    } else if (g_block_order == BlockOrder::EmptyLast) {
        /* Push bz == 0 (or last z) deliberately to finish last. */
        std::reverse(bids.begin(), bids.end());
    }

    if (!g_concurrent_blocks || bids.size() <= 1) {
        for (const EmuIdx& bid : bids) run_single_block(grid, block, bid, body, ctx);
        return;
    }

    /* Run blocks concurrently on OS threads; stagger the final block slightly when EmptyLast is
     * active to exercise out-of-order atomic arrival deterministically. */
    const size_t nblk = bids.size();
    const size_t nworkers = std::min<size_t>(nblk, 24);
    std::atomic<size_t> next{ 0 };
    std::vector<std::thread> threads;
    threads.reserve(nworkers);
    for (size_t w = 0; w < nworkers; ++w) {
        threads.emplace_back([&, w]() {
            for (;;) {
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= nblk) break;
                if (g_block_order == BlockOrder::EmptyLast && idx + 1 == nblk)
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                else if (w & 1)
                    std::this_thread::yield();
                run_single_block(grid, block, bids[idx], body, ctx);
            }
        });
    }
    for (auto& t : threads) t.join();
}

/* ---- Helpers & test fixtures ----------------------------------------------------------------- */
namespace {

int g_fail = 0;
void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_fail;
    }
}

uint16_t bf(float v) { return rad_f32_to_bf16(v); }
float fb(uint16_t v) { return rad_bf16_to_f32(v); }

RadTensor tens(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[(size_t)i];
        t.stride[i] = st;
        st *= shape[(size_t)i];
    }
    return t;
}

RadParam pi(const char* k, long long v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}
RadParam pf(const char* k, double v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}
RadParam ps(const char* k, const char* v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

/* ---- L11 (G-3h) Tests ------------------------------------------------------------------------ */
constexpr int L = 512, R = 64, W = L + R, kRow8 = L + 4 * (L / 128) + 2 * R;

struct MlaProblem {
    int heads = 8, bs = 4, window = 0, pages = 0, blocks = 0;
    std::vector<int> qlen, ctx, bt, used, cu, sel_bt, sel_len;
    int sel_blocks = 0;
    std::vector<uint16_t> q, qr, kv;
    std::vector<uint8_t> kv8;
    std::vector<float> sinks;
    bool i8 = false, rot = false;
    int rows() const { return cu.empty() ? 0 : cu.back(); }
};

void make_mla(MlaProblem& p, std::vector<int> qlen, std::vector<int> ctx, int heads, int bs,
              int window, bool holes, std::mt19937& rng) {
    p.heads = heads;
    p.bs = bs;
    p.window = window;
    p.qlen = qlen;
    p.ctx = ctx;
    const int S = (int)qlen.size();
    p.blocks = 1;
    int total = 0;
    for (int s = 0; s < S; ++s) {
        p.blocks = std::max(p.blocks, (ctx[s] + bs - 1) / bs);
        total += (ctx[s] + bs - 1) / bs;
    }
    p.pages = std::max(total, 1) + 3;
    std::vector<int> order(p.pages);
    for (int i = 0; i < p.pages; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    p.bt.assign((size_t)S * p.blocks, -1);
    int next = 0;
    for (int s = 0; s < S; ++s)
        for (int b = 0; b < (ctx[s] + bs - 1) / bs; ++b) p.bt[(size_t)s * p.blocks + b] = order[next++];
    if (holes)
        for (int s = 0; s < S; ++s) {
            const int nb = (ctx[s] + bs - 1) / bs;
            if (nb > 3) p.bt[(size_t)s * p.blocks + 1] = -1;
            if (nb > 6) p.bt[(size_t)s * p.blocks + nb - 3] = p.pages + 5;
        }
    p.used = ctx;
    p.cu.assign(S + 1, 0);
    for (int s = 0; s < S; ++s) p.cu[s + 1] = p.cu[s] + qlen[s];
    const int M = p.rows();
    std::normal_distribution<float> nrm(0.f, 1.f);
    p.q.resize((size_t)M * heads * L);
    p.qr.resize((size_t)M * heads * R);
    p.kv.resize((size_t)p.pages * bs * W);
    for (auto& v : p.q) v = bf(0.5f * nrm(rng));
    for (auto& v : p.qr) v = bf(0.5f * nrm(rng));
    for (auto& v : p.kv) v = bf(nrm(rng));
    p.sinks.resize(heads);
    for (int h = 0; h < heads; ++h) p.sinks[h] = (h % 3 == 0 ? 3.f : -2.f) + 0.05f * h;

    const int M_tot = p.rows();
    p.sel_blocks = p.blocks;
    p.sel_bt.assign((size_t)M_tot * p.blocks, -1);
    p.sel_len.assign(M_tot, 0);
    for (int s = 0; s < S; ++s)
        for (int i = 0; i < p.qlen[s]; ++i) {
            const int r = p.cu[s] + i;
            std::copy(p.bt.begin() + (size_t)s * p.blocks, p.bt.begin() + (size_t)(s + 1) * p.blocks,
                      p.sel_bt.begin() + (size_t)r * p.blocks);
            p.sel_len[r] = std::max(0, p.used[s] - p.qlen[s] + i + 1);
        }
}

void make_i8(MlaProblem& p) {
    p.kv8.assign((size_t)p.pages * p.bs * kRow8, 0);
    const size_t nrows = (size_t)p.pages * p.bs;
    for (size_t row = 0; row < nrows; ++row) {
        uint16_t* const b = &p.kv[row * W];
        uint8_t* const d = &p.kv8[row * kRow8];
        float* const sc = (float*)(d + 512);
        uint16_t* const rp = (uint16_t*)(d + 512 + 4 * (L / 128));
        for (int c = 0; c < R; ++c) rp[c] = b[L + c];
        for (int blk = 0; blk < L / 128; ++blk) {
            float amax = 0;
            for (int c = 0; c < 128; ++c) amax = std::max(amax, std::fabs(fb(b[blk * 128 + c])));
            const float qs = amax > 0 ? amax / 127.0f : 1.0f;
            sc[blk] = qs;
            for (int c = 0; c < 128; ++c) {
                const double x = (double)fb(b[blk * 128 + c]) / (double)qs;
                const int8_t code = (int8_t)std::lrint(std::fmax(-127.0, std::fmin(127.0, x)));
                d[blk * 128 + c] = (uint8_t)code;
                b[blk * 128 + c] = bf(qs * (float)code);
            }
        }
    }
    p.i8 = true;
}

int run_mla(const MlaProblem& p, bool sel, int form, std::vector<uint16_t>& out, RadStream stream,
            int hg = 0, const std::vector<int>* rpos = nullptr, bool imrope = false,
            bool dirty_scratch = true) {
    const int M = p.rows();
    if ((int)out.size() != M * p.heads * L) out.assign((size_t)M * p.heads * L, 0xffff);
    auto& P = const_cast<MlaProblem&>(p);
    std::vector<RadTensor> t;
    t.push_back(tens(P.q.data(), RAD_BF16, { M, p.heads, L }));
    t.push_back(tens(P.qr.data(), RAD_BF16, { M, p.heads, R }));
    t.push_back(p.i8 ? tens(P.kv8.data(), RAD_I8, { p.pages, 1, p.bs, kRow8 })
                     : tens(P.kv.data(), RAD_BF16, { p.pages, 1, p.bs, W }));
    std::vector<RadParam> params = {
        pi("M", M), pi("heads", p.heads), pi("latent_dim", L), pi("rope_dim", R),
        pi("block_size", p.bs), pf("scale", 0.0625), pi("stable", 1),
    };
    if (sel) {
        t.push_back(tens(P.sel_bt.data(), RAD_I32, { M, p.sel_blocks }));
        t.push_back(tens(P.sel_len.data(), RAD_I32, { M }));
        params.push_back(pi("blocks", p.sel_blocks));
    } else {
        t.push_back(tens(P.bt.data(), RAD_I32, { (int64_t)p.qlen.size(), p.blocks }));
        t.push_back(tens(P.used.data(), RAD_I32, { (int64_t)p.used.size() }));
        t.push_back(tens(P.cu.data(), RAD_I32, { (int64_t)p.cu.size() }));
        params.push_back(pi("window", p.window));
    }
    if (p.i8) params.push_back(ps("kv_dtype", "i8"));
    if (p.rot) params.push_back(ps("kv_rot", "wht128"));
    if (hg) params.push_back(pi("hg", hg));
    if (rpos) {
        params.push_back(pf("rope_theta", 10000.0));
        params.push_back(pf("rope_scale", 1.0));
        params.push_back(ps("rope_mode", imrope ? "imrope_gptj" : "gptj"));
        if (imrope) params.push_back(ps("rope_sections", "11 10 11"));
    }
    t.push_back(tens(P.sinks.data(), RAD_F32, { p.heads }));
    t.push_back(tens(out.data(), RAD_BF16, { M, p.heads, L }));
    if (rpos) {
        t.push_back(imrope ? tens(const_cast<int*>(rpos->data()), RAD_I32, { 3, M })
                           : tens(const_cast<int*>(rpos->data()), RAD_I32, { M }));
    }
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = params.data();
    a.n_p = (int)params.size();
    const int64_t need =
        sel ? r4d_rad_mla_attn_sel_sink_scratch(&a) : r4d_rad_mla_attn_paged_sink_scratch(&a);
    std::vector<char> scratch((size_t)need + 16);
    a.scratch = scratch.data() + ((16 - ((uintptr_t)scratch.data() & 15)) & 15);
    a.scratch_bytes = need;
    if (dirty_scratch && need > 0) {
        uint32_t* w = (uint32_t*)a.scratch;
        for (int64_t i = 0; i < need / 4; ++i) w[i] = (i & 1) ? 0x7fc00000u : 0xdeadbeefu;
    }
    {
        std::lock_guard<std::mutex> lk(g_launch_mu);
        g_launches.clear();
    }
    r4d_mla_sink_pin_form(form);
    const int rc = sel ? r4d_rad_mla_attn_sel_sink(&a, stream)
                       : r4d_rad_mla_attn_paged_sink(&a, stream);
    r4d_mla_sink_pin_form(0);
    return rc;
}

void test_l11() {
    std::mt19937 rng(20261201);
    const RadStream s1 = (RadStream)(uintptr_t)0x1111;
    const RadStream s2 = (RadStream)(uintptr_t)0x2222;

    /* 1. Launch counts, keyed_block reuse, ctr == nullptr fallback, and rad_plugin_freed. */
    {
        MlaProblem p;
        make_mla(p, { 3 }, { 260 }, 16, 4, 512, false, rng);
        std::vector<uint16_t> o1((size_t)3 * 16 * L, 0), o2((size_t)3 * 16 * L, 0);
        const int a0 = g_total_alloc_calls.load();
        check(run_mla(p, false, 0, o1, s1) == RAD_OK, "L11 M=3 launch ok");
        check(g_launches.size() == 1 && g_launches[0].name.find("mla_sink_rows") != std::string::npos,
              "L11 M=3 emits exactly 1 launch (no merge_sink)");
        check(mock_live_alloc_count() == 1, "L11 keyed_block allocated 1 block");
        check(mock_all_allocs_zeroed(), "L11 counter reset to 0 after launch");

        /* Same (stream, out) reuses existing ctr with 0 new allocations. */
        const int a1 = g_total_alloc_calls.load();
        check(run_mla(p, false, 0, o1, s1) == RAD_OK, "L11 M=3 repeat ok");
        check(g_total_alloc_calls.load() == a1 && mock_live_alloc_count() == 1,
              "L11 repeated (stream, out) reuses ctr");
        check(mock_all_allocs_zeroed(), "L11 counter reset to 0 after repeat");

        /* Different stream or different out gets a distinct ctr. */
        check(run_mla(p, false, 0, o1, s2) == RAD_OK, "L11 distinct stream ok");
        check(mock_live_alloc_count() == 2, "L11 distinct stream gets distinct ctr");
        check(run_mla(p, false, 0, o2, s1) == RAD_OK, "L11 distinct out ok");
        check(mock_live_alloc_count() == 3, "L11 distinct out gets distinct ctr");

        /* ctr == nullptr fallback emits 2 launches and gives identical bytes. */
        std::vector<uint16_t> o_fb((size_t)3 * 16 * L, 0);
        g_fail_hip_malloc = true;
        check(run_mla(p, false, 0, o_fb, (RadStream)(uintptr_t)0x3333) == RAD_OK,
              "L11 ctr==nullptr fallback ok");
        g_fail_hip_malloc = false;
        check(g_launches.size() == 2 && g_launches[1].name.find("merge_sink") != std::string::npos,
              "L11 ctr==nullptr falls back to 2 launches (mla_sink_rows + merge_sink)");
        check(o1 == o_fb, "L11 fused matches 2-kernel fallback bit-for-bit");

        /* Free via rad_plugin_freed: o1 and o2 freed -> 0 live allocs. */
        rad_plugin_freed(o1.data(), (int64_t)(o1.size() * sizeof(uint16_t)));
        check(mock_live_alloc_count() == 1, "L11 rad_plugin_freed frees matching out blocks");
        rad_plugin_freed(o2.data(), (int64_t)(o2.size() * sizeof(uint16_t)));
        check(mock_live_alloc_count() == 0 && a0 >= 0, "L11 0 leaks after rad_plugin_freed");
    }

    /* 2. M = 7 uses 2 launches and M = 6 uses 1 launch; verify parity across all configurations. */
    for (int heads : { 8, 16, 24, 32, 64 }) {
        for (int rows : { 1, 6, 7 }) {
            for (bool sel : { false, true }) {
                for (bool rot : { false, true }) {
                    for (int window : { 0, 512 }) {
                        if (sel && window != 0) continue;
                        if (heads == 24 && window == 512 && !sel && rows == 6) {
                            /* include partial head group + empty slots */
                        } else if (heads != 8 && heads != 24 && heads != 64 && rows != 6) {
                            continue;
                        }
                        MlaProblem p;
                        std::vector<int> qlen = rows == 6 ? std::vector<int>{ 2, 2, 2 }
                                                          : std::vector<int>{ rows };
                        std::vector<int> ctx = rows == 6 ? std::vector<int>{ 10, 520, 0 }
                                                         : std::vector<int>{ 530 };
                        make_mla(p, qlen, ctx, heads, 4, window, true, rng);
                        if (sel && rows == 6) p.sel_len = { 0, 5, 77, 0, 200, 1 };
                        p.rot = rot;
                        if (rot) make_i8(p);

                        g_block_order = (rows == 6) ? BlockOrder::EmptyLast : BlockOrder::Shuffled;
                        std::vector<uint16_t> out_rule, out_fused, out_2k;
                        check(run_mla(p, sel, 0, out_rule, s1) == RAD_OK, "L11 rule ok");
                        if (rows <= 6) {
                            check(g_launches.size() == 1, "L11 M<=6 1 launch");
                        } else {
                            check(g_launches.size() == 2, "L11 M>=7 2 launches");
                        }
                        check(mock_all_allocs_zeroed(), "L11 ctr zeroed");

                        check(run_mla(p, sel, 6, out_fused, s1) == RAD_OK, "L11 fused ok");
                        check(out_rule == out_fused,
                              "L11 == fused bit-exact H=" + std::to_string(heads) +
                                  " M=" + std::to_string(rows) + (sel ? " sel" : " paged") +
                                  (rot ? " i8/wht128" : " bf16") + " w=" + std::to_string(window));

                        g_fail_hip_malloc = true;
                        check(run_mla(p, sel, 0, out_2k, (RadStream)(uintptr_t)0x9999) == RAD_OK,
                              "L11 2-kernel ok");
                        g_fail_hip_malloc = false;
                        check(out_rule == out_2k, "L11 == 2-kernel merge_sink bit-exact");

                        if (heads > 16) {
                            for (int hg : { 1, 2, 4 }) {
                                if (heads <= 16 * (hg / 2)) continue;
                                std::vector<uint16_t> out_hg;
                                check(run_mla(p, sel, 0, out_hg, s1, hg) == RAD_OK &&
                                          out_hg == out_rule,
                                      "L11 HG=" + std::to_string(hg) + " bit-exact");
                                rad_plugin_freed(out_hg.data(),
                                                 (int64_t)(out_hg.size() * sizeof(uint16_t)));
                            }
                        }
                        rad_plugin_freed(out_rule.data(),
                                         (int64_t)(out_rule.size() * sizeof(uint16_t)));
                    }
                }
            }
        }
    }

    /* 3. 42 simulated layers x 3 steps reusing same (stream, out) + dirty scratch + rope_pos. */
    {
        MlaProblem p;
        make_mla(p, { 2, 1, 3 }, { 530, 12, 600 }, 32, 4, 512, true, rng);
        p.rot = true;
        make_i8(p);
        std::vector<int> rpos(3 * 6);
        for (int i = 0; i < 18; ++i) rpos[i] = 100 + 7 * i;
        std::vector<uint16_t> out((size_t)6 * 32 * L, 0), want;
        check(run_mla(p, false, 6, want, s1, 0, &rpos, true) == RAD_OK, "L11 42-layer ref");
        for (int step = 0; step < 3; ++step) {
            for (int layer = 0; layer < 42; ++layer) {
                g_block_order = (layer & 1) ? BlockOrder::Reverse : BlockOrder::Shuffled;
                check(run_mla(p, false, 0, out, s1, 0, &rpos, true, true) == RAD_OK,
                      "L11 42-layer step launch");
                check(out == want, "L11 42-layer step parity");
                check(mock_all_allocs_zeroed(), "L11 42-layer ctr zeroed");
            }
        }
        rad_plugin_freed(out.data(), (int64_t)(out.size() * sizeof(uint16_t)));
        check(mock_live_alloc_count() == 0, "L11 42-layer 0 leaks");
    }

    /* 4. WAVE_SKEW (reverse-wave resume order) regression for L11 paged & sel. */
    {
        ScopedWaveSkew skew(true);
        for (bool sel : { false, true }) {
            for (bool rot : { false, true }) {
                MlaProblem p;
                make_mla(p, { 2, 1, 3 }, { 530, 0, 600 }, 24, 4, sel ? 0 : 512, true, rng);
                if (sel) p.sel_len = { 0, 5, 77, 0, 200, 1 };
                p.rot = rot;
                if (rot) make_i8(p);

                g_block_order = BlockOrder::EmptyLast;
                std::vector<uint16_t> out_skew, out_2k;
                check(run_mla(p, sel, 0, out_skew, s1) == RAD_OK, "L11 WAVE_SKEW launch ok");
                check(g_launches.size() == 1, "L11 WAVE_SKEW 1 launch");
                check(mock_all_allocs_zeroed(), "L11 WAVE_SKEW ctr zeroed");

                g_fail_hip_malloc = true;
                check(run_mla(p, sel, 0, out_2k, (RadStream)(uintptr_t)0x9999) == RAD_OK,
                      "L11 WAVE_SKEW 2-kernel ok");
                g_fail_hip_malloc = false;
                check(out_skew == out_2k,
                      std::string("L11 WAVE_SKEW == 2-kernel bit-exact") +
                          (sel ? " sel" : " paged") + (rot ? " i8/wht128" : " bf16"));
                rad_plugin_freed(out_skew.data(), (int64_t)(out_skew.size() * sizeof(uint16_t)));
                check(mock_live_alloc_count() == 0, "L11 WAVE_SKEW 0 leaks");
            }
        }
    }
    std::printf("L11 host ASan+UBSan multi-threaded parity tests passed.\n");
    std::fflush(stdout);
}

/* ---- F26 (qsa_norm_work_pool_tail*) Tests ---------------------------------------------------- */
constexpr int kN = 128, kRatio = 4;

void host_rmsnorm(const uint16_t* x, const void* w, bool w_bf16, uint16_t* y, int T, float eps) {
    for (int m = 0; m < T; ++m) {
        const uint16_t* xr = x + (size_t)m * kN;
        uint16_t* yr = y + (size_t)m * kN;
        float wsum[4] = { 0, 0, 0, 0 };
        for (int c = 0; c < kN; ++c) {
            const float v = fb(xr[c]);
            wsum[c >> 5] += v * v;
        }
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float s = 1.0f / std::sqrt(ss / (float)kN + eps);
        for (int c = 0; c < kN; ++c) {
            const float g = w_bf16 ? fb(((const uint16_t*)w)[c]) : ((const float*)w)[c];
            yr[c] = bf(fb(xr[c]) * s * g);
        }
    }
}

enum class F26Prec { Bf16, Fp8, I8 };

void check_f26_case(const std::string& tag, int seqs, int ring, int slots, int pages, int rd,
                    std::vector<int> qlen, std::vector<int> p0, std::vector<int> slot,
                    bool imrope, F26Prec prec, bool key_gain_bf16, std::mt19937& rng) {
    int T = 0;
    for (int q : qlen) T += q;
    const int W_work = (T + kRatio - 1) / kRatio + seqs;
    int btcols = W_work;
    for (int s = 0; s < seqs; ++s)
        btcols = std::max(btcols, (p0[s] + qlen[s] + kRatio) / kRatio + 1);
    pages = std::max(pages, seqs * btcols + 2);

    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> k((size_t)T * kN), k_orig, knorm((size_t)T * kN);
    for (auto& v : k) v = bf(nrm(rng));
    k_orig = k;

    std::vector<int32_t> pos(T), cu(seqs + 1), sidx(seqs), bt((size_t)seqs * btcols);
    int cur = 0;
    int next_pg = 0;
    for (int s = 0; s < seqs; ++s) {
        cu[s] = cur;
        for (int i = 0; i < qlen[s]; ++i) pos[cur + i] = p0[s] + i;
        cur += qlen[s];
        sidx[s] = slot[s];
        for (int b = 0; b < btcols; ++b) {
            int v = next_pg++;
            if (b == 6) v = -1;
            if (b == 7) v = pages + 3;
            bt[(size_t)s * btcols + b] = v;
        }
    }
    cu[seqs] = cur;

    std::vector<int32_t> rope(imrope ? (size_t)3 * T : 0);
    if (imrope)
        for (int j = 0; j < 3; ++j)
            for (int t = 0; t < T; ++t) rope[(size_t)j * T + t] = j * 1000 + 7 * t + 3;

    std::vector<float> wv((size_t)kN * kN), wg((size_t)kN * kN), ape((size_t)kRatio * kN), gain(kN);
    for (auto& v : wv) v = 0.25f * nrm(rng);
    for (auto& v : wg) v = 0.25f * nrm(rng);
    for (auto& v : ape) v = 0.1f * nrm(rng);
    for (auto& v : gain) v = 0.5f + 0.2f * nrm(rng);

    std::vector<float> kg_f32(kN);
    std::vector<uint16_t> kg_bf16(kN);
    for (int c = 0; c < kN; ++c) {
        kg_f32[c] = 0.8f + 0.1f * nrm(rng);
        kg_bf16[c] = bf(kg_f32[c]);
    }
    const float key_eps = 1e-5f;
    host_rmsnorm(k.data(), key_gain_bf16 ? (const void*)kg_bf16.data() : (const void*)kg_f32.data(),
                 key_gain_bf16, knorm.data(), T, key_eps);

    std::vector<uint16_t> state_init((size_t)slots * ring * kN);
    for (auto& v : state_init) v = bf(0.3f * nrm(rng));

    const bool packed_u8 = (prec != F26Prec::Bf16);
    const size_t cache_bytes =
        packed_u8 ? (size_t)pages * kRatio * 34 : (size_t)pages * kN * sizeof(uint16_t);

    /* ---- Unfused reference: rmsnorm (above) -> qsa_work -> idx_pool_gated* -> qsa_tail_store */
    std::vector<uint16_t> state_ref = state_init;
    std::vector<uint16_t> stage_ref((size_t)W_work * kRatio * kN, 0);
    std::vector<int32_t> page_ref(W_work, -99), bpos_ref((size_t)W_work * (imrope ? 3 : 1), -77),
        nc_ref(seqs, -55);
    std::vector<uint8_t> cache_ref(cache_bytes, 0x5a);

    const std::string sec_str = "0 " + std::to_string(rd / 2) + " 0";
    std::vector<RadParam> base_p = {
        pi("M", T), pi("n", kN), pi("ratio", kRatio), pi("ring", ring), pi("seqs", seqs),
        pi("work", W_work), pi("rotary_dim", rd), pf("eps", 1e-5), pf("theta", 10000.0),
        ps("mode", imrope ? "imrope_gptj" : "gptj"), pi("block_size", kRatio), ps("dtype", "bf16"),
    };
    if (imrope) base_p.push_back(ps("sections", sec_str.c_str()));

    auto make_cache_t = [&](std::vector<uint8_t>& buf) {
        return packed_u8 ? tens(buf.data(), RAD_U8, { pages, 1, kRatio, 34 })
                         : tens(buf.data(), RAD_BF16, { pages, 1, kRatio, kN / kRatio });
    };
    auto make_bpos_t = [&](std::vector<int32_t>& buf) {
        return imrope ? tens(buf.data(), RAD_I32, { W_work, 3 })
                      : tens(buf.data(), RAD_I32, { W_work });
    };

    {
        std::vector<RadTensor> tw = {
            tens(knorm.data(), RAD_BF16, { T, kN }),
            tens(pos.data(), RAD_I32, { T }),
            tens(cu.data(), RAD_I32, { seqs + 1 }),
            tens(state_ref.data(), RAD_BF16, { slots, 1, ring, kN }),
            tens(sidx.data(), RAD_I32, { seqs }),
            tens(bt.data(), RAD_I32, { seqs, btcols }),
            imrope ? tens(rope.data(), RAD_I32, { 3, T }) : RadTensor{},
            tens(stage_ref.data(), RAD_BF16, { W_work * kRatio, kN }),
            tens(page_ref.data(), RAD_I32, { W_work }),
            make_bpos_t(bpos_ref),
            tens(nc_ref.data(), RAD_I32, { seqs }),
        };
        RadArgs a{};
        a.t = tw.data();
        a.n_t = (int)tw.size();
        a.p = base_p.data();
        a.n_p = (int)base_p.size();
        check(r4d_rad_qsa_work(&a, nullptr) == RAD_OK, tag + " unfused qsa_work");
    }
    {
        std::vector<RadTensor> tp = {
            tens(stage_ref.data(), RAD_BF16, { W_work * kRatio, kN }),
            tens(wv.data(), RAD_F32, { kN, kN }),
            tens(wg.data(), RAD_F32, { kN, kN }),
            tens(ape.data(), RAD_F32, { kRatio, kN }),
            tens(gain.data(), RAD_F32, { kN }),
            make_bpos_t(bpos_ref),
            tens(page_ref.data(), RAD_I32, { W_work }),
            make_cache_t(cache_ref),
            RadTensor{},
        };
        if (packed_u8) tp.push_back(RadTensor{});
        RadArgs a{};
        a.t = tp.data();
        a.n_t = (int)tp.size();
        a.p = base_p.data();
        a.n_p = (int)base_p.size();
        const int rc = prec == F26Prec::Fp8 ? r4d_rad_idx_pool_gated_fp8(&a, nullptr)
                     : prec == F26Prec::I8  ? r4d_rad_idx_pool_gated_i8(&a, nullptr)
                                            : r4d_rad_idx_pool_gated(&a, nullptr);
        check(rc == RAD_OK, tag + " unfused idx_pool_gated");
    }
    {
        std::vector<RadTensor> tt = {
            tens(knorm.data(), RAD_BF16, { T, kN }),
            tens(pos.data(), RAD_I32, { T }),
            tens(cu.data(), RAD_I32, { seqs + 1 }),
            tens(state_ref.data(), RAD_BF16, { slots, 1, ring, kN }),
            tens(sidx.data(), RAD_I32, { seqs }),
        };
        RadArgs a{};
        a.t = tt.data();
        a.n_t = (int)tt.size();
        a.p = base_p.data();
        a.n_p = (int)base_p.size();
        check(r4d_rad_qsa_tail_store(&a, nullptr) == RAD_OK, tag + " unfused qsa_tail_store");
    }

    /* ---- Fused 1-kernel path: qsa_norm_work_pool_tail* across randomized multi-thread order --- */
    const RadStream strm = (RadStream)(uintptr_t)0x5555;
    for (int rep = 0; rep < 2; ++rep) {
        std::vector<uint16_t> state_got = state_init;
        std::vector<int32_t> page_got(W_work, -99), bpos_got((size_t)W_work * (imrope ? 3 : 1), -77),
            nc_got(seqs, -55);
        std::vector<uint8_t> cache_got(cache_bytes, 0x5a);
        std::vector<RadParam> fp = base_p;
        fp.push_back(pf("key_eps", key_eps));

        std::vector<RadTensor> tf = {
            tens(k.data(), RAD_BF16, { T, kN }),
            tens(pos.data(), RAD_I32, { T }),
            tens(cu.data(), RAD_I32, { seqs + 1 }),
            tens(state_got.data(), RAD_BF16, { slots, 1, ring, kN }),
            tens(sidx.data(), RAD_I32, { seqs }),
            tens(bt.data(), RAD_I32, { seqs, btcols }),
            tens(wv.data(), RAD_F32, { kN, kN }),
            tens(wg.data(), RAD_F32, { kN, kN }),
            tens(ape.data(), RAD_F32, { kRatio, kN }),
            tens(gain.data(), RAD_F32, { kN }),
            imrope ? tens(rope.data(), RAD_I32, { 3, T }) : RadTensor{},
            tens(page_got.data(), RAD_I32, { W_work }),
            make_bpos_t(bpos_got),
            tens(nc_got.data(), RAD_I32, { seqs }),
            make_cache_t(cache_got),
            key_gain_bf16 ? tens(kg_bf16.data(), RAD_BF16, { kN })
                          : tens(kg_f32.data(), RAD_F32, { kN }),
        };
        RadArgs af{};
        af.t = tf.data();
        af.n_t = (int)tf.size();
        af.p = fp.data();
        af.n_p = (int)fp.size();

        g_block_order = (rep == 0) ? BlockOrder::Reverse : BlockOrder::Shuffled;
        {
            std::lock_guard<std::mutex> lk(g_launch_mu);
            g_launches.clear();
        }
        const int rc = prec == F26Prec::Fp8 ? r4d_rad_qsa_norm_work_pool_tail_fp8(&af, strm)
                     : prec == F26Prec::I8  ? r4d_rad_qsa_norm_work_pool_tail_i8(&af, strm)
                                            : r4d_rad_qsa_norm_work_pool_tail(&af, strm);
        check(rc == RAD_OK, tag + " fused rc==OK");
        check(g_launches.size() == 1, tag + " emits 1 kernel");
        check(mock_all_allocs_zeroed(), tag + " done_ctr reset to 0");
        check(k == k_orig, tag + " input k unmodified");
        check(page_got == page_ref, tag + " page byte-exact");
        check(bpos_got == bpos_ref, tag + " bpos byte-exact");
        check(nc_got == nc_ref, tag + " nc byte-exact");
        check(cache_got == cache_ref, tag + " cache byte-exact");
        check(state_got == state_ref, tag + " state byte-exact");

        rad_plugin_freed(state_got.data(), (int64_t)(state_got.size() * sizeof(uint16_t)));
        check(mock_live_alloc_count() == 0, tag + " QsaTail freed with 0 leaks");
    }
}

void test_f26() {
    std::mt19937 rng(20261202);
    for (F26Prec prec : { F26Prec::Bf16, F26Prec::Fp8, F26Prec::I8 }) {
        const std::string ptag =
            prec == F26Prec::Fp8 ? "fp8" : prec == F26Prec::I8 ? "i8" : "bf16";
        /* Decode (T=1, closed), decode nothing closes (T=4), long prefill (T=20 > ring-ratio+1=5,
         * grid > 1), wide prefill (T=64, W >= 16), mixed short+long, M-RoPE + bf16 key_gain. */
        check_f26_case("F26 " + ptag + " decode 1", 1, 8, 2, 8, 128, { 1 }, { 11 }, { 1 }, false,
                       prec, false, rng);
        check_f26_case("F26 " + ptag + " decode 4 nothing closes", 4, 8, 4, 8, 128,
                       { 1, 1, 1, 1 }, { 10, 10, 10, 10 }, { 0, -1, 2, 3 }, false, prec, false, rng);
        check_f26_case("F26 " + ptag + " long prefill T=20", 1, 8, 2, 8, 128, { 20 }, { 11 }, { 1 },
                       false, prec, false, rng);
        check_f26_case("F26 " + ptag + " wide prefill T=64", 1, 8, 2, 8, 128, { 64 }, { 8 }, { 1 },
                       false, prec, true, rng);
        check_f26_case("F26 " + ptag + " mixed short+long", 2, 8, 4, 8, 128, { 2, 20 }, { 6, 100 },
                       { 0, 1 }, false, prec, false, rng);
        check_f26_case("F26 " + ptag + " imrope", 1, 8, 2, 8, 128, { 5 }, { 8 }, { 1 }, true,
                       prec, false, rng);
    }

    /* WAVE_SKEW (reverse-wave resume order) regression for F26: exercises gather loop, short-seq
     * multi-token tail store (grid=1 and grid>1), and s_last long-seq tail store across bf16/fp8/i8
     * to catch inter-wave LDS WAR races in norm_key_row. */
    {
        ScopedWaveSkew skew(true);
        for (F26Prec prec : { F26Prec::Bf16, F26Prec::Fp8, F26Prec::I8 }) {
            const std::string ptag =
                prec == F26Prec::Fp8 ? "fp8" : prec == F26Prec::I8 ? "i8" : "bf16";
            check_f26_case("F26 " + ptag + " WAVE_SKEW grid=1 short+long", 1, 8, 2, 8, 128, { 10 },
                           { 8 }, { 1 }, false, prec, false, rng);
            check_f26_case("F26 " + ptag + " WAVE_SKEW multi-grid long+imrope", 2, 8, 4, 8, 128,
                           { 4, 20 }, { 8, 100 }, { 0, 1 }, true, prec, true, rng);
        }
    }

    /* Verify done_ctr == nullptr returns RAD_E_NOMEM cleanly when grid > 1 && T > ring - ratio + 1. */
    {
        std::vector<uint16_t> k(20 * kN, 0), st(2 * 8 * kN, 0), ca(8 * kN, 0);
        std::vector<int32_t> pos(20, 0), cu{ 0, 20 }, sidx{ 0 }, bt(8, 0), pg(6, 0), bp(6, 0), nc(1, 0);
        for (int i = 0; i < 20; ++i) pos[i] = 8 + i;
        std::vector<float> wv(kN * kN, 0), wg(kN * kN, 0), ape(4 * kN, 0), gn(kN, 1.f), kgn(kN, 1.f);
        std::vector<RadParam> p = {
            pi("M", 20), pi("n", kN), pi("ratio", 4), pi("ring", 8), pi("seqs", 1),
            pi("work", 6), pi("rotary_dim", 64), pf("eps", 1e-5), pf("theta", 10000.0),
            ps("mode", "gptj"), pi("block_size", 4), ps("dtype", "bf16"), pf("key_eps", 1e-5),
        };
        std::vector<RadTensor> t = {
            tens(k.data(), RAD_BF16, { 20, kN }), tens(pos.data(), RAD_I32, { 20 }),
            tens(cu.data(), RAD_I32, { 2 }), tens(st.data(), RAD_BF16, { 2, 1, 8, kN }),
            tens(sidx.data(), RAD_I32, { 1 }), tens(bt.data(), RAD_I32, { 1, 8 }),
            tens(wv.data(), RAD_F32, { kN, kN }), tens(wg.data(), RAD_F32, { kN, kN }),
            tens(ape.data(), RAD_F32, { 4, kN }), tens(gn.data(), RAD_F32, { kN }),
            RadTensor{}, tens(pg.data(), RAD_I32, { 6 }), tens(bp.data(), RAD_I32, { 6 }),
            tens(nc.data(), RAD_I32, { 1 }), tens(ca.data(), RAD_BF16, { 8, 1, 4, 32 }),
            tens(kgn.data(), RAD_F32, { kN }),
        };
        RadArgs a{};
        a.t = t.data();
        a.n_t = (int)t.size();
        a.p = p.data();
        a.n_p = (int)p.size();
        g_fail_hip_malloc = true;
        check(r4d_rad_qsa_norm_work_pool_tail(&a, nullptr) == RAD_E_NOMEM,
              "F26 done_ctr==nullptr returns RAD_E_NOMEM");
        g_fail_hip_malloc = false;
    }
    std::printf("F26 host ASan+UBSan multi-threaded parity tests passed.\n");
    std::fflush(stdout);
}

}  // namespace

int main() {
    test_l11();
    test_f26();
    check(mock_live_alloc_count() == 0, "final 0 live device allocations");
    if (g_fail) {
        std::fprintf(stderr, "%d checks FAILED\n", g_fail);
        return 1;
    }
    std::printf("ALL L11 + F26 HOST ASan+UBSan PARITY TESTS PASSED\n");
    return 0;
}
#else
#include "rad_abi.h"
#include "../libr4d_hy4flash/r4d_keyed.h"
#include <cstdio>

int main() {
    static_assert(RAD_CHAIN_KARG_OFF == 992, "chain karg offset");
    static_assert((int)r4d::Keyed::MlaSink > 0 && (int)r4d::Keyed::QsaTail > 0, "keyed enums");
    std::printf("r4d_mla_sink_host_test: ABI & Keyed enum smoke check passed (run with Mock-HIP for full SIMT ASan+UBSan suite)\n");
    return 0;
}
#endif
