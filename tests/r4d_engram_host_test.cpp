/* Standalone CPU ASan+UBSan parity & multi-threaded Mock-HIP test for F20 (`engram_ids_multi`)
 * and F27 (`engram_gate_ihc_attn`), plus CTest host parity against libref.so and libavx.so.
 *
 * Standalone Mock-HIP build:
 *   g++ -std=c++20 -O2 -ffp-contract=off -fsanitize=address,undefined -pthread -DR4D_MOCK_HIP_HOST ...
 * When built by CMake without R4D_MOCK_HIP_HOST, runs libref vs libavx parity + ABI static checks. */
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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;

namespace {

bool g_concurrent_blocks = true;
bool g_wave_skew = false;
uint32_t g_order_seed = 42;

struct ScopedWaveSkew {
    bool prev;
    explicit ScopedWaveSkew(bool on) : prev(g_wave_skew) { g_wave_skew = on; }
    ~ScopedWaveSkew() { g_wave_skew = prev; }
};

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
    std::vector<uint8_t> dyn_lds;
    int arrive = 0;
    unsigned gen = 0;
    int warrive[64] = {};
    unsigned wgen[64] = {};
    int slot[64][2][32] = {};
    int tag[64][2][32] = {};
    unsigned xparity[1024] = {};
    int walive[64] = {};
    unsigned wdone[64] = {};
    unsigned xchecked[64][2] = {};
    uint64_t progress = 0;
};

thread_local Sched S;

}  // namespace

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

bool is_fiber_runnable(int t) {
    const Fiber& f = S.f[t];
    if (f.done) return false;
    if (f.waiting == 1) return f.wait_gen != S.gen;
    if (f.waiting == 2) return f.wait_gen != S.wgen[f.tid.x >> 5];
    return true;
}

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
        S.warrive[w] = 0;
        ++S.wgen[w];
        return;
    }
    me.waiting = 2;
    me.wait_gen = g;
    while (S.wgen[w] == g) yield_fiber();
    me.waiting = 0;
}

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
        if ((S.wdone[w] >> i) & 1u) {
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

void run_single_block(dim3 grid, dim3 block, EmuIdx bid, void (*body)(void*), void* ctx, size_t dyn_lds) {
    const int n = (int)(block.x * block.y * block.z);
    S.body = body;
    S.ctx = ctx;
    S.nthreads = n;
    S.bdim = EmuIdx{ block.x, block.y, block.z };
    S.gdim = EmuIdx{ grid.x, grid.y, grid.z };
    S.bid = bid;
    S.dyn_lds.assign(std::max<size_t>(dyn_lds + 16, 64), 0xaa);
    S.f.resize(n);
    for (auto& f : S.f) if (!f.stack) f.stack.reset(new char[kStack]);
    S.arrive = 0;
    S.gen = 0;
    for (int w = 0; w < 64; ++w) {
        S.warrive[w] = 0;
        S.wgen[w] = 0;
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
            for (int t = 0; t < n; ++t)
                if (!S.f[t].done) { first = t; break; }
        }
        if (first < 0) {
            std::fprintf(stderr, "DEADLOCK in block (%u,%u,%u)\n", bid.x, bid.y, bid.z);
            std::abort();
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
void* emu_dyn_lds() {
    uintptr_t p = (uintptr_t)S.dyn_lds.data();
    return (void*)((p + 15u) & ~(uintptr_t)15u);
}

void __syncthreads() {
    Fiber& me = S.f[S.cur];
    const unsigned g = S.gen;
    ++S.progress;
    if (++S.arrive == S.nthreads) {
        S.arrive = 0;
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

int emu_update_dpp(int old, int src, int ctrl, int, int, bool bound_ctrl) {
    int l;
    const int* s = exchange(src, &l, 0x4000000 | (ctrl & 0xffff));
    const int r = l & 15, k = ctrl & 15;
    int from = -1;
    if (ctrl >= 0x100 && ctrl < 0x110) from = r + k < 16 ? l + k : -1;
    else if (ctrl >= 0x110 && ctrl < 0x120) from = r - k >= 0 ? l - k : -1;
    else if (ctrl >= 0x160 && ctrl < 0x170) from = (l & 16) | (r ^ k);
    else std::abort();
    return from < 0 ? (bound_ctrl ? 0 : old) : s[from];
}
int emu_permlanex16(int, int src, unsigned sel_lo, unsigned sel_hi, bool, bool) {
    int l;
    const int* s = exchange(src, &l, 0x5000000);
    const int r = l & 15;
    const unsigned sel = (r < 8 ? sel_lo >> (4 * r) : sel_hi >> (4 * (r - 8))) & 15u;
    return s[(16 - (l & 16)) | (int)sel];
}
int emu_bpermute(int addr, int v) { int l; return exchange(v, &l, 0x1000000)[(addr >> 2) & 31]; }
int emu_readlane(int v, int lane) { int l; return exchange(v, &l, 0x2000000 | (lane & 31))[lane & 31]; }
unsigned emu_ballot(bool p) {
    int l;
    const int* s = exchange(p ? 1 : 0, &l, 0x3000000);
    unsigned m = 0;
    for (int i = 0; i < 32; ++i) m |= (unsigned)(s[i] & 1) << i;
    return m;
}

void emu_run_grid(dim3 grid, dim3 block, void (*body)(void*), void* ctx, size_t dyn_lds) {
    std::vector<EmuIdx> bids;
    bids.reserve((size_t)grid.x * grid.y * grid.z);
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx)
                bids.push_back(EmuIdx{ bx, by, bz });
    std::mt19937 rng(g_order_seed++);
    std::shuffle(bids.begin(), bids.end(), rng);
    if (!g_concurrent_blocks || bids.size() <= 1) {
        for (const EmuIdx& bid : bids) run_single_block(grid, block, bid, body, ctx, dyn_lds);
        return;
    }
    const size_t nblk = bids.size();
    const size_t nworkers = std::min<size_t>(nblk, 16);
    std::atomic<size_t> next{ 0 };
    std::vector<std::thread> threads;
    threads.reserve(nworkers);
    for (size_t w = 0; w < nworkers; ++w) {
        threads.emplace_back([&]() {
            for (;;) {
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= nblk) break;
                run_single_block(grid, block, bids[idx], body, ctx, dyn_lds);
            }
        });
    }
    for (auto& t : threads) t.join();
}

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

template <class T>
struct AlignedBuf {
    std::vector<uint8_t> raw;
    T* ptr = nullptr;
    size_t count = 0;
    explicit AlignedBuf(size_t n = 0, T init = T{}) { resize(n, init); }
    AlignedBuf(const AlignedBuf& o) { *this = o; }
    AlignedBuf& operator=(const AlignedBuf& o) {
        if (this == &o) return *this;
        resize(o.count);
        if (count) std::memcpy(ptr, o.ptr, count * sizeof(T));
        return *this;
    }
    AlignedBuf(AlignedBuf&& o) noexcept = default;
    AlignedBuf& operator=(AlignedBuf&& o) noexcept = default;
    void resize(size_t n, T init = T{}) {
        count = n;
        raw.resize(n * sizeof(T) + 64);
        uintptr_t p = (uintptr_t)raw.data();
        ptr = (T*)((p + 31u) & ~(uintptr_t)31u);
        for (size_t i = 0; i < n; ++i) ptr[i] = init;
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
    bool operator==(const AlignedBuf& o) const {
        return count == o.count && std::memcmp(ptr, o.ptr, count * sizeof(T)) == 0;
    }
};

RadTensor tens1(void* p, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}
RadTensor tens2(void* p, uint32_t dt, int64_t r, int64_t c, int64_t ld = 0) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = ld ? ld : c; t.stride[1] = 1;
    return t;
}
RadParam pi(const char* k, long long v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p;
}
RadParam pf(const char* k, double v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p;
}
RadParam ps(const char* k, const char* v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p;
}

/* Exact device rmsnorm_bf16 reduction order (kR4dSumLanes = 256, 8 waves). */
void host_rmsnorm_row(const uint16_t* x, const float* g, int n, float eps, uint16_t* y) {
    float part[256];
    for (int t = 0; t < 256; ++t) {
        float ss = 0.0f;
        for (int i = t; i < n; i += 256) { const float v = fb(x[i]); ss += v * v; }
        part[t] = ss;
    }
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) {
        float l[32];
        for (int i = 0; i < 32; ++i) l[i] = part[w * 32 + i];
        for (int d = 16; d >= 1; d >>= 1) {
            float nl[32];
            for (int i = 0; i < 32; ++i) nl[i] = l[i] + l[i ^ d];
            std::memcpy(l, nl, sizeof l);
        }
        total += l[0];
    }
    const float s = 1.0f / std::sqrt(total / (float)n + eps);
    for (int i = 0; i < n; ++i) y[i] = bf(fb(x[i]) * s * g[i]);
}

/* Exact device q8_row_had_i8g (128-wide FWHT, group = 128, scale = amax / 127). */
void host_had_quant_i8g_row(const uint16_t* x, int n, int8_t* xq, float* xs) {
    for (int kb = 0; kb < n / 128; ++kb) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = fb(x[kb * 128 + i]);
        for (int len = 1; len < 128; len <<= 1) {
            for (int base = 0; base < 128; base += len << 1) {
                for (int j = 0; j < len; ++j) {
                    const float a = v[base + j], b = v[base + j + len];
                    v[base + j] = a + b;
                    v[base + j + len] = a - b;
                }
            }
        }
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
        const float inv = 1.0f / sc;
        xs[kb] = sc;
        for (int i = 0; i < 128; ++i) {
            const float c = std::min(std::max(v[i] * inv, -127.0f), 127.0f);
            xq[kb * 128 + i] = (int8_t)(int)std::rintf(c);
        }
    }
}

void test_f20() {
    std::mt19937 rng(2026);
    for (int n_layers : { 1, 2, 4 }) {
        for (int M : { 1, 8, 64, 128 }) {
            for (int form = 0; form < 4; ++form) {
                const bool wtab = (form & 1) != 0;
                const bool decode = (form & 2) != 0;
                const int heads = 8, ngram = 3, pad = 2, msize = 128, image = 5, video = 7;
                const int A = decode ? 0 : 3;
                const int S = M >= 3 ? 2 : 1;
                const int W = decode ? 5 : 2;
                const bool advance = (form % 2 == 0);
                const bool wide_ids = (form == 3);
                std::vector<int32_t> cu{ 0 };
                if (S == 1) cu.push_back(M);
                else { cu.push_back(M / 2); cu.push_back(M); }
                std::vector<int32_t> tok((size_t)(M + A)), st0((size_t)(3 * W)), pos((size_t)M),
                    nacc{ 1, 2 }, sidx{ 2, -1 };
                for (int i = 0; i < M + A; ++i) tok[(size_t)i] = (int32_t)(rng() % 140);
                tok[0] = pad;
                if (M > 1) tok[1] = image;
                for (auto& v : st0) v = (int32_t)(rng() % 100);
                for (int i = 0; i < M; ++i) pos[(size_t)i] = i + 1;
                std::vector<int32_t> maps((size_t)(n_layers * msize));
                std::vector<int64_t> mults((size_t)(n_layers * ngram)),
                    vszs((size_t)(n_layers * heads)), offs((size_t)(n_layers * heads));
                for (auto& v : maps) v = (int32_t)(rng() % 90);
                for (auto& v : mults) v = (int64_t)(1000003ull + (rng() % 997));
                for (int i = 0; i < n_layers * heads; ++i) {
                    vszs[(size_t)i] = 1009 + 11 * i;
                    offs[(size_t)i] = (int64_t)i * 701;
                }
                std::vector<const void*> mp((size_t)n_layers), mlp((size_t)n_layers),
                    vp((size_t)n_layers), op((size_t)n_layers);
                for (int l = 0; l < n_layers; ++l) {
                    mp[(size_t)l] = maps.data() + l * msize;
                    mlp[(size_t)l] = mults.data() + l * ngram;
                    vp[(size_t)l] = vszs.data() + l * heads;
                    op[(size_t)l] = offs.data() + l * heads;
                }
                auto st_ref = st0, st_k = st0;
                const uint32_t id_dt = wide_ids ? RAD_I64 : RAD_I32;
                const size_t id_eb = wide_ids ? 8 : 4;
                std::vector<uint8_t> ids_ref((size_t)(n_layers * M * heads) * id_eb, 0),
                    ids_k((size_t)(n_layers * M * heads) * id_eb, 0);
                std::vector<int32_t> mask_ref((size_t)M, 0), mask_k((size_t)M, 0),
                    ah_ref((size_t)(std::max(1, n_layers * A * heads)), 0),
                    ah_k((size_t)(std::max(1, n_layers * A * heads)), 0);

                for (int l = 0; l < n_layers; ++l) {
                    const int adv_l = (advance && l + 1 == n_layers) ? 1 : 0;
                    std::vector<RadParam> p = {
                        pi("M", M), pi("heads", heads), pi("ngram", ngram), pi("pad", pad),
                        pi("map_size", msize), pi("image", image), pi("video", video),
                        pi("advance", adv_l), pi("chain", M <= 64 ? 1 : 0)
                    };
                    RadTensor t[13] = {
                        tens1(tok.data(), RAD_I32, M + A), tens2(st_ref.data(), RAD_I32, 3, W),
                        tens1(cu.data(), RAD_I32, S + 1), tens1(pos.data(), RAD_I32, M),
                        tens1((void*)mp[(size_t)l], RAD_I32, msize),
                        tens1((void*)mlp[(size_t)l], RAD_I64, ngram),
                        tens1((void*)vp[(size_t)l], RAD_I64, heads),
                        tens1((void*)op[(size_t)l], RAD_I64, heads),
                        decode ? tens1(nacc.data(), RAD_I32, S) : RadTensor{},
                        tens1(sidx.data(), RAD_I32, S),
                        tens2(ids_ref.data() + (size_t)(l * M * heads) * id_eb, id_dt, M, heads),
                        tens1(mask_ref.data(), RAD_I32, M),
                        A > 0 ? tens2(ah_ref.data() + l * A * heads, RAD_I32, A, heads) : RadTensor{}
                    };
                    RadArgs a{}; a.t = t; a.n_t = 13; a.p = p.data(); a.n_p = (int)p.size();
                    check(r4d_rad_engram_ids(&a, nullptr) == RAD_OK, "ref engram_ids ok");
                }
                auto wt = [&](const void* ptr, uint32_t dt, int64_t c) {
                    RadTensor t{};
                    t.data = const_cast<void*>(ptr); t.dtype = dt; t.rank = 2;
                    t.shape[0] = n_layers; t.shape[1] = c;
                    t.stride[0] = wtab ? 0 : c; t.stride[1] = 1;
                    return t;
                };
                std::vector<RadParam> pm = {
                    pi("M", M), pi("heads", heads), pi("ngram", ngram), pi("pad", pad),
                    pi("map_size", msize), pi("n_layers", n_layers), pi("image", image),
                    pi("video", video), pi("advance", advance ? 1 : 0), pi("chain", M <= 64 ? 1 : 0)
                };
                RadTensor tm[13] = {
                    tens1(tok.data(), RAD_I32, M + A), tens2(st_k.data(), RAD_I32, 3, W),
                    tens1(cu.data(), RAD_I32, S + 1), tens1(pos.data(), RAD_I32, M),
                    wt(wtab ? (const void*)mp.data() : maps.data(), RAD_I32, msize),
                    wt(wtab ? (const void*)mlp.data() : mults.data(), RAD_I64, ngram),
                    wt(wtab ? (const void*)vp.data() : vszs.data(), RAD_I64, heads),
                    wt(wtab ? (const void*)op.data() : offs.data(), RAD_I64, heads),
                    decode ? tens1(nacc.data(), RAD_I32, S) : RadTensor{},
                    tens1(sidx.data(), RAD_I32, S),
                    tens2(ids_k.data(), id_dt, n_layers * M, heads),
                    tens1(mask_k.data(), RAD_I32, M),
                    A > 0 ? tens2(ah_k.data(), RAD_I32, n_layers * A, heads) : RadTensor{}
                };
                RadArgs am{}; am.t = tm; am.n_t = 13; am.p = pm.data(); am.n_p = (int)pm.size();
                check(r4d_rad_engram_ids_multi(&am, nullptr) == RAD_OK, "engram_ids_multi ok");
                check(ids_k == ids_ref, "F20 ids parity");
                check(mask_k == mask_ref, "F20 mask parity");
                check(st_k == st_ref, "F20 state parity");
                if (A > 0) check(ah_k == ah_ref, "F20 ahead_ids parity");
            }
        }
    }
    std::printf("F20 host ASan+UBSan SIMT parity tests passed.\n");
}

void test_f27() {
    std::mt19937 rng(2727);
    auto rf = [&](float s) {
        return s * ((float)(int32_t)(rng() % 20001 - 10000) / 10000.0f);
    };
    struct Case {
        int M, n, hc;
        bool post, wf32, store_x, codes, omit_ieps, skew;
        int mask_mode; /* 0: all zero, 1: all one, 2: mixed */
    };
    const Case cases[] = {
        { 1, 128, 4, true, true, false, false, false, false, 1 },
        { 6, 256, 4, true, false, true, true, true, false, 2 },
        { 64, 128, 2, false, true, false, true, false, true, 0 },
        { 128, 256, 8, true, false, true, true, true, true, 2 },
        { 3, 64, 4, false, true, true, false, false, true, 2 },
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        ScopedWaveSkew skew(c.skew);
        const int M = c.M, n = c.n, hc = c.hc, W = hc * n, rows = c.post ? 2 * hc : hc;
        const double eg_eps = 0.0078125, eps = 1e-6, ihc_eps = c.omit_ieps ? eps : 1e-5, hc_eps = 1e-6;

        AlignedBuf<uint16_t> key(M * W), val(M * n), H0(M * W), Hc(M * W), Hk(M * W),
            Xc(M * n, 0), Xk(M * n, 0x7e7e), XNc(M * n, 0), XNk(M * n, 0x7e7e);
        AlignedBuf<int32_t> mask(M, 0);
        for (int i = 0; i < M * W; ++i) { key[i] = bf(rf(1.5f)); H0[i] = bf(rf(2.0f)); }
        for (int i = 0; i < M * n; ++i) val[i] = bf(rf(1.5f));
        for (int i = 0; i < M; ++i)
            mask[i] = (c.mask_mode == 0) ? 0 : (c.mask_mode == 1 ? 1 : (i % 2));
        Hc = H0;
        Hk = H0;

        AlignedBuf<float> wk_f(W), wq_f(W), wv_f(n), wb_f(W), fn(rows * W), sc(c.post ? 2 : 1),
            bs(rows), wn(n), Pc(M * hc, 0.f), Pk(M * hc, 0.f);
        AlignedBuf<uint16_t> wk_b(W), wq_b(W), wv_b(n), wb_b(W);
        for (int i = 0; i < W; ++i) {
            wk_f[i] = 1.0f + rf(0.2f); wk_b[i] = bf(wk_f[i]);
            wq_f[i] = 1.0f + rf(0.2f); wq_b[i] = bf(wq_f[i]);
            wb_f[i] = rf(0.3f);        wb_b[i] = bf(wb_f[i]);
        }
        for (int i = 0; i < n; ++i) {
            wv_f[i] = 1.0f + rf(0.2f); wv_b[i] = bf(wv_f[i]);
            wn[i] = 1.0f + rf(0.3f);
        }
        for (int i = 0; i < rows * W; ++i) fn[i] = rf(0.05f);
        for (int i = 0; i < rows; ++i) bs[i] = rf(0.5f);
        sc[0] = 2.5f;
        if (c.post) sc[1] = 1.8f;

        AlignedBuf<int8_t> XQc(c.codes ? M * n : 1, 0), XQk(c.codes ? M * n : 1, 0x55);
        AlignedBuf<float> XSc(c.codes ? M * (n / 128) : 1, 0.f),
            XSk(c.codes ? M * (n / 128) : 1, -1.f);

        const uint32_t wdt = c.wf32 ? RAD_F32 : RAD_BF16;
        void* wk_p = c.wf32 ? (void*)wk_f.data() : (void*)wk_b.data();
        void* wq_p = c.wf32 ? (void*)wq_f.data() : (void*)wq_b.data();
        void* wv_p = c.wf32 ? (void*)wv_f.data() : (void*)wv_b.data();
        void* wb_p = c.wf32 ? (void*)wb_f.data() : (void*)wb_b.data();

        /* Sequential reference chain */
        {
            RadTensor t[8] = { tens2(key.data(), RAD_BF16, M, W), tens2(val.data(), RAD_BF16, M, n),
                               tens1(mask.data(), RAD_I32, M), tens1(wk_p, wdt, W),
                               tens1(wq_p, wdt, W), tens1(wv_p, wdt, n),
                               tens1(wb_p, wdt, W), tens2(Hc.data(), RAD_BF16, M, W) };
            RadParam p[5] = { pi("M", M), pi("n", n), pi("hc", hc), pf("eps", eg_eps),
                              ps("dtype", "bf16") };
            RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = 5;
            check(r4d_rad_engram_gate(&a, nullptr) == RAD_OK, "ref engram_gate ok");
        }
        {
            RadTensor t[6] = { tens2(Hc.data(), RAD_BF16, M, W), tens2(fn.data(), RAD_F32, rows, W),
                               tens1(sc.data(), RAD_F32, c.post ? 2 : 1), tens1(bs.data(), RAD_F32, rows),
                               tens2(Xc.data(), RAD_BF16, M, n),
                               c.post ? tens2(Pc.data(), RAD_F32, M, hc) : RadTensor{} };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("hc", hc), pi("rows", rows),
                                        pf("eps", ihc_eps), pf("hc_eps", hc_eps),
                                        ps("dtype", "bf16") };
            if (c.post) p.push_back(pf("post_mag", 2.0));
            RadArgs a{}; a.t = t; a.n_t = 6; a.p = p.data(); a.n_p = (int)p.size();
            check(r4d_rad_ihc_pre(&a, nullptr) == RAD_OK, "ref ihc_pre ok");
        }
        for (int r = 0; r < M; ++r)
            host_rmsnorm_row(Xc.data() + r * n, wn.data(), n, (float)eps, XNc.data() + r * n);
        if (c.codes) {
            for (int r = 0; r < M; ++r)
                host_had_quant_i8g_row(XNc.data() + r * n, n, XQc.data() + r * n,
                                       XSc.data() + r * (n / 128));
        }

        /* Fused kernel */
        {
            RadTensor t[17] = {
                tens2(key.data(), RAD_BF16, M, W), tens2(val.data(), RAD_BF16, M, n),
                tens1(mask.data(), RAD_I32, M), tens1(wk_p, wdt, W), tens1(wq_p, wdt, W),
                tens1(wv_p, wdt, n), tens1(wb_p, wdt, W), tens2(Hk.data(), RAD_BF16, M, W),
                tens2(fn.data(), RAD_F32, rows, W), tens1(sc.data(), RAD_F32, c.post ? 2 : 1),
                tens1(bs.data(), RAD_F32, rows), tens1(wn.data(), RAD_F32, n),
                tens2(XNk.data(), RAD_BF16, M, n),
                c.post ? tens2(Pk.data(), RAD_F32, M, hc) : RadTensor{},
                c.store_x ? tens2(Xk.data(), RAD_BF16, M, n) : RadTensor{},
                c.codes ? tens2(XQk.data(), RAD_I8, M, n) : RadTensor{},
                c.codes ? tens2(XSk.data(), RAD_F32, M, n / 128) : RadTensor{}
            };
            std::vector<RadParam> p = {
                pi("M", M), pi("n", n), pi("hc", hc), pi("rows", rows),
                pf("engram_eps", eg_eps), pf("eps", eps), pf("hc_eps", hc_eps),
                ps("dtype", "bf16"), pi("chain", M <= 64 ? 1 : 0)
            };
            if (!c.omit_ieps) p.push_back(pf("ihc_eps", ihc_eps));
            if (c.post) p.push_back(pf("post_mag", 2.0));
            if (c.codes) p.push_back(pi("group", 128));
            RadArgs a{}; a.t = t; a.n_t = 17; a.p = p.data(); a.n_p = (int)p.size();
            check(r4d_rad_engram_gate_ihc_attn(&a, nullptr) == RAD_OK, "engram_gate_ihc_attn ok");
        }

        const std::string tag = "F27 case " + std::to_string(ci);
        check(Hk == Hc, tag + " h parity");
        check(XNk == XNc, tag + " xn parity");
        if (c.post) check(Pk == Pc, tag + " post parity");
        if (c.store_x) check(Xk == Xc, tag + " x parity");
        if (c.codes) {
            check(XQk == XQc, tag + " xq parity");
            check(XSk == XSc, tag + " xs parity");
        }
    }
    std::printf("F27 host ASan+UBSan SIMT parity tests passed.\n");
}

}  // namespace

int main() {
    static_assert(RAD_CHAIN_KARG_OFF == 992, "chain karg offset");
    test_f20();
    test_f27();
    if (g_fail) {
        std::fprintf(stderr, "%d checks FAILED\n", g_fail);
        return 1;
    }
    std::printf("ALL F20 + F27 HOST ASan+UBSan PARITY TESTS PASSED\n");
    return 0;
}

#else

#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

namespace {

struct Plugin {
    void* dl = nullptr;
    int (*kernel_count)(void) = nullptr;
    const RadKernelInfo* (*kernel_at)(int) = nullptr;
    const RadKernelInfo* find(const char* op) const {
        for (int i = 0; i < kernel_count(); ++i) {
            const RadKernelInfo* k = kernel_at(i);
            if (k && std::strcmp(k->op, op) == 0) return k;
        }
        return nullptr;
    }
};

Plugin open_plugin(const char* name) {
    Plugin p;
    std::vector<std::string> paths;
    if (const char* home = std::getenv("RADIANCE_HOME"))
        paths.push_back(std::string(home) + "/kernels/" + name);
    paths.push_back(std::string("radiance_home/kernels/") + name);
    paths.push_back(std::string("build-cpu/radiance_home/kernels/") + name);
    for (const auto& s : paths) {
        p.dl = dlopen(s.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!p.dl) continue;
        p.kernel_count = (int (*)(void))dlsym(p.dl, "rad_kernel_count");
        p.kernel_at = (const RadKernelInfo* (*)(int))dlsym(p.dl, "rad_kernel_at");
        if (p.kernel_count && p.kernel_at) return p;
    }
    return p;
}

RadTensor t1(void* p, uint32_t dt, int64_t n) {
    RadTensor t{}; t.data = p; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}
RadTensor t2(void* p, uint32_t dt, int64_t r, int64_t c, int64_t ld = 0) {
    RadTensor t{}; t.data = p; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = ld ? ld : c; t.stride[1] = 1;
    return t;
}
RadParam pi(const char* k, long long v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p;
}
RadParam pf(const char* k, double v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p;
}
RadParam ps(const char* k, const char* v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p;
}

}  // namespace

TEST(f20_engram_ids_multi_parity_in_ref_and_avx) {
    static_assert(RAD_CHAIN_KARG_OFF == 992, "chain karg offset");
    for (const char* pname : { "libref.so", "libavx.so" }) {
        const Plugin plug = open_plugin(pname);
        REQUIRE(plug.dl != nullptr);
        const RadKernelInfo* k_single = plug.find("engram_ids");
        const RadKernelInfo* k_multi = plug.find("engram_ids_multi");
        REQUIRE(k_single != nullptr && k_single->launch != nullptr);
        REQUIRE(k_multi != nullptr && k_multi->launch != nullptr);

        std::mt19937 rng(4242);
        for (int wtab = 0; wtab < 2; ++wtab) {
            for (int adv = 0; adv < 2; ++adv) {
                const int n_layers = 4, M = 6, A = 2, heads = 8, ngram = 3, pad = 2, msize = 100,
                          S = 2, W = 6;
                std::vector<int32_t> tok((size_t)(M + A)), st0((size_t)(3 * W)), cu{ 0, 4, 6 },
                    pos(M), nacc{ 1, 2 }, sidx{ 2, -1 };
                for (int i = 0; i < M + A; ++i) tok[(size_t)i] = (int32_t)(rng() % 110);
                for (auto& v : st0) v = (int32_t)(rng() % 90);
                for (int i = 0; i < M; ++i) pos[(size_t)i] = i + 1;
                std::vector<int32_t> maps((size_t)(n_layers * msize));
                std::vector<int64_t> mults((size_t)(n_layers * ngram)),
                    vszs((size_t)(n_layers * heads)), offs((size_t)(n_layers * heads));
                for (auto& v : maps) v = (int32_t)(rng() % 80);
                for (auto& v : mults) v = (int64_t)(1000003ull + (rng() % 500));
                for (int i = 0; i < n_layers * heads; ++i) {
                    vszs[(size_t)i] = 1009 + 7 * i;
                    offs[(size_t)i] = (int64_t)i * 401;
                }
                std::vector<const void*> mp((size_t)n_layers), mlp((size_t)n_layers),
                    vp((size_t)n_layers), op((size_t)n_layers);
                for (int l = 0; l < n_layers; ++l) {
                    mp[(size_t)l] = maps.data() + l * msize;
                    mlp[(size_t)l] = mults.data() + l * ngram;
                    vp[(size_t)l] = vszs.data() + l * heads;
                    op[(size_t)l] = offs.data() + l * heads;
                }
                auto st_ref = st0, st_m = st0;
                std::vector<int32_t> ids_ref((size_t)(n_layers * M * heads), 0),
                    ids_m((size_t)(n_layers * M * heads), 0),
                    mask_ref((size_t)M, 0), mask_m((size_t)M, 0),
                    ah_ref((size_t)(n_layers * A * heads), 0),
                    ah_m((size_t)(n_layers * A * heads), 0);
                for (int l = 0; l < n_layers; ++l) {
                    const int adv_l = (adv && l + 1 == n_layers) ? 1 : 0;
                    RadParam p[8] = { pi("M", M), pi("heads", heads), pi("ngram", ngram),
                                      pi("pad", pad), pi("map_size", msize), pi("image", 5),
                                      pi("video", 7), pi("advance", adv_l) };
                    RadTensor t[13] = {
                        t1(tok.data(), RAD_I32, M + A), t2(st_ref.data(), RAD_I32, 3, W),
                        t1(cu.data(), RAD_I32, S + 1), t1(pos.data(), RAD_I32, M),
                        t1((void*)mp[(size_t)l], RAD_I32, msize),
                        t1((void*)mlp[(size_t)l], RAD_I64, ngram),
                        t1((void*)vp[(size_t)l], RAD_I64, heads),
                        t1((void*)op[(size_t)l], RAD_I64, heads),
                        t1(nacc.data(), RAD_I32, S), t1(sidx.data(), RAD_I32, S),
                        t2(ids_ref.data() + l * M * heads, RAD_I32, M, heads),
                        t1(mask_ref.data(), RAD_I32, M),
                        t2(ah_ref.data() + l * A * heads, RAD_I32, A, heads)
                    };
                    RadArgs a{}; a.t = t; a.n_t = 13; a.p = p; a.n_p = 8; a.world_size = 1;
                    REQUIRE_EQ(k_single->launch(&a, nullptr), RAD_OK);
                }
                auto wt = [&](const void* ptr, uint32_t dt, int64_t c) {
                    RadTensor t{};
                    t.data = const_cast<void*>(ptr); t.dtype = dt; t.rank = 2;
                    t.shape[0] = n_layers; t.shape[1] = c;
                    t.stride[0] = wtab ? 0 : c; t.stride[1] = 1;
                    return t;
                };
                RadParam pm[9] = { pi("M", M), pi("heads", heads), pi("ngram", ngram),
                                   pi("pad", pad), pi("map_size", msize), pi("n_layers", n_layers),
                                   pi("image", 5), pi("video", 7), pi("advance", adv) };
                RadTensor tm[13] = {
                    t1(tok.data(), RAD_I32, M + A), t2(st_m.data(), RAD_I32, 3, W),
                    t1(cu.data(), RAD_I32, S + 1), t1(pos.data(), RAD_I32, M),
                    wt(wtab ? (const void*)mp.data() : maps.data(), RAD_I32, msize),
                    wt(wtab ? (const void*)mlp.data() : mults.data(), RAD_I64, ngram),
                    wt(wtab ? (const void*)vp.data() : vszs.data(), RAD_I64, heads),
                    wt(wtab ? (const void*)op.data() : offs.data(), RAD_I64, heads),
                    t1(nacc.data(), RAD_I32, S), t1(sidx.data(), RAD_I32, S),
                    t2(ids_m.data(), RAD_I32, n_layers * M, heads), t1(mask_m.data(), RAD_I32, M),
                    t2(ah_m.data(), RAD_I32, n_layers * A, heads)
                };
                RadArgs am{}; am.t = tm; am.n_t = 13; am.p = pm; am.n_p = 9; am.world_size = 1;
                REQUIRE_EQ(k_multi->launch(&am, nullptr), RAD_OK);
                CHECK(ids_m == ids_ref);
                CHECK(mask_m == mask_ref);
                CHECK(st_m == st_ref);
                CHECK(ah_m == ah_ref);
            }
        }
    }
}

TEST(f27_engram_gate_ihc_attn_parity_in_ref_and_avx) {
    for (const char* pname : { "libref.so", "libavx.so" }) {
        const Plugin plug = open_plugin(pname);
        REQUIRE(plug.dl != nullptr);
        const RadKernelInfo* k_gate = plug.find("engram_gate");
        const RadKernelInfo* k_pre = plug.find("ihc_pre");
        const RadKernelInfo* k_norm = plug.find("rmsnorm");
        const RadKernelInfo* k_hq = plug.find("had_quant_act_i8g");
        const RadKernelInfo* k_fused = plug.find("engram_gate_ihc_attn");
        REQUIRE(k_gate && k_pre && k_norm && k_hq && k_fused);

        std::mt19937 rng(7373);
        auto rf = [&](float s) {
            return s * ((float)(int32_t)(rng() % 20001 - 10000) / 10000.0f);
        };
        for (int post_on = 0; post_on < 2; ++post_on) {
            for (int codes_on = 0; codes_on < 2; ++codes_on) {
                const int M = 4, n = 128, hc = 4, W = hc * n, rows = post_on ? 2 * hc : hc;
                std::vector<uint16_t> key(M * W), val(M * n), H0(M * W);
                for (auto& v : key) v = rad_f32_to_bf16(rf(1.5f));
                for (auto& v : val) v = rad_f32_to_bf16(rf(1.5f));
                for (auto& v : H0) v = rad_f32_to_bf16(rf(2.0f));
                std::vector<int32_t> mask{ 1, 0, 1, 0 };
                std::vector<float> wk(W), wq(W), wv(n), wb(W), fn(rows * W), sc(post_on ? 2 : 1),
                    bs(rows), wn(n), Pc(M * hc, 0.f), Pf(M * hc, 0.f);
                for (auto& v : wk) v = 1.0f + rf(0.2f);
                for (auto& v : wq) v = 1.0f + rf(0.2f);
                for (auto& v : wv) v = 1.0f + rf(0.2f);
                for (auto& v : wb) v = rf(0.3f);
                for (auto& v : fn) v = rf(0.05f);
                for (auto& v : bs) v = rf(0.5f);
                for (auto& v : wn) v = 1.0f + rf(0.3f);
                sc[0] = 2.5f;
                if (post_on) sc[1] = 1.8f;

                auto Hc = H0, Hf = H0;
                std::vector<uint16_t> Xc(M * n, 0), Xf(M * n, 0x7e7e), XNc(M * n, 0), XNf(M * n, 0x7e7e);
                std::vector<int8_t> XQc(M * n, 0), XQf(M * n, 0);
                std::vector<float> XSc(M, 0.f), XSf(M, 0.f);

                {
                    RadTensor t[8] = { t2(key.data(), RAD_BF16, M, W), t2(val.data(), RAD_BF16, M, n),
                                       t1(mask.data(), RAD_I32, M), t1(wk.data(), RAD_F32, W),
                                       t1(wq.data(), RAD_F32, W), t1(wv.data(), RAD_F32, n),
                                       t1(wb.data(), RAD_F32, W), t2(Hc.data(), RAD_BF16, M, W) };
                    RadParam p[5] = { pi("M", M), pi("n", n), pi("hc", hc), pf("eps", 0.0078125),
                                      ps("dtype", "bf16") };
                    RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = 5; a.world_size = 1;
                    REQUIRE_EQ(k_gate->launch(&a, nullptr), RAD_OK);
                }
                {
                    RadTensor t[6] = { t2(Hc.data(), RAD_BF16, M, W), t2(fn.data(), RAD_F32, rows, W),
                                       t1(sc.data(), RAD_F32, post_on ? 2 : 1), t1(bs.data(), RAD_F32, rows),
                                       t2(Xc.data(), RAD_BF16, M, n),
                                       post_on ? t2(Pc.data(), RAD_F32, M, hc) : RadTensor{} };
                    std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("hc", hc), pi("rows", rows),
                                                pf("eps", 1e-5), pf("hc_eps", 1e-6), ps("dtype", "bf16") };
                    if (post_on) p.push_back(pf("post_mag", 2.0));
                    RadArgs a{}; a.t = t; a.n_t = 6; a.p = p.data(); a.n_p = (int)p.size();
                    a.world_size = 1;
                    REQUIRE_EQ(k_pre->launch(&a, nullptr), RAD_OK);
                }
                {
                    RadTensor t[3] = { t2(Xc.data(), RAD_BF16, M, n), t1(wn.data(), RAD_F32, n),
                                       t2(XNc.data(), RAD_BF16, M, n) };
                    RadParam p[4] = { pi("M", M), pi("n", n), pf("eps", 1e-6), ps("dtype", "bf16") };
                    RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 4; a.world_size = 1;
                    REQUIRE_EQ(k_norm->launch(&a, nullptr), RAD_OK);
                }
                if (codes_on) {
                    RadTensor t[3] = { t2(XNc.data(), RAD_BF16, M, n), t2(XQc.data(), RAD_I8, M, n),
                                       t1(XSc.data(), RAD_F32, M) };
                    RadParam p[4] = { pi("M", M), pi("n", n), pi("group", 128), ps("dtype", "bf16") };
                    RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 4; a.world_size = 1;
                    REQUIRE_EQ(k_hq->launch(&a, nullptr), RAD_OK);
                }

                RadTensor tf[17] = {
                    t2(key.data(), RAD_BF16, M, W), t2(val.data(), RAD_BF16, M, n),
                    t1(mask.data(), RAD_I32, M), t1(wk.data(), RAD_F32, W), t1(wq.data(), RAD_F32, W),
                    t1(wv.data(), RAD_F32, n), t1(wb.data(), RAD_F32, W),
                    t2(Hf.data(), RAD_BF16, M, W), t2(fn.data(), RAD_F32, rows, W),
                    t1(sc.data(), RAD_F32, post_on ? 2 : 1), t1(bs.data(), RAD_F32, rows),
                    t1(wn.data(), RAD_F32, n), t2(XNf.data(), RAD_BF16, M, n),
                    post_on ? t2(Pf.data(), RAD_F32, M, hc) : RadTensor{},
                    codes_on ? RadTensor{} : t2(Xf.data(), RAD_BF16, M, n),
                    codes_on ? t2(XQf.data(), RAD_I8, M, n) : RadTensor{},
                    codes_on ? t2(XSf.data(), RAD_F32, M, n / 128) : RadTensor{}
                };
                std::vector<RadParam> pf_ = {
                    pi("M", M), pi("n", n), pi("hc", hc), pi("rows", rows),
                    pf("engram_eps", 0.0078125), pf("eps", 1e-6), pf("ihc_eps", 1e-5),
                    pf("hc_eps", 1e-6), ps("dtype", "bf16")
                };
                if (post_on) pf_.push_back(pf("post_mag", 2.0));
                if (codes_on) pf_.push_back(pi("group", 128));
                RadArgs af{}; af.t = tf; af.n_t = 17; af.p = pf_.data(); af.n_p = (int)pf_.size();
                af.world_size = 1;
                REQUIRE_EQ(k_fused->launch(&af, nullptr), RAD_OK);

                CHECK(Hf == Hc);
                CHECK(XNf == XNc);
                if (post_on) CHECK(Pf == Pc);
                if (!codes_on) CHECK(Xf == Xc);
                if (codes_on) {
                    CHECK(XQf == XQc);
                    CHECK(XSf == XSc);
                }
            }
        }
    }
}

RAD_TEST_MAIN()
#endif
