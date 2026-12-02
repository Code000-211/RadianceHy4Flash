/* lora_ops_test.cpp -- lora_shrink and lora_expand in libref and libavx, over one case matrix.
 *
 * The matrix and the checks are tests/r4d_emu/lora_cases.h's, the same ones the r4d emulator test
 * holds libr4d's kernels to: M in {1, 3, 17, 64, 130}, R in {16, 32, 48}, S = 4, K and N in
 * {64, 256, 1000}, `a` bf16 or E4M3 with a 128-column scale stream (and f16, f32, E5M2, i8 once),
 * `y` bf16, f32 (and f16), `a`/`y` as column slices, slots mixing -1, -5, 0..3 and S. Each library
 * is held separately to the same double-precision sums -- so libref and libavx agree with each
 * other to twice the bound -- and to the base-row contract by bytes: shrink leaves a sentinel NaN
 * in a base row of `t`, expand leaves a base row of `y` exactly as it was, -0 included.
 *
 * avx_check already compares libavx with libref at every ISA level on drawn geometries; what this
 * adds is the hand-built part a draw cannot reach: the -1 and -5 spellings of a base row (a draw
 * never produces a negative slot), the sentinel and -0 bytes, and wide row strides on `a`, its
 * scale and `y`. libavx is run at every level this machine executes.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_device.h"
#include "r4d_emu/lora_cases.h"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

struct Lib {
    void* h = nullptr;
    lora_cases::LaunchFn shrink = nullptr, expand = nullptr, expand_mm = nullptr;
    int (*isa_force)(int) = nullptr;
    const char* (*isa_name)(int) = nullptr;
    int (*count)(void) = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;

    const RadKernelInfo* row(const char* name) const {
        if (!count || !at) return nullptr;
        for (int i = 0; i < count(); ++i) {
            const RadKernelInfo* k = at(i);
            if (k && k->name && !std::strcmp(k->name, name)) return k;
        }
        return nullptr;
    }
};

Lib open_lib(const char* so) {
    Lib L;
    std::vector<std::string> paths;
    if (const char* home = std::getenv("RADIANCE_HOME"))
        paths.push_back(std::string(home) + "/kernels/" + so);
    paths.push_back(std::string("radiance_home/kernels/") + so);
    paths.push_back(std::string("build/radiance_home/kernels/") + so);
    for (auto& p : paths) {
        L.h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (L.h) break;
    }
    if (!L.h) return L;
    /* As the loader does: libavx builds its fp8 decode table here, and a launch before it reads
     * every scalar-path fp8 code as 0. */
    auto open = (int (*)(void))dlsym(L.h, "rad_plugin_open");
    if (open && open() < 0) return L;
    L.count = (int (*)(void))dlsym(L.h, "rad_kernel_count");
    L.at = (const RadKernelInfo* (*)(int))dlsym(L.h, "rad_kernel_at");
    L.isa_force = (int (*)(int))dlsym(L.h, "avx_isa_force");
    L.isa_name = (const char* (*)(int))dlsym(L.h, "avx_isa_name");
    if (!L.count || !L.at) return L;
    for (int i = 0; i < L.count(); ++i) {
        const RadKernelInfo* k = L.at(i);
        if (!k || !k->op) continue;
        if (!std::strcmp(k->op, "lora_shrink") && !L.shrink) L.shrink = k->launch;
        if (!std::strcmp(k->op, "lora_expand") && !L.expand) L.expand = k->launch;
        if (!std::strcmp(k->op, "lora_expand_mm") && !L.expand_mm) L.expand_mm = k->launch;
    }
    return L;
}

bool has_real_device() {
    RadDeviceProps p{};
    return rad_dev_props(0, &p) == RAD_OK && !p.is_host_backend && rad_dev_set(0) == RAD_OK;
}

RadTensor make_strided(void* data, uint32_t dt, std::initializer_list<int64_t> sh,
                       std::initializer_list<int64_t> st) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)sh.size();
    int i = 0;
    for (int64_t d : sh) t.shape[i++] = d;
    i = 0;
    for (int64_t s : st) t.stride[i++] = s;
    return t;
}

RadTensor make_packed(void* data, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)sh.size();
    int i = 0;
    for (int64_t d : sh) t.shape[i++] = d;
    int64_t acc = 1;
    for (int j = (int)t.rank - 1; j >= 0; --j) {
        t.stride[j] = acc;
        acc *= t.shape[j];
    }
    return t;
}

}  /* namespace */

TEST(lora_libref_and_libavx_over_the_matrix) {
    const Lib ref = open_lib("libref.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(ref.expand != nullptr);
    const Lib avx = open_lib("libavx.so");
    REQUIRE(avx.shrink != nullptr);
    REQUIRE(avx.expand != nullptr);
    /* Every ISA level the machine executes; a level the CPU lacks is clamped by avx_isa_force and
     * then not counted, as avx_check does. Without the symbol, the level libavx picked itself. */
    const int levels = avx.isa_force ? 4 : 1;
    for (int lvl = 0; lvl < levels; ++lvl) {
        if (avx.isa_force && avx.isa_force(lvl) != lvl) continue;
        std::vector<lora_cases::Impl> impls = {
            { "libref", ref.shrink, ref.expand, false },
            { "libavx", avx.shrink, avx.expand, false },
        };
        lora_cases::Tally T;
        lora_cases::run_matrix(T, impls, 11 + (unsigned)lvl);
        std::fprintf(stderr, "    libavx at %s: %d implementation-cases, %d failure(s); worst "
                     "|err|/tol shrink %.3f, expand %.3f\n",
                     avx.isa_name ? avx.isa_name(lvl) : "its own level", T.cases, T.fails,
                     T.worst_shrink, T.worst_expand);
        CHECK(T.cases > 0);
        CHECK_EQ(T.fails, 0);
    }
    if (avx.isa_force) avx.isa_force(3);           /* back to the highest the machine allows */
}

TEST(lora_shrink_and_expand_reject_signed_int64_overflow) {
    const Lib ref = open_lib("libref.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(ref.expand != nullptr);
    const Lib avx = open_lib("libavx.so");
    REQUIRE(avx.shrink != nullptr);
    REQUIRE(avx.expand != nullptr);

    auto make_t = [](void* data, uint32_t dt, std::initializer_list<int64_t> sh) {
        RadTensor t{};
        t.data = data;
        t.dtype = dt;
        t.rank = (uint32_t)sh.size();
        int i = 0;
        for (int64_t d : sh) t.shape[i++] = d;
        int64_t acc = 1;
        for (int j = (int)t.rank - 1; j >= 0; --j) {
            t.stride[j] = acc;
            acc *= t.shape[j];
        }
        return t;
    };

    uint16_t dummy_u16[4] = {};
    float    dummy_f32[4] = {};
    int32_t  dummy_sl[4]  = { -1, -1, -1, -1 };

    for (const Lib& lib : { ref, avx }) {
        /* Case 1: S * R * K = 2^20 * 2^16 * 2^28 = 2^64 == 0 (mod 2^64) against 1-elem LA. */
        {
            const int64_t S = 1LL << 20, R = 65536, K = 1LL << 28;
            RadTensor ts[5] = {
                make_t(dummy_u16, RAD_BF16, { 1, K }),
                RadTensor{},
                make_t(dummy_sl, RAD_I32, { 1 }),
                make_t(dummy_u16, RAD_BF16, { 1, 1, 1 }),
                make_t(dummy_f32, RAD_F32, { 1, R }),
            };
            const RadParam ps[3] = { RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S) };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 3;
            CHECK_EQ(lib.shrink(&a, nullptr), RAD_E_SHAPE);
        }
        /* Case 2: M * K overflows signed int64_t in shrink. */
        {
            const int64_t M = 1LL << 36, K = 1LL << 28, R = 16, S = 1;
            RadTensor ts[5] = {
                make_t(dummy_u16, RAD_BF16, { 1, 1 }),
                RadTensor{},
                make_t(dummy_sl, RAD_I32, { 1 }),
                make_t(dummy_u16, RAD_BF16, { 1, R, K }),
                make_t(dummy_f32, RAD_F32, { M, R }),
            };
            const RadParam ps[3] = { RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S) };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 3;
            CHECK_EQ(lib.shrink(&a, nullptr), RAD_E_SHAPE);
        }
        /* Case 3: S * N * R = 2^20 * 2^28 * 2^16 = 2^64 == 0 (mod 2^64) in expand. */
        {
            const int64_t S = 1LL << 20, R = 65536, N = 1LL << 28;
            RadTensor ts[5] = {
                make_t(dummy_f32, RAD_F32, { 1, R }),
                make_t(dummy_sl, RAD_I32, { 1 }),
                make_t(dummy_u16, RAD_BF16, { 1, 1, 1 }),
                make_t(dummy_f32, RAD_F32, { S, N }),
                make_t(dummy_u16, RAD_BF16, { 1, N }),
            };
            const RadParam ps[3] = { RAD_INT("N", N), RAD_INT("R", R), RAD_INT("S", S) };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 3;
            CHECK_EQ(lib.expand(&a, nullptr), RAD_E_SHAPE);
        }
        /* Case 4: S * N = 2^56 fits in int64_t and SC passes, while S * N * R = 2^64 wraps to 0. */
        {
            const int64_t S = 1LL << 20, R = 256, N = 1LL << 36;
            RadTensor ts[5] = {
                make_t(dummy_f32, RAD_F32, { 1, R }),
                make_t(dummy_sl, RAD_I32, { 1 }),
                make_t(dummy_u16, RAD_BF16, { 1, 1, 1 }),
                make_t(dummy_f32, RAD_F32, { S, N }),
                make_t(dummy_u16, RAD_BF16, { 1, N }),
            };
            const RadParam ps[3] = { RAD_INT("N", N), RAD_INT("R", R), RAD_INT("S", S) };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 3;
            CHECK_EQ(lib.expand(&a, nullptr), RAD_E_SHAPE);
        }
    }
}

TEST(lora_rejects_invalid_rank_and_undersized_strides) {
    /* Also check libr4d_hy4flash LoRA shims when built alongside tests. */
    const Lib r4d = open_lib("libr4d_hy4flash.so");
    if (!r4d.shrink || !r4d.expand) return;

    auto make_t = [](void* data, uint32_t dt, std::initializer_list<int64_t> sh) {
        RadTensor t{};
        t.data = data;
        t.dtype = dt;
        t.rank = (uint32_t)sh.size();
        int i = 0;
        for (int64_t d : sh) t.shape[i++] = d;
        int64_t acc = 1;
        for (int j = (int)t.rank - 1; j >= 0; --j) {
            t.stride[j] = acc;
            acc *= t.shape[j];
        }
        return t;
    };

    alignas(16) uint16_t dummy_u16[256] = {};
    alignas(16) float    dummy_f32[256] = {};
    alignas(16) int32_t  dummy_sl[16]   = { -1, -1, -1, -1 };

    const RadParam ps_sh[3] = { RAD_INT("K", 8), RAD_INT("R", 4), RAD_INT("S", 2) };
    RadTensor sh_ok[5] = {
        make_t(dummy_u16, RAD_BF16, { 2, 8 }),
        RadTensor{},
        make_t(dummy_sl, RAD_I32, { 2 }),
        make_t(dummy_u16, RAD_BF16, { 2, 4, 8 }),
        make_t(dummy_f32, RAD_F32, { 2, 4 }),
    };

    /* 1. rank > RAD_MAX_RANK on X and SL */
    {
        RadTensor ts[5]; std::memcpy(ts, sh_ok, sizeof(sh_ok));
        ts[0].rank = 1000000u;
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_sh; a.n_p = 3;
        CHECK_EQ(r4d.shrink(&a, nullptr), RAD_E_SHAPE);

        std::memcpy(ts, sh_ok, sizeof(sh_ok));
        ts[2].rank = 999u;
        CHECK_EQ(r4d.shrink(&a, nullptr), RAD_E_SHAPE);
    }

    /* 2. Negative / undersized stride[0] on X, LA, T, SL */
    {
        RadTensor ts[5]; std::memcpy(ts, sh_ok, sizeof(sh_ok));
        ts[0].stride[0] = -100;
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_sh; a.n_p = 3;
        CHECK_EQ(r4d.shrink(&a, nullptr), RAD_E_SHAPE);

        std::memcpy(ts, sh_ok, sizeof(sh_ok));
        ts[0].stride[0] = 4; /* < K=8 */
        CHECK_EQ(r4d.shrink(&a, nullptr), RAD_E_SHAPE);

        std::memcpy(ts, sh_ok, sizeof(sh_ok));
        ts[3].stride[0] = 4; /* < R*K=32 */
        CHECK_EQ(r4d.shrink(&a, nullptr), RAD_E_STRIDE);

        std::memcpy(ts, sh_ok, sizeof(sh_ok));
        ts[3].stride[1] = 2; /* < K=8 */
        CHECK_EQ(r4d.shrink(&a, nullptr), RAD_E_STRIDE);

        std::memcpy(ts, sh_ok, sizeof(sh_ok));
        ts[2].stride[0] = 0; /* < 1 */
        CHECK_EQ(r4d.shrink(&a, nullptr), RAD_E_SHAPE);
    }

    /* 3. expand: SC and LB undersized strides + rank > RAD_MAX_RANK */
    const RadParam ps_ex[3] = { RAD_INT("N", 8), RAD_INT("R", 4), RAD_INT("S", 2) };
    RadTensor ex_ok[5] = {
        make_t(dummy_f32, RAD_F32, { 2, 4 }),
        make_t(dummy_sl, RAD_I32, { 2 }),
        make_t(dummy_u16, RAD_BF16, { 2, 8, 4 }),
        make_t(dummy_f32, RAD_F32, { 2, 8 }),
        make_t(dummy_u16, RAD_BF16, { 2, 8 }),
    };
    {
        RadTensor ts[5]; std::memcpy(ts, ex_ok, sizeof(ex_ok));
        ts[2].stride[1] = 2; /* < R=4 */
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_ex; a.n_p = 3;
        CHECK_EQ(r4d.expand(&a, nullptr), RAD_E_STRIDE);

        std::memcpy(ts, ex_ok, sizeof(ex_ok));
        ts[3].stride[0] = -8;
        CHECK_EQ(r4d.expand(&a, nullptr), RAD_E_STRIDE);

        std::memcpy(ts, ex_ok, sizeof(ex_ok));
        ts[3].rank = 7u;
        CHECK_EQ(r4d.expand(&a, nullptr), RAD_E_SHAPE);
    }
}

TEST(lora_rank3_rank4_outer_stride_validation_and_host_parity) {
    const Lib ref = open_lib("libref.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(ref.expand != nullptr);
    REQUIRE(ref.expand_mm != nullptr);
    const Lib avx = open_lib("libavx.so");
    REQUIRE(avx.shrink != nullptr);
    REQUIRE(avx.expand != nullptr);
    REQUIRE(avx.expand_mm != nullptr);

    /* 1. libr4d_hy4flash outer-axis broadcast rejections across all LoRA rows. */
    const Lib r4d = open_lib("libr4d_hy4flash.so");
    if (r4d.h) {
        const RadKernelInfo* sh_rows[] = {
            r4d.row("lora_shrink_scalar"),
            r4d.row("lora_shrink_wmma"),
        };
        const RadKernelInfo* ex_rows[] = {
            r4d.row("lora_expand_scalar"),
            r4d.row("lora_expand_tiled"),
            r4d.row("lora_expand_mm_wmma"),
        };

        alignas(16) uint16_t dummy_u16[512] = {};
        alignas(16) float    dummy_f32[512] = {};
        alignas(16) int32_t  dummy_sl[16]   = { -1, -1, -1, -1 };

        const int64_t K = 16, R = 4, N = 16, S = 4;
        const RadParam ps_sh[3] = { RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S) };
        const RadParam ps_ex[3] = { RAD_INT("N", N), RAD_INT("R", R), RAD_INT("S", S) };

        for (const RadKernelInfo* k : sh_rows) {
            if (!k || !k->launch) continue;
            const RadTensor base_sh[5] = {
                make_packed(dummy_u16, RAD_BF16, { 2, K }),
                RadTensor{},
                make_packed(dummy_sl, RAD_I32, { 2 }),
                make_packed(dummy_u16, RAD_BF16, { S, R, K }),
                make_packed(dummy_f32, RAD_F32, { 2, R }),
            };
            RadTensor ts[5];
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_sh; a.n_p = 3;

            /* Rank-3 {2, 1, cols} with stride={0, cols, 1} must be rejected on X, T, SL. */
            std::memcpy(ts, base_sh, sizeof(base_sh));
            ts[0] = make_strided(dummy_u16, RAD_BF16, { 2, 1, K }, { 0, K, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_sh, sizeof(base_sh));
            ts[4] = make_strided(dummy_f32, RAD_F32, { 2, 1, R }, { 0, R, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_sh, sizeof(base_sh));
            ts[2] = make_strided(dummy_sl, RAD_I32, { 2, 1, 1 }, { 0, 1, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            /* Rank-4 {2, 1, 2, cols} with stride={0, 0, cols, 1} must be rejected on X, T, SL. */
            const RadTensor base_sh4[5] = {
                make_packed(dummy_u16, RAD_BF16, { 4, K }),
                RadTensor{},
                make_packed(dummy_sl, RAD_I32, { 4 }),
                make_packed(dummy_u16, RAD_BF16, { S, R, K }),
                make_packed(dummy_f32, RAD_F32, { 4, R }),
            };
            std::memcpy(ts, base_sh4, sizeof(base_sh4));
            ts[0] = make_strided(dummy_u16, RAD_BF16, { 2, 1, 2, K }, { 0, 0, K, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_sh4, sizeof(base_sh4));
            ts[4] = make_strided(dummy_f32, RAD_F32, { 2, 1, 2, R }, { 0, 0, R, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_sh4, sizeof(base_sh4));
            ts[2] = make_strided(dummy_sl, RAD_I32, { 2, 1, 2, 1 }, { 0, 0, 1, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            /* Rank-4 {2, 1, 2, 1} with stride={0, 0, 1, 1} on XS (a_scale) with FP8 E4M3. */
            std::memcpy(ts, base_sh4, sizeof(base_sh4));
            ts[0].dtype = RAD_F8E4M3;
            ts[1] = make_strided(dummy_f32, RAD_F32, { 2, 1, 2, 1 }, { 0, 0, 1, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);
        }

        for (const RadKernelInfo* k : ex_rows) {
            if (!k || !k->launch) continue;
            const RadTensor base_ex[5] = {
                make_packed(dummy_f32, RAD_F32, { 2, R }),
                make_packed(dummy_sl, RAD_I32, { 2 }),
                make_packed(dummy_u16, RAD_BF16, { S, N, R }),
                make_packed(dummy_f32, RAD_F32, { S, N }),
                make_packed(dummy_u16, RAD_BF16, { 2, N }),
            };
            RadTensor ts[5];
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_ex; a.n_p = 3;

            /* Rank-3 {2, 1, cols} with stride={0, cols, 1} must be rejected on T, SL, SC, Y. */
            std::memcpy(ts, base_ex, sizeof(base_ex));
            ts[0] = make_strided(dummy_f32, RAD_F32, { 2, 1, R }, { 0, R, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_ex, sizeof(base_ex));
            ts[1] = make_strided(dummy_sl, RAD_I32, { 2, 1, 1 }, { 0, 1, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_ex, sizeof(base_ex));
            ts[3] = make_strided(dummy_f32, RAD_F32, { 2, 1, N }, { 0, N, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_ex, sizeof(base_ex));
            ts[4] = make_strided(dummy_u16, RAD_BF16, { 2, 1, N }, { 0, N, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            /* Rank-4 {2, 1, 2, cols} with stride={0, 0, cols, 1} must be rejected. */
            const RadTensor base_ex4[5] = {
                make_packed(dummy_f32, RAD_F32, { 4, R }),
                make_packed(dummy_sl, RAD_I32, { 4 }),
                make_packed(dummy_u16, RAD_BF16, { S, N, R }),
                make_packed(dummy_f32, RAD_F32, { S, N }),
                make_packed(dummy_u16, RAD_BF16, { 4, N }),
            };
            std::memcpy(ts, base_ex4, sizeof(base_ex4));
            ts[0] = make_strided(dummy_f32, RAD_F32, { 2, 1, 2, R }, { 0, 0, R, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_ex4, sizeof(base_ex4));
            ts[3] = make_strided(dummy_f32, RAD_F32, { 2, 1, 2, N }, { 0, 0, N, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);

            std::memcpy(ts, base_ex4, sizeof(base_ex4));
            ts[4] = make_strided(dummy_u16, RAD_BF16, { 2, 1, 2, N }, { 0, 0, N, 1 });
            CHECK(k->launch(&a, nullptr) != RAD_OK);
        }
    }

    /* 2. Host (libref + libavx) acceptance & exact output for valid rank-3 {1, 2, K} stride={0, K, 1}
     *    and rank-4 {2, 1, 2, K} stride={2*K, 0, K, 1}. */
    auto run_host_valid = [&](const Lib& lib, int64_t M, int64_t K, int64_t R, int64_t N, int64_t S,
                              bool rank4) {
        std::vector<uint16_t> x((size_t)(M * K));
        std::vector<uint16_t> la((size_t)(S * R * K));
        std::vector<uint16_t> lb((size_t)(S * N * R));
        std::vector<float>    sc((size_t)(S * N));
        std::vector<int32_t>  sl((size_t)M);
        for (int64_t m = 0; m < M; ++m) sl[(size_t)m] = (int32_t)(m % S);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = rad_f32_to_bf16(0.25f * (float)((int)(i % 7) - 3));
        for (size_t i = 0; i < la.size(); ++i)
            la[i] = rad_f32_to_bf16(0.5f * (float)((int)(i % 5) - 2));
        for (size_t i = 0; i < lb.size(); ++i)
            lb[i] = rad_f32_to_bf16(0.5f * (float)((int)(i % 5) - 2));
        for (size_t i = 0; i < sc.size(); ++i)
            sc[i] = 0.25f * (float)((i % 4) + 1);

        std::vector<float> t_out((size_t)(M * R), 0.0f), t_want((size_t)(M * R), 0.0f);
        std::vector<uint16_t> y_out((size_t)(M * N)), y_want((size_t)(M * N));
        for (size_t i = 0; i < y_out.size(); ++i) {
            uint16_t v = rad_f32_to_bf16(0.125f * (float)(i % 9));
            y_out[i] = v;
            y_want[i] = v;
        }
        for (int64_t m = 0; m < M; ++m) {
            const int64_t s = sl[(size_t)m];
            for (int64_t j = 0; j < R; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    acc += rad_bf16_to_f32(x[(size_t)(m * K + k)]) *
                           rad_bf16_to_f32(la[(size_t)((s * R + j) * K + k)]);
                }
                t_want[(size_t)(m * R + j)] = acc;
            }
            for (int64_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int64_t j = 0; j < R; ++j) {
                    acc += t_want[(size_t)(m * R + j)] *
                           rad_bf16_to_f32(lb[(size_t)((s * N + n) * R + j)]);
                }
                const float d = sc[(size_t)(s * N + n)] * acc;
                y_want[(size_t)(m * N + n)] =
                    rad_f32_to_bf16(rad_bf16_to_f32(y_want[(size_t)(m * N + n)]) + d);
            }
        }

        RadTensor tx = rank4
            ? make_strided(x.data(), RAD_BF16, { 2, 1, 2, K }, { 2 * K, 0, K, 1 })
            : make_strided(x.data(), RAD_BF16, { 1, 2, K }, { 0, K, 1 });
        RadTensor tt = rank4
            ? make_strided(t_out.data(), RAD_F32, { 2, 1, 2, R }, { 2 * R, 0, R, 1 })
            : make_strided(t_out.data(), RAD_F32, { 1, 2, R }, { 0, R, 1 });
        RadTensor tsl = rank4
            ? make_strided(sl.data(), RAD_I32, { 2, 1, 2, 1 }, { 2, 0, 1, 1 })
            : make_strided(sl.data(), RAD_I32, { 1, 2, 1 }, { 0, 1, 1 });
        RadTensor tla = make_packed(la.data(), RAD_BF16, { S, R, K });
        RadTensor ts_sh[5] = { tx, RadTensor{}, tsl, tla, tt };
        const RadParam ps_sh[3] = { RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S) };
        RadArgs a_sh{}; a_sh.t = ts_sh; a_sh.n_t = 5; a_sh.p = ps_sh; a_sh.n_p = 3;
        REQUIRE_EQ(lib.shrink(&a_sh, nullptr), RAD_OK);
        for (size_t i = 0; i < t_out.size(); ++i)
            CHECK(std::fabs(t_out[i] - t_want[i]) <= 1e-4f);

        RadTensor tsc = rank4
            ? make_strided(sc.data(), RAD_F32, { 2, 1, 2, N }, { 2 * N, 0, N, 1 })
            : make_strided(sc.data(), RAD_F32, { 1, 2, N }, { 0, N, 1 });
        RadTensor ty = rank4
            ? make_strided(y_out.data(), RAD_BF16, { 2, 1, 2, N }, { 2 * N, 0, N, 1 })
            : make_strided(y_out.data(), RAD_BF16, { 1, 2, N }, { 0, N, 1 });
        RadTensor tlb = make_packed(lb.data(), RAD_BF16, { S, N, R });
        RadTensor ts_ex[5] = { tt, tsl, tlb, tsc, ty };
        const RadParam ps_ex[3] = { RAD_INT("N", N), RAD_INT("R", R), RAD_INT("S", S) };
        RadArgs a_ex{}; a_ex.t = ts_ex; a_ex.n_t = 5; a_ex.p = ps_ex; a_ex.n_p = 3;
        REQUIRE_EQ(lib.expand(&a_ex, nullptr), RAD_OK);
        for (size_t i = 0; i < y_out.size(); ++i)
            CHECK_EQ(y_out[i], y_want[i]);
    };

    for (const Lib& lib : { ref, avx }) {
        run_host_valid(lib, 2, 16, 4, 16, 2, false); /* {1, 2, K} stride={0, K, 1} */
        run_host_valid(lib, 4, 16, 4, 16, 4, true);  /* {2, 1, 2, K} stride={2*K, 0, K, 1} */
    }
}

TEST(lora_r4d_rank3_rank4_outer_stride_gpu_parity) {
    if (!has_real_device()) {
        radtest::skip("requires real device");
        return;
    }
    const Lib ref = open_lib("libref.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(ref.expand != nullptr);
    REQUIRE(ref.expand_mm != nullptr);
    const Lib r4d = open_lib("libr4d_hy4flash.so");
    REQUIRE(r4d.h != nullptr);

    const RadKernelInfo* sh_rows[] = {
        r4d.row("lora_shrink_scalar"),
        r4d.row("lora_shrink_wmma"),
    };
    const RadKernelInfo* ex_rows[] = {
        r4d.row("lora_expand_scalar"),
        r4d.row("lora_expand_tiled"),
        r4d.row("lora_expand_mm_wmma"),
    };
    for (const auto* r : sh_rows) REQUIRE(r != nullptr);
    for (const auto* r : ex_rows) REQUIRE(r != nullptr);

    RadStream stream = nullptr;
    REQUIRE_EQ(rad_stream_create(&stream, 0), RAD_OK);

    auto dev_alloc_copy = [&](const void* src, size_t bytes) -> void* {
        void* p = rad_dev_alloc((int64_t)(bytes + 64), RAD_MEM_DEVICE);
        CHECK(p != nullptr);
        if (p && src && bytes) CHECK_EQ(rad_memcpy_async(p, src, (int64_t)bytes, stream), RAD_OK);
        return p;
    };

    /* 1. GPU canary rejection checks for {2, 1, K} stride={0, K, 1} and {2, 1, 2, K} stride={0, 0, K, 1}. */
    {
        const int64_t K = 8, R = 4, N = 8, S = 2;
        std::vector<uint16_t> h_x(K, rad_f32_to_bf16(1.0f));
        std::vector<uint16_t> h_la((size_t)(S * R * K), rad_f32_to_bf16(1.0f));
        std::vector<uint16_t> h_lb((size_t)(S * N * R), rad_f32_to_bf16(1.0f));
        std::vector<float>    h_sc((size_t)(S * N), 1.0f);
        std::vector<int32_t>  h_sl = { 0, 1, 0, 1 };
        std::vector<float>    h_t((size_t)(2 * R), 0.0f);
        std::vector<uint16_t> h_y((size_t)(2 * N), 0u);
        const uint32_t kCanary = 0xdeadbeefu;
        std::memcpy(h_t.data() + R, &kCanary, sizeof(kCanary));
        std::memcpy(h_y.data() + N, &kCanary, sizeof(kCanary));

        void* d_x  = dev_alloc_copy(h_x.data(), h_x.size() * sizeof(uint16_t));
        void* d_la = dev_alloc_copy(h_la.data(), h_la.size() * sizeof(uint16_t));
        void* d_lb = dev_alloc_copy(h_lb.data(), h_lb.size() * sizeof(uint16_t));
        void* d_sc = dev_alloc_copy(h_sc.data(), h_sc.size() * sizeof(float));
        void* d_sl = dev_alloc_copy(h_sl.data(), h_sl.size() * sizeof(int32_t));
        void* d_t  = dev_alloc_copy(h_t.data(), h_t.size() * sizeof(float));
        void* d_y  = dev_alloc_copy(h_y.data(), h_y.size() * sizeof(uint16_t));
        REQUIRE(d_x && d_la && d_lb && d_sc && d_sl && d_t && d_y);
        REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);

        const RadParam ps_sh[3] = { RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S) };
        const RadParam ps_ex[3] = { RAD_INT("N", N), RAD_INT("R", R), RAD_INT("S", S) };

        for (const RadKernelInfo* k : sh_rows) {
            RadTensor ts[5] = {
                make_packed(d_x, RAD_BF16, { 1, K }),
                RadTensor{},
                make_packed(d_sl, RAD_I32, { 2 }),
                make_packed(d_la, RAD_BF16, { S, R, K }),
                make_strided(d_t, RAD_F32, { 2, 1, R }, { 0, R, 1 }),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_sh; a.n_p = 3;
            CHECK(k->launch(&a, stream) != RAD_OK);

            ts[4] = make_strided(d_t, RAD_F32, { 2, 1, 2, R }, { 0, 0, R, 1 });
            CHECK(k->launch(&a, stream) != RAD_OK);
        }
        for (const RadKernelInfo* k : ex_rows) {
            RadTensor ts[5] = {
                make_strided(d_t, RAD_F32, { 2, R }, { R, 1 }),
                make_packed(d_sl, RAD_I32, { 2 }),
                make_packed(d_lb, RAD_BF16, { S, N, R }),
                make_packed(d_sc, RAD_F32, { S, N }),
                make_strided(d_y, RAD_BF16, { 2, 1, N }, { 0, N, 1 }),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_ex; a.n_p = 3;
            CHECK(k->launch(&a, stream) != RAD_OK);

            ts[4] = make_strided(d_y, RAD_BF16, { 2, 1, 2, N }, { 0, 0, N, 1 });
            CHECK(k->launch(&a, stream) != RAD_OK);
        }
        REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
        uint32_t got_t = 0, got_y = 0;
        REQUIRE_EQ(rad_memcpy_async(&got_t, (const float*)d_t + R, sizeof(got_t), stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(&got_y, (const uint16_t*)d_y + N, sizeof(got_y), stream), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
        CHECK_EQ(got_t, kCanary);
        CHECK_EQ(got_y, kCanary);

        for (void* p : { d_x, d_la, d_lb, d_sc, d_sl, d_t, d_y }) rad_dev_free(p, RAD_MEM_DEVICE);
    }

    /* 2. GPU acceptance & reference parity for {1, 2, K} stride={0, K, 1} and
     *    {2, 1, 2, K} stride={2*K, 0, K, 1}. */
    auto run_gpu_valid = [&](int64_t M, int64_t K, int64_t R, int64_t N, int64_t S, bool rank4) {
        std::vector<uint16_t> h_x((size_t)(M * K));
        std::vector<uint16_t> h_la((size_t)(S * R * K));
        std::vector<uint16_t> h_lb((size_t)(S * N * R));
        std::vector<float>    h_sc((size_t)(S * N));
        std::vector<int32_t>  h_sl((size_t)M);
        for (int64_t m = 0; m < M; ++m) h_sl[(size_t)m] = (int32_t)(m % S);
        for (size_t i = 0; i < h_x.size(); ++i)
            h_x[i] = rad_f32_to_bf16(0.25f * (float)((int)(i % 7) - 3));
        for (size_t i = 0; i < h_la.size(); ++i)
            h_la[i] = rad_f32_to_bf16(0.5f * (float)((int)(i % 5) - 2));
        for (size_t i = 0; i < h_lb.size(); ++i)
            h_lb[i] = rad_f32_to_bf16(0.5f * (float)((int)(i % 5) - 2));
        for (size_t i = 0; i < h_sc.size(); ++i)
            h_sc[i] = 0.25f * (float)((i % 4) + 1);

        std::vector<float>    h_t_ref((size_t)(M * R), 0.0f);
        std::vector<uint16_t> h_y0((size_t)(M * N));
        for (size_t i = 0; i < h_y0.size(); ++i)
            h_y0[i] = rad_f32_to_bf16(0.125f * (float)(i % 9));
        std::vector<uint16_t> h_y_ref = h_y0, h_y_mm_ref = h_y0;

        /* Compute reference via libref using the exact same strided rank-3/rank-4 descriptors. */
        const RadParam ps_sh[3] = { RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S) };
        const RadParam ps_ex[3] = { RAD_INT("N", N), RAD_INT("R", R), RAD_INT("S", S) };
        auto mk_shape = [&](void* ptr, uint32_t dt, int64_t cols) -> RadTensor {
            return rank4 ? make_strided(ptr, dt, { 2, 1, 2, cols }, { 2 * cols, 0, cols, 1 })
                         : make_strided(ptr, dt, { 1, 2, cols }, { 0, cols, 1 });
        };

        {
            RadTensor ts[5] = {
                mk_shape(h_x.data(), RAD_BF16, K), RadTensor{},
                mk_shape(h_sl.data(), RAD_I32, 1),
                make_packed(h_la.data(), RAD_BF16, { S, R, K }),
                mk_shape(h_t_ref.data(), RAD_F32, R),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_sh; a.n_p = 3;
            REQUIRE_EQ(ref.shrink(&a, nullptr), RAD_OK);
        }
        {
            RadTensor ts[5] = {
                mk_shape(h_t_ref.data(), RAD_F32, R),
                mk_shape(h_sl.data(), RAD_I32, 1),
                make_packed(h_lb.data(), RAD_BF16, { S, N, R }),
                mk_shape(h_sc.data(), RAD_F32, N),
                mk_shape(h_y_ref.data(), RAD_BF16, N),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_ex; a.n_p = 3;
            REQUIRE_EQ(ref.expand(&a, nullptr), RAD_OK);

            ts[4] = mk_shape(h_y_mm_ref.data(), RAD_BF16, N);
            REQUIRE_EQ(ref.expand_mm(&a, nullptr), RAD_OK);
        }

        void* d_x  = dev_alloc_copy(h_x.data(), h_x.size() * sizeof(uint16_t));
        void* d_la = dev_alloc_copy(h_la.data(), h_la.size() * sizeof(uint16_t));
        void* d_lb = dev_alloc_copy(h_lb.data(), h_lb.size() * sizeof(uint16_t));
        void* d_sc = dev_alloc_copy(h_sc.data(), h_sc.size() * sizeof(float));
        void* d_sl = dev_alloc_copy(h_sl.data(), h_sl.size() * sizeof(int32_t));
        void* d_t  = dev_alloc_copy(nullptr, h_t_ref.size() * sizeof(float));
        void* d_y  = dev_alloc_copy(nullptr, h_y0.size() * sizeof(uint16_t));
        REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);

        for (const RadKernelInfo* k : sh_rows) {
            REQUIRE_EQ(rad_memset_async(d_t, 0, (int64_t)(h_t_ref.size() * sizeof(float)), stream), RAD_OK);
            REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
            RadTensor ts[5] = {
                mk_shape(d_x, RAD_BF16, K), RadTensor{},
                mk_shape(d_sl, RAD_I32, 1),
                make_packed(d_la, RAD_BF16, { S, R, K }),
                mk_shape(d_t, RAD_F32, R),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_sh; a.n_p = 3;
            REQUIRE_EQ(k->launch(&a, stream), RAD_OK);
            std::vector<float> h_t_got(h_t_ref.size());
            REQUIRE_EQ(rad_memcpy_async(h_t_got.data(), d_t, (int64_t)(h_t_got.size() * sizeof(float)), stream),
                       RAD_OK);
            REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
            for (size_t i = 0; i < h_t_got.size(); ++i)
                CHECK(std::fabs(h_t_got[i] - h_t_ref[i]) <= 1e-4f);
        }

        REQUIRE_EQ(rad_memcpy_async(d_t, h_t_ref.data(), (int64_t)(h_t_ref.size() * sizeof(float)), stream),
                   RAD_OK);
        for (const RadKernelInfo* k : ex_rows) {
            REQUIRE_EQ(rad_memcpy_async(d_y, h_y0.data(), (int64_t)(h_y0.size() * sizeof(uint16_t)), stream),
                       RAD_OK);
            REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
            RadTensor ts[5] = {
                mk_shape(d_t, RAD_F32, R),
                mk_shape(d_sl, RAD_I32, 1),
                make_packed(d_lb, RAD_BF16, { S, N, R }),
                mk_shape(d_sc, RAD_F32, N),
                mk_shape(d_y, RAD_BF16, N),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps_ex; a.n_p = 3;
            REQUIRE_EQ(k->launch(&a, stream), RAD_OK);
            std::vector<uint16_t> h_y_got(h_y0.size());
            REQUIRE_EQ(rad_memcpy_async(h_y_got.data(), d_y, (int64_t)(h_y_got.size() * sizeof(uint16_t)), stream),
                       RAD_OK);
            REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
            const auto& want = (std::strcmp(k->name, "lora_expand_mm_wmma") == 0) ? h_y_mm_ref : h_y_ref;
            for (size_t i = 0; i < h_y_got.size(); ++i)
                CHECK_EQ(h_y_got[i], want[i]);
        }

        for (void* p : { d_x, d_la, d_lb, d_sc, d_sl, d_t, d_y }) rad_dev_free(p, RAD_MEM_DEVICE);
    };

    run_gpu_valid(2, 16, 4, 16, 2, false); /* {1, 2, K} stride={0, K, 1} */
    run_gpu_valid(4, 16, 4, 16, 4, true);  /* {2, 1, 2, K} stride={2*K, 0, K, 1} */

    rad_stream_destroy(stream);
}

RAD_TEST_MAIN()
