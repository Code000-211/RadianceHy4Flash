/* tests/r4d_emu: GLM's decode fusions of the MoE block (r4d_glm.hip) on the host SIMT emulator,
 * each byte for byte against the separate launches it replaces.
 *
 * router_sigmoid_topk_scatter against router_sigmoid_topk (the emulated kernel), then moe_scatter's
 * stable counting sort over its ids written out here, then the `fill` of the shared gate with 1:
 * random, tied and NaN ranks (a row with fewer finite ranks than top_k selects expert 0 for its
 * empty slots, and the sort takes those as written), slices and protected experts, rows past 64
 * wrapping over the waves, the sort's bound and its refusal past it. Pitch padding, guards past
 * every output and the gate's untouched rows show an overrun.
 *
 * moe_scatter_inv and moe_gather_inv: the small sort's kernel with the inverse against itself
 * without, and the inverse against the table the gather builds from `sorted`; then moe_gather's
 * kernel reading that inverse against its self-scan (T <= 512) or the prepass's table (above), at
 * GLM's f32 routing weights and bf16 ones, with the ungated shared arm, a sigmoid-gated one and
 * none, and slices that drop slots. moe_scatter's three-pass form (T > 1024) is not exercised
 * here; the card checks it (r4d_selftest --case moe_scatter_inv_i32).
 *
 * moe_gather_inv_i8g through its published entry point (libr4d/r4d_moe.hip), which is where the
 * wave form is chosen and where its refusals live: the sixteen-slot quantising kernel at a decode
 * height, the wide (256-column-wave) one at prefill with bf16 routing weights (and each pinned),
 * the kernel that ran named, the sums against the plain sixteen-slot form's launch and the codes
 * and scales the quantiser's arithmetic applied to the sums the op itself wrote -- the pair the
 * fusion replaces -- then every refusal of its quantising block.
 *
 * moe_gemm_w4a8i8 through its published entry point at the sorted operand (the routed down
 * projection, w4nl64a8i8h): the aligned 64-row block taking one, two and three 256-column tiles in
 * turn over one staged activation (r4d_moe_gemm_pin_down_ng), the 32-row block and the launcher's
 * rule, each byte for byte against the fold written out on the host -- runs around the blocks'
 * bounds, an empty expert, a dropped tail, classes of unequal K and of unequal width (a walked
 * tile past the narrower class, and a block wholly past it) -- then the kernel the rule named and
 * the pin's refusals. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "ref_host.h"
#include "r4d_moe_sort.h"
#include "r4d_moe_gather.h"
#include "r4d_w2.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int32_t kPoison = -77;
constexpr uint16_t kGatePoison = 0x7e57;

/* The published op's entry point and its form pin (libr4d/r4d_moe.hip), driven through their ABI
 * by the launcher case below. */
extern "C" void r4d_moe_gather_pin_form(int form);
extern "C" void r4d_moe_gemm_pin_down_mt(int pin);
extern "C" void r4d_moe_gemm_pin_down_ng(int pin);

RadParam pint(const char* k, int64_t v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

/* moe_scatter's contract: slot i = token * top_k + slot goes to its expert's run in ascending i;
 * an expert outside the slice drops the slot; protected experts are placed last in list order;
 * sorted rows past the live count are -1. */
struct SortModel {
    std::vector<int32_t> sorted, off, cnt;
};
int32_t place_of(int32_t e, int nl, const std::vector<int>& prot) {
    int32_t below = 0;
    for (size_t j = 0; j < prot.size(); ++j) {
        if (prot[j] == e) return nl - (int32_t)prot.size() + (int32_t)j;
        below += prot[j] < e;
    }
    return e - below;
}
SortModel sort_model(const std::vector<int32_t>& ids, int M, int k, int ip, int nl, int base,
                     const std::vector<int>& prot) {
    const int T = M * k;
    std::vector<int32_t> place((size_t)T);
    SortModel s;
    s.cnt.assign((size_t)nl, 0);
    s.off.assign((size_t)nl + 1, 0);
    s.sorted.assign((size_t)T, -1);
    for (int i = 0; i < T; ++i) {
        const int32_t e = ids[(size_t)(i / k) * ip + i % k] - base;
        place[(size_t)i] = e >= 0 && e < nl ? place_of(e, nl, prot) : -1;
        if (place[(size_t)i] >= 0) ++s.cnt[(size_t)place[(size_t)i]];
    }
    for (int e = 0; e < nl; ++e) s.off[(size_t)e + 1] = s.off[(size_t)e] + s.cnt[(size_t)e];
    std::vector<int32_t> seen((size_t)nl, 0);
    for (int i = 0; i < T; ++i)
        if (place[(size_t)i] >= 0) {
            const int32_t e = place[(size_t)i];
            s.sorted[(size_t)(s.off[(size_t)e] + seen[(size_t)e]++)] = i;
        }
    return s;
}

/* The table the gather builds from `sorted` (gather_kernel's self-scan, or its prepass): slot
 * sorted[p] at row p, every other slot -1. */
std::vector<int32_t> inverse_of(const std::vector<int32_t>& sorted) {
    std::vector<int32_t> inv(sorted.size(), -1);
    for (size_t p = 0; p < sorted.size(); ++p)
        if (sorted[p] >= 0) inv[(size_t)sorted[p]] = (int32_t)p;
    return inv;
}

/* moe_scatter's small-form kernel (r4d_moe_sort.h) over contiguous ids, with or without the
 * inverse. */
struct Scatter {
    int rc = RAD_OK;
    std::vector<int32_t> sorted, off, cnt, inv;
};
Scatter scatter_kernel(const std::vector<int32_t>& ids, int nl, int base, const char* protect,
                       bool with_inv) {
    const int T = (int)ids.size();
    Scatter s;
    s.sorted.assign((size_t)T, kPoison);
    s.off.assign((size_t)nl + 1, kPoison);
    s.cnt.assign((size_t)nl, kPoison);
    s.inv.assign((size_t)T, kPoison);
    RadParam pp{};
    pp.key = "protect";
    pp.kind = RAD_P_STR;
    pp.sval = protect;
    RadArgs pa{};
    pa.p = &pp;
    pa.n_p = protect ? 1 : 0;
    r4d_moesort::Protect prot;
    s.rc = r4d_moesort::protect_of(&pa, nl, &prot);
    if (s.rc != RAD_OK) return s;
    if (with_inv)
        R4D_EMIT(nullptr, (r4d_moesort::scatter_small_kernel<true>), dim3(1), dim3(256), 0,
                 ids.data(), s.sorted.data(), s.off.data(), s.cnt.data(), (uint32_t)T, (uint32_t)nl,
                 (int32_t)base, prot, s.inv.data());
    else
        R4D_EMIT(nullptr, (r4d_moesort::scatter_small_kernel<false>), dim3(1), dim3(256), 0,
                 ids.data(), s.sorted.data(), s.off.data(), s.cnt.data(), (uint32_t)T, (uint32_t)nl,
                 (int32_t)base, prot, (int32_t*)nullptr);
    return s;
}

/* A routed layer's W2 control block on the host (abi/rad_w2.h), for the plan behind
 * router_sigmoid_topk_scatter's sort: every place has a "table entry" `tab[x]`, a third of them
 * naming a slot of one of two pinned pools (a miss when routed), the rest an address outside both;
 * `budget` is the list's cap whatever the distinct count. check() holds what a launch left against
 * a host model of the plan: the mask, the counts, the post's number, the mailbox and the copy
 * records, the counters -- and that a launch with nothing to copy posts nothing. */
struct W2Rig {
    RadW2Layer L{};
    std::vector<uint64_t> tab;
    RadW2Box box[RAD_W2_BOXES]{};
    uint32_t head = 0, done = 0;
    RadW2Stats stats{};
    int n = 0;
    uint32_t want_head = 0;
    RadW2Stats want_stats{};
    static constexpr uint64_t kPool0 = 0x100000000ull, kPool1 = 0x200000000ull, kRing = 0x7000000000ull;
    static constexpr uint64_t kStride0 = 0x180000ull, kStride1 = 0x200000ull;

    W2Rig(int n_place, int budget, std::mt19937& rng) : tab((size_t)n_place), n(n_place) {
        L.magic = RAD_W2_MAGIC;
        L.ring = kRing;
        L.slot = kStride1;
        L.done = &done;
        L.box = box;
        L.head = &head;
        L.stats = &stats;
        L.n_expert = (uint32_t)n_place;
        L.group = 2;
        L.pools.n = 2;
        L.pools.lo[0] = kPool0; L.pools.hi[0] = kPool0 + 64 * kStride0; L.pools.stride[0] = kStride0;
        L.pools.lo[1] = kPool1; L.pools.hi[1] = kPool1 + 64 * kStride1; L.pools.stride[1] = kStride1;
        for (int d = 0; d <= RAD_W2_MAX_EXPERT; ++d) L.kmax[d] = (uint8_t)budget;
        for (int x = 0; x < n_place; ++x) {
            const uint32_t r = (uint32_t)rng();
            /* in a pool slot, some bytes into it (the first weight need not start the unit) */
            if (r % 3 == 0)
                tab[(size_t)x] = (r & 8 ? kPool1 + (r >> 8) % 64 * kStride1 : kPool0 + (r >> 8) % 64 * kStride0) +
                                 (r >> 16) % 4096;
            else
                tab[(size_t)x] = 0x9000000000ull + (uint64_t)x * 4096;
            L.ent[x] = r % 17 == 5 ? nullptr : &tab[(size_t)x];       /* an expert with no entry */
            L.mask[x] = 0xAA;
        }
    }
    std::string check(const std::vector<int32_t>& cnt) {
        std::vector<int> miss;
        uint32_t distinct = 0;
        std::vector<uint8_t> want((size_t)n, RAD_W2_RESIDENT);
        for (int x = 0; x < n; ++x) {
            if (cnt[(size_t)x] <= 0) continue;
            ++distinct;
            const uint64_t p = tab[(size_t)x];
            const bool pool = (p >= L.pools.lo[0] && p < L.pools.hi[0]) || (p >= L.pools.lo[1] && p < L.pools.hi[1]);
            if (L.ent[x] && pool) { miss.push_back(x); want[(size_t)x] = RAD_W2_INPLACE; }
        }
        /* the tail serves the first RAD_W2_TAIL_EXPERTS misses; the rest stay in the first pass */
        const size_t all = miss.size();
        if (all > (size_t)RAD_W2_TAIL_EXPERTS) {
            for (size_t j = RAD_W2_TAIL_EXPERTS; j < all; ++j) want[(size_t)miss[j]] = RAD_W2_RESIDENT;
            want_stats.spilled += (uint32_t)(all - RAD_W2_TAIL_EXPERTS);
        }
        const uint32_t k = std::min<uint32_t>((uint32_t)all, L.kmax[distinct]);
        const uint32_t seq = k ? want_head + 1 : 0;
        if (k) ++want_head;
        want_stats.plans += 1;
        want_stats.misses += (uint32_t)all;
        want_stats.posted += k;
        want_stats.posted_n[k] += 1;
        for (uint32_t j = 0; j < k; ++j) want[(size_t)miss[j]] = (uint8_t)(RAD_W2_COPY0 + j);
        if (std::memcmp(L.mask, want.data(), (size_t)n) != 0) return "the mask is not the model's";
        if (L.n_miss != all || L.n_copy != k || L.n_distinct != distinct) return "the counts differ";
        if (L.seq != seq || head != want_head) return "the post's number is wrong";
        if (std::memcmp(&stats, &want_stats, sizeof stats) != 0) return "the counters differ";
        if (!k) return std::string();
        const RadW2Box& b = box[seq % RAD_W2_BOXES];
        if (b.seq != seq || b.n != k || b.group != L.group) return "the mailbox header is wrong";
        if (b.sum != rad_w2_box_sum(seq, k, L.group, b.jobs)) return "the post's sum is not the sum of its words";
        for (uint32_t j = 0; j < k; ++j) {
            const uint64_t p = tab[(size_t)miss[j]];
            const int pi = p >= L.pools.lo[1] ? 1 : 0;
            const uint64_t lo = L.pools.lo[pi], st = L.pools.stride[pi], base = lo + (p - lo) / st * st;
            const uint64_t dst = kRing + (uint64_t)j * L.slot;
            if (b.jobs[j].src != base || b.jobs[j].dst != dst || b.jobs[j].bytes != st)
                return "a job is not the miss's pool slot to its ring slot";
            if (L.copy[j].base != base || L.copy[j].dst != dst || L.copy[j].bytes != st)
                return "a copy record differs from its job";
        }
        return std::string();
    }
};

/* What a routed GEMM's block asks under W2 (r4d_w2.h): whose expert a block of the first pass and
 * of the tail is, and where the tail reads a miss -- the ring only for a posted unit whose list
 * has landed and whose entry still names the pool slot the copy was made from. */
void w2_block_cases(int& cases, int& fails) {
    RadW2Layer L{};
    uint32_t done = 0;
    L.done = &done;
    L.seq = 41;
    L.mask[3] = RAD_W2_INPLACE;
    L.mask[5] = RAD_W2_COPY0;
    L.mask[9] = (uint8_t)(RAD_W2_COPY0 + 1);
    L.copy[0] = { 0x1000, 0x900000, 0x400 };
    L.copy[1] = { 0x2000, 0x900400, 0x400 };
    auto want = [&](bool cond, const char* what) {
        ++cases;
        if (!cond) { std::printf("FAIL W2 block: %s\n", what); ++fails; }
    };
    want(r4d_w2::mine(&L, 0, false) && !r4d_w2::mine(&L, 0, true), "a resident expert is the first pass's");
    want(!r4d_w2::mine(&L, 3, false) && r4d_w2::mine(&L, 3, true), "a miss read in place is the tail's");
    want(!r4d_w2::mine(&L, 5, false) && r4d_w2::mine(&L, 5, true), "a posted miss is the tail's");
    want(r4d_w2::mine(&L, RAD_W2_MAX_EXPERT + 7, false), "a place past the mask is resident");
    bool ring = true;
    const void* p = (const void*)0x1010;
    want(r4d_w2::where(&L, 5, p, &ring) == p && !ring, "a list that has not landed: in place");
    done = RAD_W2_DONE(41, 0);
    want(r4d_w2::where(&L, 5, p, &ring) == p && !ring, "the post's list with no unit landed yet: in place");
    done = RAD_W2_DONE(41, 1);
    want(r4d_w2::where(&L, 5, p, &ring) == (const void*)0x900010 && ring,
         "the list's first unit landed: the ring, at the same offset");
    want(r4d_w2::where(&L, 9, (const void*)0x23ff) == (const void*)0x23ff,
         "its second unit still copying: in place");
    done = RAD_W2_DONE(41, 2);
    want(r4d_w2::where(&L, 9, (const void*)0x23ff) == (const void*)0x9007ff, "the second slot's last byte");
    want(r4d_w2::where(&L, 9, (const void*)0x2400) == (const void*)0x2400, "a pointer past the slot: in place");
    want(r4d_w2::where(&L, 5, (const void*)0x5000, &ring) == (const void*)0x5000 && !ring,
         "an entry that moved off the pool slot: in place");
    want(r4d_w2::where(&L, 3, (const void*)0x1010) == (const void*)0x1010, "a miss without a copy: in place");
    want(r4d_w2::where(&L, 0, (const void*)0x1010) == (const void*)0x1010, "a resident expert: its entry");
    done = RAD_W2_DONE(40, 8);
    want(r4d_w2::where(&L, 5, p) == p, "an older post's list, all of it landed: in place");
    done = RAD_W2_DONE(42, 8);
    want(r4d_w2::where(&L, 5, p) == p, "a later post's word: in place");
    L.seq = 0;
    done = 0;
    want(r4d_w2::where(&L, 5, p) == p, "a layer that posted nothing: in place");
}

struct RouterShape {
    int M, ne, k, norm;
    int mode;              /* 0 random, 1 tied ranks, 2 NaN rows */
    int nl, base;          /* the slice: nl 0 is the whole router */
    const char* protect;
    bool gate;
};

void router_scatter_cases(std::mt19937& rng, int& cases, int& fails) {
    const RouterShape shapes[] = {
        { 1, 288, 8, 1, 0, 0, 0, nullptr, true },      { 2, 288, 8, 1, 0, 0, 0, nullptr, true },
        { 6, 288, 8, 1, 0, 0, 0, nullptr, true },      { 8, 288, 8, 1, 1, 0, 0, nullptr, true },
        { 9, 288, 8, 1, 0, 0, 0, nullptr, false },     { 16, 288, 8, 1, 2, 0, 0, nullptr, true },
        { 17, 288, 8, 1, 0, 0, 0, nullptr, true },     { 24, 288, 8, 1, 1, 0, 0, nullptr, true },
        { 33, 288, 8, 1, 0, 0, 0, nullptr, true },     { 48, 288, 8, 1, 0, 0, 0, nullptr, true },
        { 48, 288, 8, 1, 2, 0, 0, nullptr, true },     { 65, 288, 8, 1, 1, 0, 0, nullptr, true },
        { 100, 288, 8, 0, 0, 0, 0, nullptr, true },    { 128, 288, 8, 1, 0, 0, 0, nullptr, true },
        { 24, 288, 8, 1, 0, 144, 144, nullptr, true }, { 24, 288, 8, 1, 1, 96, 32, "3,7,90", true },
        { 48, 512, 8, 1, 0, 0, 0, nullptr, true },     { 32, 32, 32, 0, 1, 0, 0, nullptr, true },
        { 8, 512, 16, 1, 0, 0, 0, nullptr, true },     { 9, 512, 16, 1, 1, 0, 0, nullptr, true },
        { 16, 512, 16, 1, 2, 0, 0, nullptr, true },    { 5, 300, 10, 1, 2, 0, 0, "0,299", true },
    };
    std::uniform_int_distribution<int> ud(-1000, 1000);
    for (const RouterShape& sh : shapes) {
        const int M = sh.M, ne = sh.ne, k = sh.k, T = M * k;
        const int nl = sh.nl ? sh.nl : ne, base = sh.base;
        const int lp = ne + 5, bp = 2, ip = k + 3, wp = k + 1, gp = 3;
        const float factor = 2.5f;
        std::vector<float> lg((size_t)M * lp), bias((size_t)ne * bp);
        for (auto& v : lg) v = sh.mode == 1 ? (float)(ud(rng) % 8) * 0.5f : (float)ud(rng) / 200;
        for (auto& v : bias)
            v = sh.mode == 1 ? (float)(ud(rng) % 5) * 0.125f : (float)ud(rng) / 2000;
        if (sh.mode == 2)
            for (int r = 0; r < M; r += 2) {
                /* every other row keeps (r % 5) finite ranks, fewer than top_k */
                for (int e = 0; e < ne; ++e) lg[(size_t)r * lp + e] = NAN;
                for (int j = 0; j < r % 5; ++j)
                    lg[(size_t)r * lp + (size_t)(ud(rng) + 1000) % ne] = 0.25f * (float)j;
            }
        std::vector<int> prot;
        if (sh.protect)
            for (const char* p = sh.protect; *p;) {
                char* end = nullptr;
                prot.push_back((int)std::strtol(p, &end, 10));
                p = *end == ',' ? end + 1 : end;
            }

        RadTensor t[8]{};
        t[0].data = lg.data();
        t[0].dtype = RAD_F32;
        t[0].rank = 2;
        t[0].shape[0] = M;
        t[0].shape[1] = ne;
        t[0].stride[0] = lp;
        t[0].stride[1] = 1;
        t[1].data = bias.data();
        t[1].dtype = RAD_F32;
        t[1].rank = 1;
        t[1].shape[0] = ne;
        t[1].stride[0] = bp;
        t[2].dtype = RAD_I32;
        t[2].rank = 2;
        t[2].shape[0] = M;
        t[2].shape[1] = k;
        t[2].stride[0] = ip;
        t[2].stride[1] = 1;
        t[3].dtype = RAD_F32;
        t[3].rank = 2;
        t[3].shape[0] = M;
        t[3].shape[1] = k;
        t[3].stride[0] = wp;
        t[3].stride[1] = 1;
        t[4].dtype = RAD_I32;
        t[4].rank = 1;
        t[4].shape[0] = T;
        t[4].stride[0] = 1;
        t[5].dtype = RAD_I32;
        t[5].rank = 1;
        t[5].shape[0] = nl + 1;
        t[5].stride[0] = 1;
        t[6].dtype = RAD_I32;
        t[6].rank = 1;
        t[6].shape[0] = nl;
        t[6].stride[0] = 1;
        t[7].dtype = RAD_BF16;
        t[7].rank = 2;
        t[7].shape[0] = M;
        t[7].shape[1] = 1;
        t[7].stride[0] = gp;
        t[7].stride[1] = 1;
        std::vector<RadParam> p(9);
        p[0] = { "M", RAD_P_INT, M };
        p[1] = { "n_expert", RAD_P_INT, ne };
        p[2] = { "top_k", RAD_P_INT, k };
        p[3] = { "norm", RAD_P_INT, sh.norm };
        p[4].key = "route_scale";
        p[4].kind = RAD_P_F64;
        p[4].dval = factor;
        p[5].key = "dtype";
        p[5].kind = RAD_P_STR;
        p[5].sval = "f32";
        p[6] = { "n_local", RAD_P_INT, nl };
        p[7] = { "expert_base", RAD_P_INT, base };
        p[8].key = "protect";
        p[8].kind = RAD_P_STR;
        p[8].sval = sh.protect;
        const int n_p = sh.protect ? 9 : 8;

        /* the separate launches: the selection, then the sort and fill modelled */
        std::vector<int32_t> ids_ref((size_t)M * ip, kPoison);
        std::vector<float> w_ref((size_t)M * wp, -7.25f);
        t[2].data = ids_ref.data();
        t[3].data = w_ref.data();
        RadArgs sel{};
        sel.t = t;
        sel.n_t = 4;
        sel.p = p.data();
        sel.n_p = 6;
        ++cases;
        if (r4d_rad_router_sigmoid_topk(&sel, nullptr) != RAD_OK) {
            std::printf("FAIL router_sigmoid_topk launch M=%d ne=%d\n", M, ne);
            ++fails;
            continue;
        }
        const SortModel ref = sort_model(ids_ref, M, k, ip, nl, base, prot);
        /* moe_scatter's own kernel over the ids, contiguous as it reads them, held to the model;
         * with the inverse, which must be the table the gather builds from `sorted`. */
        std::vector<int32_t> flat((size_t)T);
        for (int i = 0; i < T; ++i) flat[(size_t)i] = ids_ref[(size_t)(i / k) * ip + i % k];
        Scatter ks = scatter_kernel(flat, nl, base, sh.protect, true);
        ++cases;
        if (ks.rc != RAD_OK || ks.sorted != ref.sorted || ks.off != ref.off || ks.cnt != ref.cnt ||
            ks.inv != inverse_of(ref.sorted)) {
            std::printf("FAIL moe_scatter kernel against its model at M=%d ne=%d slice %d+%d\n", M,
                        ne, base, nl);
            ++fails;
        }

        for (int with_inv = 0; with_inv < 2; ++with_inv) {
            std::vector<int32_t> ids((size_t)M * ip, kPoison), sorted((size_t)T + 4, kPoison),
                off((size_t)nl + 5, kPoison), cnt((size_t)nl + 4, kPoison),
                inv((size_t)T + 4, kPoison);
            std::vector<float> w((size_t)M * wp, -7.25f);
            std::vector<uint16_t> gate((size_t)(M + 2) * gp, kGatePoison);
            RadTensor tf[9];
            std::memcpy(tf, t, sizeof t);
            tf[2].data = ids.data();
            tf[3].data = w.data();
            tf[4].data = sorted.data();
            tf[5].data = off.data();
            tf[6].data = cnt.data();
            tf[7].data = sh.gate ? gate.data() : nullptr;
            tf[8] = tf[4];
            tf[8].data = inv.data();
            RadArgs a{};
            a.t = tf;
            a.n_t = with_inv ? 9 : 8;
            a.p = p.data();
            a.n_p = n_p;
            ++cases;
            const int rc = r4d_rad_router_sigmoid_topk_scatter(&a, nullptr);
            int bad = 0;
            bad += ids != ids_ref;
            bad += std::memcmp(w.data(), w_ref.data(), w.size() * 4) != 0;
            bad += std::memcmp(sorted.data(), ks.sorted.data(), (size_t)T * 4) != 0;
            bad += std::memcmp(off.data(), ks.off.data(), (size_t)(nl + 1) * 4) != 0;
            bad += std::memcmp(cnt.data(), ks.cnt.data(), (size_t)nl * 4) != 0;
            if (with_inv) bad += std::memcmp(inv.data(), ks.inv.data(), (size_t)T * 4) != 0;
            for (int i = 0; i < 4; ++i)
                bad += sorted[(size_t)T + i] != kPoison || off[(size_t)nl + 1 + i] != kPoison ||
                       cnt[(size_t)nl + i] != kPoison || inv[(size_t)T + i] != kPoison;
            if (!with_inv)
                for (int i = 0; i < T; ++i) bad += inv[(size_t)i] != kPoison;
            for (int r = 0; r < M + 2; ++r)
                for (int c = 0; c < gp; ++c) {
                    const uint16_t want = sh.gate && r < M && c == 0 ? 0x3f80 : kGatePoison;
                    bad += gate[(size_t)r * gp + c] != want;
                }
            if (rc != RAD_OK || bad) {
                std::printf(
                    "FAIL router_sigmoid_topk_scatter at M=%d ne=%d k=%d mode %d slice %d+%d%s%s%s "
                    "(rc %d, %d mismatching outputs)\n",
                    M, ne, k, sh.mode, base, nl, sh.protect ? " protect " : "",
                    sh.protect ? sh.protect : "", with_inv ? " with inverse" : "", rc, bad);
                ++fails;
            }
        }

        /* The same launch with a `w2` operand (abi/rad_w2.h): every output above unchanged, and the
         * plan behind the sort held to a host model, over three budgets (none, two units, every
         * miss up to the ring's eight) and twice in a row (the rank's posts are numbered). */
        for (int budget = 0; budget < 3; ++budget) {
            W2Rig rig(nl, budget == 0 ? 0 : budget == 1 ? 2 : RAD_W2_MAX_COPY, rng);
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<int32_t> ids((size_t)M * ip, kPoison), sorted((size_t)T + 4, kPoison),
                    off((size_t)nl + 5, kPoison), cnt((size_t)nl + 4, kPoison),
                    inv((size_t)T + 4, kPoison);
                std::vector<float> w((size_t)M * wp, -7.25f);
                std::vector<uint16_t> gate((size_t)(M + 2) * gp, kGatePoison);
                RadTensor tf[10];
                std::memcpy(tf, t, sizeof t);
                tf[2].data = ids.data();
                tf[3].data = w.data();
                tf[4].data = sorted.data();
                tf[5].data = off.data();
                tf[6].data = cnt.data();
                tf[7].data = sh.gate ? gate.data() : nullptr;
                tf[8] = tf[4];
                tf[8].data = pass ? inv.data() : nullptr;
                tf[9] = RadTensor{};
                tf[9].data = &rig.L;
                tf[9].dtype = RAD_U8;
                tf[9].rank = 1;
                tf[9].shape[0] = (int64_t)sizeof(RadW2Layer);
                tf[9].stride[0] = 1;
                RadArgs a{};
                a.t = tf;
                a.n_t = 10;
                a.p = p.data();
                a.n_p = n_p;
                ++cases;
                const int rc = r4d_rad_router_sigmoid_topk_scatter(&a, nullptr);
                int bad = 0;
                bad += ids != ids_ref;
                bad += std::memcmp(w.data(), w_ref.data(), w.size() * 4) != 0;
                bad += std::memcmp(sorted.data(), ks.sorted.data(), (size_t)T * 4) != 0;
                bad += std::memcmp(off.data(), ks.off.data(), (size_t)(nl + 1) * 4) != 0;
                bad += std::memcmp(cnt.data(), ks.cnt.data(), (size_t)nl * 4) != 0;
                if (pass) bad += std::memcmp(inv.data(), ks.inv.data(), (size_t)T * 4) != 0;
                const std::string why = rig.check(ks.cnt);
                if (rc != RAD_OK || bad || !why.empty()) {
                    std::printf("FAIL router_sigmoid_topk_scatter with w2 at M=%d ne=%d k=%d slice %d+%d "
                                "budget %d pass %d (rc %d, %d mismatching outputs)%s%s\n",
                                M, ne, k, base, nl, budget, pass, rc, bad, why.empty() ? "" : ": ",
                                why.c_str());
                    ++fails;
                }
            }
        }
    }
    /* Past the sort's one workgroup: refused, nothing written. */
    {
        const int M = 129, ne = 288, k = 8;
        std::vector<float> lg((size_t)M * ne, 0.5f), bias((size_t)ne, 0.f),
            w((size_t)M * k, -7.25f);
        std::vector<int32_t> ids((size_t)M * k, kPoison), sorted((size_t)M * k, kPoison),
            off((size_t)ne + 1, kPoison), cnt((size_t)ne, kPoison);
        RadTensor t[7]{};
        auto mat = [](RadTensor& x, void* d, uint32_t dt, int r, int c) {
            x.data = d;
            x.dtype = dt;
            x.rank = 2;
            x.shape[0] = r;
            x.shape[1] = c;
            x.stride[0] = c;
            x.stride[1] = 1;
        };
        auto vec = [](RadTensor& x, void* d, int n) {
            x.data = d;
            x.dtype = RAD_I32;
            x.rank = 1;
            x.shape[0] = n;
            x.stride[0] = 1;
        };
        mat(t[0], lg.data(), RAD_F32, M, ne);
        t[1].data = bias.data();
        t[1].dtype = RAD_F32;
        t[1].rank = 1;
        t[1].shape[0] = ne;
        t[1].stride[0] = 1;
        mat(t[2], ids.data(), RAD_I32, M, k);
        mat(t[3], w.data(), RAD_F32, M, k);
        vec(t[4], sorted.data(), M * k);
        vec(t[5], off.data(), ne + 1);
        vec(t[6], cnt.data(), ne);
        RadParam p[6]{};
        p[0] = { "M", RAD_P_INT, M };
        p[1] = { "n_expert", RAD_P_INT, ne };
        p[2] = { "top_k", RAD_P_INT, k };
        p[3] = { "norm", RAD_P_INT, 1 };
        p[4].key = "route_scale";
        p[4].kind = RAD_P_F64;
        p[4].dval = 2.5;
        p[5].key = "dtype";
        p[5].kind = RAD_P_STR;
        p[5].sval = "f32";
        RadArgs a{};
        a.t = t;
        a.n_t = 7;
        a.p = p;
        a.n_p = 6;
        ++cases;
        const int rc = r4d_rad_router_sigmoid_topk_scatter(&a, nullptr);
        if (rc == RAD_OK || ids[0] != kPoison || sorted[0] != kPoison) {
            std::printf("FAIL router_sigmoid_topk_scatter served M*top_k=%d past the sort's bound "
                        "(rc %d)\n",
                        M * k, rc);
            ++fails;
        }
    }
}

struct GatherShape {
    int M, n, nl, base;
    bool f32w; /* GLM's f32 routing weights, else bf16 */
    int shared; /* 0 none, 1 the ungated arm (gate 1, act none), 2 a sigmoid gate */
};

/* moe_gather's kernel (r4d_moe_gather.h) as its launcher runs it, reading the table moe_scatter_inv
 * wrote, against the same kernel building the table itself from `sorted` (T <= 512) or reading the
 * prepass's table (above). Ids are distinct per row from 288 experts, a slice drops slots. */
void gather_inverse_cases(std::mt19937& rng, int& cases, int& fails) {
    const GatherShape shapes[] = {
        { 1, 4096, 288, 0, true, 1 },  { 6, 4096, 288, 0, true, 1 }, { 8, 512, 288, 0, true, 1 },
        { 24, 512, 144, 72, true, 1 }, { 48, 256, 288, 0, true, 1 }, { 64, 256, 288, 0, true, 0 },
        { 100, 256, 96, 0, true, 1 },  { 6, 300, 288, 0, false, 2 }, { 33, 256, 288, 0, false, 0 },
    };
    const int k = 8, ne = 288;
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const GatherShape& sh : shapes) {
        const int M = sh.M, n = sh.n, T = M * k, nl = sh.nl;
        std::vector<int32_t> ids((size_t)T);
        for (int r = 0; r < M; ++r) {
            std::vector<int32_t> pool(ne);
            for (int e = 0; e < ne; ++e) pool[(size_t)e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int j = 0; j < k; ++j) ids[(size_t)(r * k + j)] = pool[(size_t)j];
        }
        Scatter plain = scatter_kernel(ids, nl, sh.base, nullptr, false);
        Scatter inv = scatter_kernel(ids, nl, sh.base, nullptr, true);
        ++cases;
        if (plain.rc != RAD_OK || inv.rc != RAD_OK || inv.sorted != plain.sorted ||
            inv.off != plain.off || inv.cnt != plain.cnt || inv.inv != inverse_of(plain.sorted)) {
            std::printf("FAIL moe_scatter with the inverse at M=%d slice %d+%d\n", M, sh.base, nl);
            ++fails;
            continue;
        }
        const int ye_ld = n + 3, ew_ld = k + 2, y_ld = n + 5, sh_ld = n + 1, sg_ld = 2;
        std::vector<uint16_t> ye((size_t)T * ye_ld), shp((size_t)M * sh_ld), sg((size_t)M * sg_ld);
        for (auto& v : ye) v = f2b(nd(rng));
        for (auto& v : shp) v = f2b(nd(rng));
        for (size_t i = 0; i < sg.size(); ++i) sg[i] = sh.shared == 1 ? f2b(1.f) : f2b(nd(rng));
        std::vector<float> ewf((size_t)M * ew_ld);
        std::vector<uint16_t> ewb((size_t)M * ew_ld);
        for (size_t i = 0; i < ewf.size(); ++i) {
            ewf[i] = std::fabs(nd(rng)) * 0.3f;
            ewb[i] = f2b(ewf[i]);
        }
        const void* ew = sh.f32w ? (const void*)ewf.data() : (const void*)ewb.data();
        const uint16_t* shv = sh.shared ? shp.data() : nullptr;
        const uint16_t* sgv = sh.shared ? sg.data() : nullptr;
        const int sig = sh.shared == 2;
        const bool small = T <= (int)r4d_moegather::kGatherSelfT;
        /* the launcher's rule: the self-scan up to 512 slots, the prepass's table above */
        const std::vector<int32_t> table = inverse_of(plain.sorted);
        const unsigned gy = (unsigned)((n + 255) / 256);
        auto gather = [&](const int32_t* tab, const int32_t* sorted, std::vector<uint16_t>& y) {
            y.assign((size_t)M * y_ld, 0x7e57);
            if (sh.f32w)
                R4D_EMIT(nullptr, (r4d_moegather::gather_kernel<256, true>), dim3((unsigned)M, gy),
                         dim3(256), 0, ye.data(), ew, tab, y.data(), (uint32_t)M, (uint32_t)n,
                         (uint32_t)k, (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, sorted,
                         (uint32_t)T, shv, sgv, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
            else
                R4D_EMIT(nullptr, (r4d_moegather::gather_kernel<256, false>), dim3((unsigned)M, gy),
                         dim3(256), 0, ye.data(), ew, tab, y.data(), (uint32_t)M, (uint32_t)n,
                         (uint32_t)k, (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, sorted,
                         (uint32_t)T, shv, sgv, (uint32_t)sh_ld, (uint32_t)sg_ld, sig);
        };
        std::vector<uint16_t> y_old, y_new;
        if (small)
            gather(nullptr, plain.sorted.data(), y_old);
        else
            gather(table.data(), nullptr, y_old);
        gather(inv.inv.data(), nullptr, y_new);
        ++cases;
        if (y_new != y_old) {
            size_t first = 0;
            while (first < y_new.size() && y_new[first] == y_old[first]) ++first;
            std::printf("FAIL moe_gather from the inverse at M=%d n=%d slice %d+%d %s weights, "
                        "shared %d: first difference at %zu\n",
                        M, n, sh.base, nl, sh.f32w ? "f32" : "bf16", sh.shared, first);
            ++fails;
        }
    }
}

/* moe_gather's sixteen-slot form (gather_kernel16, r4d_moe_gather.h): top_k = 16 with eight
 * columns a lane, one sixteen-byte load a slot, against the scalar form's sums -- the same table
 * from the inverse and the same self-scan from `sorted`, at Hy4-flash's decode heights (one row,
 * the c8 verify's 32, and past the self-scan bound), f32 routing weights and bf16, the ungated
 * shared arm, a sigmoid-gated one and none, and a slice that drops slots. */
struct SixteenShape {
    int M, n, nl, base;
    bool f32w; /* Hy4-flash's f32 routing weights, else bf16 */
    int shared; /* 0 none, 1 the ungated arm, 2 a sigmoid gate */
};
void gather_sixteen_cases(std::mt19937& rng, int& cases, int& fails) {
    const SixteenShape shapes[] = {
        { 1, 2560, 288, 0, true, 0 },  { 1, 2560, 288, 0, true, 1 }, { 8, 2560, 288, 0, true, 2 },
        { 32, 2560, 288, 0, true, 1 }, { 32, 3072, 288, 0, false, 0 }, { 40, 2560, 288, 0, true, 1 },
        { 64, 2560, 288, 0, true, 2 }, { 33, 512, 144, 0, true, 1 },  { 48, 256, 96, 96, false, 0 },
        { 2, 4096, 288, 0, true, 0 },
    };
    const int k = 16, ne = 288;
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const SixteenShape& sh : shapes) {
        const int M = sh.M, n = sh.n, T = M * k, nl = sh.nl;
        std::vector<int32_t> ids((size_t)T);
        for (int r = 0; r < M; ++r) {
            std::vector<int32_t> pool(ne);
            for (int e = 0; e < ne; ++e) pool[(size_t)e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int j = 0; j < k; ++j) ids[(size_t)(r * k + j)] = pool[(size_t)j];
        }
        Scatter plain = scatter_kernel(ids, nl, sh.base, nullptr, false);
        Scatter inv = scatter_kernel(ids, nl, sh.base, nullptr, true);
        ++cases;
        if (plain.rc != RAD_OK || inv.rc != RAD_OK || inv.inv != inverse_of(plain.sorted)) {
            std::printf("FAIL moe_gather's sixteen-slot form: the inverse at M=%d slice %d+%d\n", M,
                        sh.base, nl);
            ++fails;
            continue;
        }
        /* The form reads a row as one sixteen-byte load: every pitch a multiple of eight and the
         * rows sixteen-byte aligned, which the launcher checks before it takes the form. */
        const int ye_ld = n + 8, ew_ld = k + 2, y_ld = n + 8, sh_ld = n + 8, sg_ld = 2;
        std::vector<uint16_t> ye((size_t)T * ye_ld), shp((size_t)M * sh_ld), sg((size_t)M * sg_ld);
        std::vector<float> ewf((size_t)M * ew_ld);
        std::vector<uint16_t> ewb((size_t)M * ew_ld);
        if (((uintptr_t)ye.data() | (uintptr_t)shp.data() | (uintptr_t)ewf.data()) % 16 != 0) {
            std::printf("FAIL moe_gather's sixteen-slot form: unaligned buffers at M=%d\n", M);
            ++fails;
            continue;
        }
        for (auto& v : ye) v = f2b(nd(rng));
        for (auto& v : shp) v = f2b(nd(rng));
        for (size_t i = 0; i < sg.size(); ++i) sg[i] = sh.shared == 1 ? f2b(1.f) : f2b(nd(rng));
        for (size_t i = 0; i < ewf.size(); ++i) {
            ewf[i] = std::fabs(nd(rng)) * 0.3f;
            ewb[i] = f2b(ewf[i]);
        }
        const void* ew = sh.f32w ? (const void*)ewf.data() : (const void*)ewb.data();
        const uint16_t* shv = sh.shared ? shp.data() : nullptr;
        const uint16_t* sgv = sh.shared ? sg.data() : nullptr;
        const int sig = sh.shared == 2;
        const unsigned gy1 = (unsigned)((n + 255) / 256);
        const int kcols = (int)r4d_moegather::kGatherCols;
        const unsigned gy8 = (unsigned)((n + 256 * kcols - 1) / (256 * kcols));
        auto gather = [&](const int32_t* tab, const int32_t* sorted, bool cols,
                          std::vector<uint16_t>& y) {
            y.assign((size_t)M * y_ld, kGatePoison);
            const dim3 grid((unsigned)M, cols ? gy8 : gy1);
#define R4D_EMU_GATHER(K)                                                                          \
    R4D_EMIT(nullptr, (K), grid, dim3(256), 0, ye.data(), ew, tab, y.data(), (uint32_t)M,          \
             (uint32_t)n, (uint32_t)k, (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, sorted,   \
             (uint32_t)T, shv, sgv, (uint32_t)sh_ld, (uint32_t)sg_ld, sig)
            if (cols) {
                if (sh.f32w) R4D_EMU_GATHER((r4d_moegather::gather_kernel16<256, true>));
                else R4D_EMU_GATHER((r4d_moegather::gather_kernel16<256, false>));
            } else {
                if (sh.f32w) R4D_EMU_GATHER((r4d_moegather::gather_kernel<256, true>));
                else R4D_EMU_GATHER((r4d_moegather::gather_kernel<256, false>));
            }
#undef R4D_EMU_GATHER
        };
        const std::vector<int32_t> table = inverse_of(plain.sorted);
        std::vector<uint16_t> y_ref, y_inv, y_self_ref, y_self;
        gather(table.data(), nullptr, false, y_ref);
        gather(inv.inv.data(), nullptr, true, y_inv);
        ++cases;
        if (y_inv != y_ref) {
            size_t first = 0;
            while (first < y_inv.size() && y_inv[first] == y_ref[first]) ++first;
            std::printf("FAIL moe_gather's sixteen-slot form from the inverse at M=%d n=%d slice "
                        "%d+%d %s weights, shared %d: first difference at %zu\n",
                        M, n, sh.base, nl, sh.f32w ? "f32" : "bf16", sh.shared, first);
            ++fails;
        }
        if (T <= (int)r4d_moegather::kGatherSelfT) {
            gather(nullptr, plain.sorted.data(), false, y_self_ref);
            gather(nullptr, plain.sorted.data(), true, y_self);
            ++cases;
            if (y_self != y_self_ref) {
                size_t first = 0;
                while (first < y_self.size() && y_self[first] == y_self_ref[first]) ++first;
                std::printf("FAIL moe_gather's sixteen-slot form's self-scan at M=%d n=%d %s "
                            "weights, shared %d: first difference at %zu\n",
                            M, n, sh.f32w ? "f32" : "bf16", sh.shared, first);
                ++fails;
            }
        }
    }
}

/* moe_gather_inv_i8g's quantising sixteen-slot form (gather_kernel16_q8, libr4d/r4d_moe_gather.h):
 * the same sums and the same `y` store as the plain sixteen-slot form, and the rotated int8 codes and
 * their scales of the row it sums -- the quantiser the layer used to launch after it. The codes are
 * checked against that quantiser's arithmetic written out here on the host (had_quant_act_i8g's:
 * the 128-wide unnormalised rotation, the amax of the scale group, its scale, round to nearest into
 * -127..127), at both scale groups: 128 for the int8 trunk and 256 for an IQ8R one, whose two
 * rotation blocks share a scale. Codes and scales run at padded pitches with the poison after the
 * last row, so an overrun shows, and the slices drop slots as on the card. */
void host_quant_i8g(const std::vector<uint16_t>& y, int M, int n, int y_ld, int g8,
                    std::vector<uint8_t>& q, std::vector<float>& s) {
    const int nkb = n / g8;
    q.assign((size_t)M * n, 0);
    s.assign((size_t)M * nkb, 0.0f);
    std::vector<float> v((size_t)n);
    for (int r = 0; r < M; ++r) {
        for (int i = 0; i < n; ++i) v[(size_t)i] = b2f(y[(size_t)r * y_ld + i]);
        for (int g = 0; g < n / 128; ++g) {          /* the rotation, a 128-wide block at a time */
            float* w = v.data() + g * 128;
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; ++i)
                    if ((i & h) == 0) {
                        const float a = w[i], b = w[i + h];
                        w[i] = a + b;
                        w[i + h] = a - b;
                    }
        }
        for (int g = 0; g < nkb; ++g) {
            float am = 0.0f;
            for (int i = g * g8; i < (g + 1) * g8; ++i) am = std::fmax(am, std::fabs(v[(size_t)i]));
            const float sc = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            const float inv = 1.0f / sc;
            s[(size_t)r * nkb + g] = sc;
            for (int i = g * g8; i < (g + 1) * g8; ++i)
                q[(size_t)r * n + i] = (uint8_t)(int8_t)std::rint(
                    std::fmin(std::fmax(v[(size_t)i] * inv, -127.0f), 127.0f));
        }
    }
}

void gather_quant_cases(std::mt19937& rng, int& cases, int& fails) {
    struct Q8Shape {
        int M, n, nl, base, g8;
        bool f32w;
    };
    const Q8Shape shapes[] = {
        { 1, 2560, 288, 0, 128, true }, { 8, 1536, 288, 0, 128, true },
        { 32, 512, 288, 0, 256, true }, { 33, 768, 144, 0, 128, false },
        { 48, 256, 96, 96, 256, true }, { 40, 1024, 288, 0, 256, false },
    };
    const int k = 16, ne = 288;
    const float s_poison = -1234.5f;
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const Q8Shape& sh : shapes) {
        const int M = sh.M, n = sh.n, T = M * k, nl = sh.nl, g8 = sh.g8, nkb = n / g8;
        std::vector<int32_t> ids((size_t)T);
        for (int r = 0; r < M; ++r) {
            std::vector<int32_t> pool(ne);
            for (int e = 0; e < ne; ++e) pool[(size_t)e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int j = 0; j < k; ++j) ids[(size_t)(r * k + j)] = pool[(size_t)j];
        }
        Scatter inv = scatter_kernel(ids, nl, sh.base, nullptr, true);
        ++cases;
        if (inv.rc != RAD_OK) {
            std::printf("FAIL moe_gather_inv_i8g: the inverse at M=%d slice %d+%d\n", M, sh.base, nl);
            ++fails;
            continue;
        }
        const int ye_ld = n + 8, ew_ld = k + 2, y_ld = n + 8, q_ld = n + 8, s_ld = nkb + 2;
        std::vector<uint16_t> ye((size_t)T * ye_ld);
        std::vector<float> ewf((size_t)M * ew_ld);
        std::vector<uint16_t> ewb((size_t)M * ew_ld);
        if (((uintptr_t)ye.data() | (uintptr_t)ewf.data()) % 16 != 0) {
            std::printf("FAIL moe_gather_inv_i8g: unaligned buffers at M=%d\n", M);
            ++fails;
            continue;
        }
        for (auto& v : ye) v = f2b(nd(rng));
        for (size_t i = 0; i < ewf.size(); ++i) {
            ewf[i] = std::fabs(nd(rng)) * 0.3f;
            ewb[i] = f2b(ewf[i]);
        }
        const void* ew = sh.f32w ? (const void*)ewf.data() : (const void*)ewb.data();
        const dim3 grid((unsigned)M,
                        (unsigned)((n + 256 * (int)r4d_moegather::kGatherCols - 1) /
                                   (256 * (int)r4d_moegather::kGatherCols)));
        std::vector<uint16_t> y_ref((size_t)M * y_ld, kGatePoison);
        std::vector<uint8_t> q_ref, q((size_t)M * q_ld + 16, 0x5a);
        std::vector<float> s_ref, s((size_t)M * s_ld + 4, s_poison);
        /* The plain form first: the sums the quantiser is fed in the layer. */
        if (sh.f32w)
            R4D_EMIT(nullptr, (r4d_moegather::gather_kernel16<256, true>), grid, dim3(256), 0,
                     ye.data(), ew, inv.inv.data(), y_ref.data(), (uint32_t)M, (uint32_t)n,
                     (uint32_t)k, (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, nullptr,
                     (uint32_t)T, nullptr, nullptr, 0, 0, 0);
        else
            R4D_EMIT(nullptr, (r4d_moegather::gather_kernel16<256, false>), grid, dim3(256), 0,
                     ye.data(), ew, inv.inv.data(), y_ref.data(), (uint32_t)M, (uint32_t)n,
                     (uint32_t)k, (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, nullptr,
                     (uint32_t)T, nullptr, nullptr, 0, 0, 0);
        std::vector<uint16_t> y((size_t)M * y_ld, kGatePoison);
        if (sh.f32w)
            R4D_EMIT(nullptr, (r4d_moegather::gather_kernel16_q8<256, true>), grid, dim3(256), 0,
                     ye.data(), ew, inv.inv.data(), y.data(), (uint32_t)M, (uint32_t)n, (uint32_t)k,
                     (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, nullptr, (uint32_t)T, nullptr,
                     nullptr, 0, 0, 0, q.data(), s.data(), (uint32_t)q_ld, (uint32_t)s_ld,
                     (uint32_t)g8);
        else
            R4D_EMIT(nullptr, (r4d_moegather::gather_kernel16_q8<256, false>), grid, dim3(256), 0,
                     ye.data(), ew, inv.inv.data(), y.data(), (uint32_t)M, (uint32_t)n, (uint32_t)k,
                     (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)y_ld, nullptr, (uint32_t)T, nullptr,
                     nullptr, 0, 0, 0, q.data(), s.data(), (uint32_t)q_ld, (uint32_t)s_ld,
                     (uint32_t)g8);
        ++cases;
        if (y != y_ref) {
            size_t first = 0;
            while (first < y.size() && y[first] == y_ref[first]) ++first;
            std::printf("FAIL moe_gather_inv_i8g's sums at M=%d n=%d slice %d+%d %s weights: first "
                        "difference at %zu\n", M, n, sh.base, nl, sh.f32w ? "f32" : "bf16", first);
            ++fails;
            continue;
        }
        host_quant_i8g(y_ref, M, n, y_ld, g8, q_ref, s_ref);
        bool bad = false;
        for (int r = 0; r < M && !bad; ++r) {
            const uint8_t* qr = q.data() + (size_t)r * q_ld;
            for (int i = 0; i < n && !bad; ++i)
                if (qr[i] != q_ref[(size_t)r * n + i]) {
                    std::printf("FAIL moe_gather_inv_i8g's codes at M=%d n=%d g8=%d %s weights, row "
                                "%d column %d: %d, the quantiser's %d\n", M, n, g8,
                                sh.f32w ? "f32" : "bf16", r, i, (int)qr[i],
                                (int)q_ref[(size_t)r * n + i]);
                    bad = true;
                }
            for (int g = 0; g < nkb && !bad; ++g)
                if (std::memcmp(&s[(size_t)r * s_ld + g], &s_ref[(size_t)r * nkb + g],
                                sizeof(float)) != 0) {
                    std::printf("FAIL moe_gather_inv_i8g's scales at M=%d n=%d g8=%d %s weights, "
                                "row %d group %d: %.9g, the quantiser's %.9g\n", M, n, g8,
                                sh.f32w ? "f32" : "bf16", r, g, (double)s[(size_t)r * s_ld + g],
                                (double)s_ref[(size_t)r * nkb + g]);
                    bad = true;
                }
        }
        ++cases;
        if (bad) ++fails;
        /* Past the live columns of every row, past the last group and past the last row nothing was
         * written: the padding and the guards still hold the poison. */
        bool over = false;
        for (int r = 0; r < M; ++r) {
            for (int i = n; i < q_ld; ++i)
                if (q[(size_t)r * q_ld + i] != 0x5a) over = true;
            for (int g = nkb; g < s_ld; ++g)
                if (std::memcmp(&s[(size_t)r * s_ld + g], &s_poison, sizeof(float)) != 0) over = true;
        }
        for (int i = 0; i < 16; ++i)
            if (q[(size_t)M * q_ld + i] != 0x5a) over = true;
        for (int i = 0; i < 4; ++i)
            if (std::memcmp(&s[(size_t)M * s_ld + i], &s_poison, sizeof(float)) != 0) over = true;
        ++cases;
        if (over) {
            std::printf("FAIL moe_gather_inv_i8g wrote past its codes or scales at M=%d n=%d g8=%d\n",
                        M, n, g8);
            ++fails;
        }
    }
}

/* The quantising gather through the published op rather than a kernel emitted by hand: which of
 * its two wave forms the launcher arms for a shape, whether that kernel is the one that ran, and
 * every refusal of its quantising block. The codes are held to the pair the fusion replaces -- the
 * plain sixteen-slot gather's sums, and the layer's quantiser applied to them -- so a caller with
 * bf16 routing weights (the prefill form) is as covered as the decode one. */
void gather_quant_launcher_cases(std::mt19937& rng, int& cases, int& fails) {
    struct LShape {
        int M, n, g8, pin;
        bool f32w, wide;
        int axis = 0;   /* K-59's `form` axis, passed as a param with the pin off */
        int chain = 0;  /* the `chain` parameter a chained row's launch carries (r4d_chain.h) */
    };
    const LShape shapes[] = {
        { 8, 2560, 128, 0, false, false },    /* a decode height: the sixteen-slot form */
        { 8, 2560, 256, 0, true, false },     /* ... with f32 routing weights */
        { 48, 2560, 128, 0, false, true },    /* prefill, bf16 weights: the wide form */
        { 48, 512, 256, 0, false, true },
        { 48, 2560, 128, 3, false, false },   /* the sixteen-slot form, pinned at prefill */
        { 48, 512, 128, 2, false, true },     /* the wide form, pinned */
        /* The same two forms taken by the rad-tune axis instead of the pin: at prefill the rule
         * would run the wide form and at a decode height the sixteen-slot one, so the kernel that
         * ran names the axis's form and not the rule's. */
        { 48, 2560, 128, 0, false, false, 3 },
        { 48, 512, 128, 0, false, true, 2 },
        /* With `chain`: the chained sixteen-slot form up to 64 rows, the same sums and codes (no
         * engine record reaches the emulator, so its wait and add do nothing), and the plain forms
         * where the chained one is not taken -- past 64 rows, and the wide form at prefill. */
        { 1, 2560, 128, 0, false, false, 0, 1 },
        { 8, 2560, 256, 0, true, false, 0, 1 },
        { 64, 512, 128, 3, false, false, 0, 1 },
        { 65, 512, 128, 3, true, false, 0, 1 },
        { 48, 2560, 128, 0, false, true, 0, 1 },
    };
    const int k = 16, ne = 288;
    const float s_poison = -1234.5f;
    std::normal_distribution<float> nd(0.f, 1.f);
    auto mat = [](void* d, uint32_t dt, int64_t r, int64_t c, int64_t ld) {
        RadTensor t{};
        t.data = d;
        t.dtype = dt;
        t.rank = 2;
        t.shape[0] = r;
        t.shape[1] = c;
        t.stride[0] = ld;
        t.stride[1] = 1;
        return t;
    };
    auto vec1 = [](void* d, uint32_t dt, int64_t len) {
        RadTensor t{};
        t.data = d;
        t.dtype = dt;
        t.rank = 1;
        t.shape[0] = len;
        t.stride[0] = 1;
        return t;
    };
    for (const LShape& sh : shapes) {
        const int M = sh.M, n = sh.n, T = M * k, g8 = sh.g8, nkb = n / g8;
        std::vector<int32_t> ids((size_t)T);
        for (int r = 0; r < M; ++r) {
            std::vector<int32_t> pool(ne);
            for (int e = 0; e < ne; ++e) pool[(size_t)e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int j = 0; j < k; ++j) ids[(size_t)(r * k + j)] = pool[(size_t)j];
        }
        Scatter inv = scatter_kernel(ids, ne, 0, nullptr, true);
        std::vector<uint16_t> ye((size_t)T * n);
        std::vector<float> ewf((size_t)M * k);
        std::vector<uint16_t> ewb((size_t)M * k);
        if (((uintptr_t)ye.data() | (uintptr_t)ewf.data()) % 16 != 0) {
            std::printf("FAIL moe_gather_inv_i8g through its launcher: unaligned buffers at M=%d\n",
                        M);
            ++fails;
            continue;
        }
        for (auto& v : ye) v = f2b(nd(rng));
        for (size_t i = 0; i < ewf.size(); ++i) {
            ewf[i] = std::fabs(nd(rng)) * 0.3f;
            ewb[i] = f2b(ewf[i]);
        }
        std::vector<uint16_t> y((size_t)M * n, kGatePoison), y_ref((size_t)M * n, kGatePoison);
        std::vector<uint8_t> q((size_t)M * n, 0x5a), q_ref;
        std::vector<float> s((size_t)M * nkb, s_poison), s_ref;
        RadTensor t[6] = { mat(ye.data(), RAD_BF16, T, n, n),
                           mat(sh.f32w ? (void*)ewf.data() : (void*)ewb.data(),
                               sh.f32w ? RAD_F32 : RAD_BF16, M, k, k),
                           vec1(inv.inv.data(), RAD_I32, T), mat(q.data(), RAD_I8, M, n, n),
                           mat(s.data(), RAD_F32, M, nkb, nkb), mat(y.data(), RAD_BF16, M, n, n) };
        RadParam p[5] = { pint("n", n), pint("top_k", k), pint("group", g8) };
        int np = 3;
        if (sh.axis) p[np++] = pint("form", sh.axis);
        if (sh.chain) p[np++] = pint("chain", 1);
        RadArgs a{};
        a.t = t;
        a.n_t = 6;
        a.p = p;
        a.n_p = np;
        a.world_size = 1;
        ++cases;
        if (inv.rc != RAD_OK) {
            std::printf("FAIL moe_gather_inv_i8g through its launcher: the inverse at M=%d\n", M);
            ++fails;
            continue;
        }
        r4d_moe_gather_pin_form(sh.pin);
        const int rc = r4d_rad_moe_gather_inv_i8g(&a, nullptr);
        r4d_moe_gather_pin_form(0);
        const char* want_kernel = sh.wide                 ? "gather_wide_kernel"
                                : sh.chain && M <= 64 ? "r4dchain_moe_gather16_q8"
                                                      : "gather_kernel16_q8";
        if (rc != RAD_OK || !std::strstr(emu_last_kernel, want_kernel)) {
            std::printf("FAIL moe_gather_inv_i8g through its launcher at M=%d n=%d g8=%d pin %d "
                        "axis %d chain %d %s weights: rc %d, %s, wanted the %s form\n", M, n, g8,
                        sh.pin, sh.axis, sh.chain, sh.f32w ? "f32" : "bf16", rc, emu_last_kernel,
                        want_kernel);
            ++fails;
            continue;
        }
        /* The sums the plain sixteen-slot form writes for the same table (the form the layer used
         * to launch before the fusion), then the quantiser of those sums on the host: the pair the
         * fusion replaces. */
        const dim3 grid((unsigned)M,
                        (unsigned)((n + 256 * (int)r4d_moegather::kGatherCols - 1) /
                                   (256 * (int)r4d_moegather::kGatherCols)));
        if (sh.f32w)
            R4D_EMIT(nullptr, (r4d_moegather::gather_kernel16<256, true>), grid, dim3(256), 0,
                     ye.data(), ewf.data(), inv.inv.data(), y_ref.data(), (uint32_t)M, (uint32_t)n,
                     (uint32_t)k, (uint32_t)n, (uint32_t)k, (uint32_t)n, nullptr, (uint32_t)T,
                     nullptr, nullptr, 0, 0, 0);
        else
            R4D_EMIT(nullptr, (r4d_moegather::gather_kernel16<256, false>), grid, dim3(256), 0,
                     ye.data(), ewb.data(), inv.inv.data(), y_ref.data(), (uint32_t)M, (uint32_t)n,
                     (uint32_t)k, (uint32_t)n, (uint32_t)k, (uint32_t)n, nullptr, (uint32_t)T,
                     nullptr, nullptr, 0, 0, 0);
        ++cases;
        if (y != y_ref) {
            size_t first = 0;
            while (first < y.size() && y[first] == y_ref[first]) ++first;
            std::printf("FAIL moe_gather_inv_i8g through its launcher at M=%d n=%d %s weights: the "
                        "sums differ from the sixteen-slot form's, first at %zu\n", M, n,
                        sh.f32w ? "f32" : "bf16", first);
            ++fails;
            continue;
        }
        host_quant_i8g(y, M, n, n, g8, q_ref, s_ref);
        bool bad = false;
        for (int r = 0; r < M && !bad; ++r)
            for (int i = 0; i < n && !bad; ++i)
                if (q[(size_t)r * n + i] != q_ref[(size_t)r * n + i]) {
                    std::printf("FAIL moe_gather_inv_i8g through its launcher at M=%d n=%d g8=%d %s "
                                "weights, row %d column %d: code %d, the quantiser's %d\n", M, n,
                                g8, sh.f32w ? "f32" : "bf16", r, i,
                                (int)q[(size_t)r * n + i], (int)q_ref[(size_t)r * n + i]);
                    bad = true;
                }
        for (int r = 0; r < M && !bad; ++r)
            for (int g = 0; g < nkb && !bad; ++g)
                if (std::memcmp(&s[(size_t)r * nkb + g], &s_ref[(size_t)r * nkb + g], sizeof(float))) {
                    std::printf("FAIL moe_gather_inv_i8g through its launcher at M=%d n=%d g8=%d %s "
                                "weights, row %d group %d: scale %.9g, the quantiser's %.9g\n", M,
                                n, g8, sh.f32w ? "f32" : "bf16", r, g,
                                (double)s[(size_t)r * nkb + g],
                                (double)s_ref[(size_t)r * nkb + g]);
                    bad = true;
                }
        ++cases;
        if (bad) ++fails;
    }

    /* The quantising block's refusals (moe_gather_body): the codes are the reason the op exists, so
     * a shape or a form that cannot take them is refused rather than served by the plain form, and
     * the scalar form (pin 1) writes none. */
    struct Refuse {
        const char* what;
        int M, n, g8, top_k, pin, want;
        bool noq, sdt_i8, f32w;
    };
    const Refuse refusals[] = {
        { "n not a whole number of 256-column waves", 2, 384, 128, 16, 0, RAD_E_UNSUPPORTED, false, false, false },
        { "a scale group of 64", 2, 512, 64, 16, 0, RAD_E_UNSUPPORTED, false, false, false },
        { "top_k 8 (the op's band is 16)", 2, 512, 128, 8, 0, RAD_E_UNSUPPORTED, false, false, false },
        { "the scalar form, pinned", 48, 512, 128, 16, 1, RAD_E_UNSUPPORTED, false, false, false },
        { "the wide form with f32 routing weights", 48, 512, 128, 16, 2, RAD_E_UNSUPPORTED, false, false, true },
        { "no codes operand", 2, 512, 128, 16, 0, RAD_E_INVAL, true, false, false },
        { "int8 scales", 2, 512, 128, 16, 0, RAD_E_DTYPE, false, true, false },
    };
    for (const Refuse& rf : refusals) {
        const int M = rf.M, n = rf.n, T = M * rf.top_k, g8 = rf.g8, nkb = n / g8;
        std::vector<int32_t> ids((size_t)T, 0);
        Scatter inv = scatter_kernel(ids, ne, 0, nullptr, true);
        std::vector<uint16_t> ye((size_t)T * n), y((size_t)M * n, kGatePoison);
        std::vector<float> ewf((size_t)M * rf.top_k, 0.25f);
        std::vector<uint16_t> ewb((size_t)M * rf.top_k, f2b(0.25f));
        std::vector<uint8_t> q((size_t)M * n, 0x5a);
        std::vector<float> s((size_t)M * nkb, s_poison);
        RadTensor t[6] = { mat(ye.data(), RAD_BF16, T, n, n),
                           mat(rf.f32w ? (void*)ewf.data() : (void*)ewb.data(),
                               rf.f32w ? RAD_F32 : RAD_BF16, M, rf.top_k, rf.top_k),
                           vec1(inv.inv.data(), RAD_I32, T),
                           mat(rf.noq ? nullptr : q.data(), RAD_I8, M, n, n),
                           mat(s.data(), rf.sdt_i8 ? RAD_I8 : RAD_F32, M, nkb, nkb),
                           mat(y.data(), RAD_BF16, M, n, n) };
        RadParam p[3] = { pint("n", n), pint("top_k", rf.top_k), pint("group", g8) };
        RadArgs a{};
        a.t = t;
        a.n_t = 6;
        a.p = p;
        a.n_p = 3;
        a.world_size = 1;
        ++cases;
        r4d_moe_gather_pin_form(rf.pin);
        const int rc = r4d_rad_moe_gather_inv_i8g(&a, nullptr);
        r4d_moe_gather_pin_form(0);
        if (rc != rf.want) {
            std::printf("FAIL moe_gather_inv_i8g should refuse %s with rc %d, got %d\n", rf.what,
                        rf.want, rc);
            ++fails;
        }
    }
}

/* The routed down projection at prefill, moe_gemm_q on the sorted operand at w4nl64a8i8h, as
 * r4d_moe.hip's fold writes it: row i of expert e is the sum over e's 128-K blocks, in K order, of
 * (s0 * w0 + s1 * w1) * a, s the int32 sums of a block's two 64-K groups, w each group's E4M3 scale
 * times the format's 2^-13 and the int8 levels' unit, a the row's activation scale for the block;
 * then one bf16 rounding. Columns past the expert's class and rows past the live count are zero. */
struct DownShape {
    int N[2], K[2];
    std::vector<int> len;      /* routed rows an expert */
    int drop;                  /* dropped slots after the last run */
    int ng_ok[2];              /* whether two and three column tiles divide the width */
    const char* rule;          /* what the launcher's rule runs, as R4D_EMIT spells its tail */
};
void down_walk_cases(std::mt19937& rng, int& cases, int& fails) {
    const DownShape shapes[] = {
        /* Hy4-flash's down at four ranks: 1536 x 384, six tiles a row of an entry */
        { { 1536, 1536 }, { 384, 384 }, { 130, 0, 64, 17, 65, 1 }, 23, { 1, 1 }, "R4dUnchained, 2>)" },
        /* classes of unequal K and width: a pair's second tile, and a whole block, past class 1 */
        { { 1536, 768 }, { 256, 384 }, { 63, 70, 0, 129, 16, 96 }, 2, { 1, 1 }, "R4dUnchained, 2>)" },
        { { 1024, 512 }, { 128, 256 }, { 33, 127, 64, 64, 2, 31 }, 7, { 1, 0 }, "R4dUnchained, 2>)" },
        /* three tiles wide: no pair, so the rule keeps one tile a block */
        { { 768, 768 }, { 256, 128 }, { 100, 5, 0, 66, 15, 80 }, 14, { 0, 1 }, "R4dUnchained, 1>)" },
    };
    const int top_k = 4;
    auto ten = [](void* d, uint32_t dt, std::initializer_list<int64_t> shape) {
        RadTensor t{};
        t.data = d;
        t.dtype = dt;
        t.rank = (uint32_t)shape.size();
        int i = 0;
        for (int64_t v : shape) t.shape[i++] = v;
        int64_t acc = 1;
        for (i = (int)t.rank - 1; i >= 0; --i) { t.stride[i] = acc; acc *= t.shape[i]; }
        return t;
    };
    for (const DownShape& sh : shapes) {
        const int E = (int)sh.len.size(), N = std::max(sh.N[0], sh.N[1]), K = std::max(sh.K[0], sh.K[1]);
        const int kb = K / 128;
        std::vector<int32_t> off((size_t)E + 1, 0);
        for (int e = 0; e < E; ++e) off[(size_t)e + 1] = off[(size_t)e] + sh.len[(size_t)e];
        const int live = off[(size_t)E], T = (live + sh.drop + top_k - 1) / top_k * top_k;
        std::vector<int32_t> sorted((size_t)T, -1);
        for (int i = 0; i < live; ++i) sorted[(size_t)i] = (int32_t)(rng() % (uint32_t)T);
        std::vector<int8_t> aq((size_t)T * K);
        for (auto& v : aq) v = (int8_t)((int)(rng() % 255) - 127);
        std::vector<float> as((size_t)T * kb);
        for (auto& v : as) v = std::ldexp(1.0f + (float)(rng() % 256) / 256.0f, -7);
        /* Each class's stacked planes: packed nibbles, and two E4M3 scales a (row, 128 of K). */
        std::vector<uint8_t> w[2], ws[2];
        const int nec[2] = { (E + 1) / 2, E / 2 };
        for (int c = 0; c < 2; ++c) {
            w[c].resize((size_t)nec[c] * sh.N[c] * sh.K[c] / 2);
            for (auto& b : w[c]) b = (uint8_t)rng();
            ws[c].resize((size_t)nec[c] * sh.N[c] * (sh.K[c] / 64));
            for (auto& b : ws[c]) b = (uint8_t)(0x28u + rng() % 32u);    /* positive, normal */
        }
        /* The host fold. Element k of a packed row is a nibble of byte 4 * (k / 8) + k % 4, the low
         * one for k % 8 < 4 (r4d_moe.hip's w4_expand); code c is level kW4nlI8[c], negated from 8. */
        std::vector<uint16_t> want((size_t)T * N, 0);
        const float sub = kW4G64Scale * kW4nlI8Unit;
        for (int e = 0; e < E; ++e) {
            const int c = e & 1, Nc = sh.N[c], Kc = sh.K[c];
            const uint8_t* we = w[c].data() + (size_t)(e / 2) * Nc * Kc / 2;
            const uint8_t* se = ws[c].data() + (size_t)(e / 2) * Nc * (Kc / 64);
            for (int i = off[(size_t)e]; i < off[(size_t)e + 1]; ++i)
                for (int n = 0; n < Nc; ++n) {
                    float out = 0.0f;
                    for (int b = 0; b < Kc / 128; ++b) {
                        int32_t sum[2] = { 0, 0 };
                        for (int k = b * 128; k < b * 128 + 128; ++k) {
                            const uint8_t by = we[(size_t)n * (Kc / 2) + 4 * (k / 8) + k % 4];
                            const int code = (k % 8 < 4) ? (by & 15) : (by >> 4);
                            const int lvl = code < 8 ? kW4nlI8[code] : -kW4nlI8[code - 8];
                            sum[(k % 128) / 64] += (int)aq[(size_t)i * K + k] * lvl;
                        }
                        const uint8_t* sc = se + (size_t)n * (Kc / 64) + 2 * b;
                        float v = (float)sum[0] * (rad_fp8e4m3_to_f32(sc[0]) * sub);
                        v += (float)sum[1] * (rad_fp8e4m3_to_f32(sc[1]) * sub);
                        out += v * as[(size_t)i * kb + b];
                    }
                    want[(size_t)i * N + n] = rad_f32_to_bf16(out);
                }
        }
        std::vector<uint16_t> y((size_t)T * N);
        RadTensor t[9] = {
            ten(aq.data(), RAD_I8, { T, K }), ten(as.data(), RAD_F32, { T, kb }),
            ten(w[0].data(), R4D_DT_MOEW4, { nec[0], sh.N[0], sh.K[0] }),
            ten(ws[0].data(), RAD_F8E4M3, { nec[0], sh.N[0], sh.K[0] / 64 }),
            ten(sorted.data(), RAD_I32, { T }), ten(off.data(), RAD_I32, { E + 1 }),
            ten(w[1].data(), R4D_DT_MOEW4, { nec[1], sh.N[1], sh.K[1] }),
            ten(ws[1].data(), RAD_F8E4M3, { nec[1], sh.N[1], sh.K[1] / 64 }),
            ten(y.data(), RAD_BF16, { T, N }) };
        RadParam ps[11] = { pint("M", T / top_k), pint("N", sh.N[0]), pint("K", sh.K[0]),
                            pint("N_odd", sh.N[1]), pint("K_odd", sh.K[1]), pint("parts", 1),
                            pint("n_expert", E), pint("top_k", top_k), pint("group", 128), {}, {} };
        ps[9].key = "a_order"; ps[9].kind = RAD_P_STR; ps[9].sval = "sorted";
        ps[10].key = "dtype";  ps[10].kind = RAD_P_STR; ps[10].sval = "w4nl64a8i8h";
        RadArgs a{};
        a.t = t; a.n_t = 9;
        a.p = ps; a.n_p = 11;
        std::vector<uint32_t> scratch((size_t)r4d_rad_moe_gemm_w4a8_scratch(&a) / 4 + 1);
        a.scratch = scratch.data();
        a.scratch_bytes = (int64_t)(scratch.size() - 1) * 4;
        /* (rows a block pin, column tiles pin): the 32-row block, the 64-row block at one to three
         * tiles, and the rule (64 rows from 32 routed rows an expert, which every shape has). */
        const int forms[5][2] = { { 2, 0 }, { 4, 1 }, { 4, 2 }, { 4, 3 }, { -1, 0 } };
        for (const auto& f : forms) {
            const bool refuse = f[1] >= 2 && !sh.ng_ok[f[1] - 2];
            std::fill(y.begin(), y.end(), (uint16_t)0x42F6);        /* 123.0: an unwritten element */
            r4d_moe_gemm_pin_down_mt(f[0]);
            r4d_moe_gemm_pin_down_ng(f[1]);
            const int rc = r4d_rad_moe_gemm_w4a8i8(&a, nullptr);
            const std::string ran = emu_last_kernel;
            r4d_moe_gemm_pin_down_mt(-1);
            r4d_moe_gemm_pin_down_ng(0);
            ++cases;
            if (refuse) {
                if (rc != RAD_E_UNSUPPORTED) {
                    ++fails;
                    std::printf("FAIL down %dx%d rows-pin %d tiles-pin %d: rc %d, want a refusal\n",
                                N, K, f[0], f[1], rc);
                }
                continue;
            }
            size_t diff = 0, first = 0;
            for (size_t i = 0; i < y.size(); ++i)
                if (y[i] != want[i] && !diff++) first = i;
            /* The pinned tile count, and the rule's, by the kernel that ran. */
            const std::string tail = f[0] == 2 ? "R4dUnchained>)"
                                   : f[0] < 0 ? sh.rule
                                   : "R4dUnchained, " + std::to_string(f[1]) + ">)";
            const bool named = ran.size() >= tail.size() &&
                               !ran.compare(ran.size() - tail.size(), tail.size(), tail);
            if (rc != RAD_OK || diff || !named) {
                ++fails;
                std::printf("FAIL down %dx%d rows-pin %d tiles-pin %d: rc %d, %zu of %zu elements differ "
                            "from the host fold (first row %zu column %zu), kernel %s (want ...%s)\n",
                            N, K, f[0], f[1], rc, diff, y.size(), first / (size_t)N, first % (size_t)N,
                            ran.c_str(), tail.c_str());
            }
        }
    }
}

}   // namespace

int main() {
    std::mt19937 rng(23);
    int fails = 0, cases = 0;
    router_scatter_cases(rng, cases, fails);
    w2_block_cases(cases, fails);
    gather_inverse_cases(rng, cases, fails);
    gather_sixteen_cases(rng, cases, fails);
    gather_quant_cases(rng, cases, fails);
    gather_quant_launcher_cases(rng, cases, fails);
    down_walk_cases(rng, cases, fails);
    std::printf("%d case(s), %d failure(s)\n", cases, fails);
    return fails ? 1 : 0;
}
