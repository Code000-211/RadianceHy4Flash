/* projection_test.cpp -- the per-request switch that feeds the control vector.
 *
 * Two halves, both host-side:
 *
 *   1. the derivation (core/sched/derive.cpp, `projection_on_rows`) that turns the step's requests
 *      into the int32 row mask the projection op reads. Getting this wrong is silent in both
 *      directions: a mask that is never set serves the stock model to a client that asked for the
 *      vector, and one that is always set applies it to every request, including those that
 *      explicitly turned it off. Mixed steps are the case that matters (two conversations in one
 *      step, one projected), and that is what these cases build.
 *
 *   2. the reference operation's arithmetic (libref/ref_hc.cpp, `hc_project`), called through the
 *      plugin the way the engine calls it, checked against the operation the vector's package
 *      documents: h -= scale * (h . v) v per hyper-connection stream, and an untouched row where
 *      the mask is 0.
 *
 * The kernel parity check (libavx against libref) is libavx/avx_cases.cpp, fed to rad-avx-check;
 * libr4d's device kernel has no in-tree parity case yet (the rad-kbench fixture is still missing).
 * This file pins the meaning.
 */
#include "rad_test.h"

#include "rad_core.h"
#include "sched/derive.h"

#include "../arch/common/rad_arch.h"

#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

/* A step of `n_seq` sequences of `tokens_each` tokens, each with its own request, and the two
 * arrays a derivation reads. */
struct Step {
    std::vector<rad::Request>  reqs;
    std::vector<rad::StepEntry> entries;
    std::vector<int32_t>       cu;
    rad::StepPlan              plan;

    Step(int n_seq, int tokens_each) {
        reqs.resize((size_t) n_seq);
        entries.resize((size_t) n_seq);
        cu.push_back(0);
        for (int i = 0; i < n_seq; ++i) {
            entries[(size_t) i].req = &reqs[(size_t) i];
            entries[(size_t) i].n_tokens = tokens_each;
            cu.push_back(cu.back() + tokens_each);
        }
        plan.e = entries;
        plan.n_tok = cu.back();
    }
};

int run_derive(const Step& s, int32_t* out, int64_t cap, int64_t* n_out) {
    const int idx = rad::derive_index("projection_on_rows");
    if (idx < 0) return -999;
    rad::DeriveInput in;
    in.plan = &s.plan;
    in.cu_seqlens = s.cu.data();
    in.n_tok = s.plan.n_tok;
    in.n_seq = (int64_t) s.plan.e.size();
    return rad::derive_row(idx)->fn(in, out, cap, n_out);
}

/* Plugin kernel lookup, dlopen'd from the build's radiance home (ctest sets RADIANCE_HOME), the
 * same way ref_test reaches it. */
const RadKernelInfo* plugin_kernel(const char* so_name, const char* op) {
    struct Cache {
        std::string name;
        int (*count)(void) = nullptr;
        const RadKernelInfo* (*at)(int) = nullptr;
    };
    static std::vector<Cache> caches;
    Cache* c = nullptr;
    for (auto& e : caches) {
        if (e.name == so_name) { c = &e; break; }
    }
    if (!c) {
        caches.push_back(Cache{ so_name, nullptr, nullptr });
        c = &caches.back();
        std::vector<std::string> paths;
        const std::string home = ::home();
        paths.push_back(home + "/kernels/" + so_name);
        paths.push_back(std::string("build/radiance_home/kernels/") + so_name);
        paths.push_back(std::string("./") + so_name);
        for (const std::string& p : paths) {
            void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!h) continue;
            c->count = (int (*)(void)) dlsym(h, "rad_kernel_count");
            c->at = (const RadKernelInfo* (*)(int)) dlsym(h, "rad_kernel_at");
            if (c->count && c->at) break;
            c->count = nullptr;
            c->at = nullptr;
        }
    }
    if (!c->count) return nullptr;
    for (int i = 0; i < c->count(); ++i) {
        const RadKernelInfo* k = c->at(i);
        if (k && k->op && std::strcmp(k->op, op) == 0) return k;
    }
    return nullptr;
}

const RadKernelInfo* libref_kernel(const char* op) {
    return plugin_kernel("libref.so", op);
}

}  // namespace

TEST(the_mask_follows_each_requests_own_choice) {
    Step s(2, 3);
    s.reqs[0].sp.use_control_vector = true;    /* this conversation asked for the vector */
    s.reqs[1].sp.use_control_vector = false;   /* this one did not */

    int32_t mask[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 8, &n));
    CHECK_EQ(n, (int64_t) 6);
    CHECK_EQ(mask[0], 1);
    CHECK_EQ(mask[2], 1);
    /* The second sequence's rows: untouched. A mixed step is what a naive "any request in the
     * step asked for it" would get wrong. */
    CHECK_EQ(mask[3], 0);
    CHECK_EQ(mask[5], 0);
}

TEST(the_mask_is_all_zero_when_no_request_asked) {
    Step s(3, 2);
    int32_t mask[8] = { 9, 9, 9, 9, 9, 9, 9, 9 };
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 8, &n));
    CHECK_EQ(n, (int64_t) 6);
    for (int i = 0; i < 6; ++i) CHECK_EQ(mask[i], 0);
}

TEST(the_derivation_refuses_a_buffer_too_small) {
    Step s(2, 4);
    int32_t mask[4] = {};
    int64_t n = 0;
    CHECK(run_derive(s, mask, 4, &n) < 0);   /* 8 rows in 4 slots */
}

TEST(the_reference_projection_removes_the_direction_per_stream) {
    /* Directly the operation the package's README states, on a synthetic stream: after one
     * application every stream's component along v is (1 - scale) times what it was, and with a
     * unit direction at the stored scale 1 it is exactly zero, i.e. h -= (h.v) v. */
    const int64_t n = 8, hc = 2, rows = 2;
    std::vector<float> h((size_t) (rows * hc * n));
    std::vector<float> v((size_t) n);
    std::vector<int32_t> on{ 1, 0 };
    for (int64_t i = 0; i < n; ++i) v[(size_t) i] = (i % 2) ? 0.6f : 0.8f;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < hc; ++c)
            for (int64_t i = 0; i < n; ++i)
                h[(size_t) ((r * hc + c) * n + i)] = (float) (0.1 * (r + 1) + 0.05 * (double) c +
                                                             0.01 * (double) i);

    /* The expected result, computed here independently of the kernel. */
    std::vector<float> want = h;
    for (int64_t c = 0; c < hc; ++c) {
        double dot = 0.0;
        for (int64_t i = 0; i < n; ++i) dot += (double) h[(size_t) ((0 * hc + c) * n + i)] * v[(size_t) i];
        for (int64_t i = 0; i < n; ++i)
            want[(size_t) ((0 * hc + c) * n + i)] =
                (float) ((double) h[(size_t) ((0 * hc + c) * n + i)] - dot * (double) v[(size_t) i]);
    }

    /* Call libref's own launch, the way the engine does: through the plugin's kernel table. */
    const RadKernelInfo* k = libref_kernel("hc_project");
    if (!k || !k->launch) {
        ARTIFACT_MISSING("libref.so with an hc_project kernel");
    }

    RadTensor t[3]{};
    t[0].data = h.data(); t[0].dtype = RAD_F32; t[0].rank = 2;
    t[0].shape[0] = rows; t[0].shape[1] = hc * n;
    t[0].stride[0] = hc * n; t[0].stride[1] = 1;
    t[1].data = v.data(); t[1].dtype = RAD_F32; t[1].rank = 1;
    t[1].shape[0] = n; t[1].stride[0] = 1;
    t[2].data = on.data(); t[2].dtype = RAD_I32; t[2].rank = 1;
    t[2].shape[0] = rows; t[2].stride[0] = 1;

    const RadParam ps[] = {
        RAD_RANGE("M", 1, (int64_t) rows),
        RAD_INT("n", n),
        RAD_INT("hc", hc),
        RAD_F64("scale", 1.0),
        RAD_STR("dtype", "f32"),
    };
    RadArgs a{};
    a.t = t; a.n_t = 3;
    a.p = ps; a.n_p = (int)(sizeof(ps) / sizeof(ps[0]));

    const int rc = k->launch(&a, nullptr);
    CHECK_OK(rc);

    for (size_t i = 0; i < h.size(); ++i) CHECK_NEAR(h[i], want[i], 1e-5);

    /* The row with a zero mask is untouched, bit for bit: that is what makes an unprojected
     * request identical to a deployment with no vector loaded. */
    for (int64_t c = 0; c < hc; ++c)
        for (int64_t i = 0; i < n; ++i) {
            const size_t k = (size_t) ((1 * hc + c) * n + i);
            CHECK_EQ(std::memcmp(&h[k], &want[k], sizeof(float)), 0);
        }
}

TEST(the_reference_hc_add_adds_scaled_vector_and_skips_off_rows) {
    const int64_t n = 8, hc = 2, rows = 2;
    const RadKernelInfo* k = libref_kernel("hc_add");
    if (!k || !k->launch) {
        ARTIFACT_MISSING("libref.so with an hc_add kernel");
    }

    for (const bool per_stream : { false, true }) {
        std::vector<float> h((size_t) (rows * hc * n));
        std::vector<float> v((size_t) ((per_stream ? hc : 1) * n));
        std::vector<int32_t> on{ 1, 0 };
        const double scale = per_stream ? -0.5 : 1.5;
        for (int64_t vr = 0; vr < (per_stream ? hc : 1); ++vr)
            for (int64_t i = 0; i < n; ++i)
                v[(size_t) (vr * n + i)] = (float) ((vr + 1) * (0.25 + 0.1 * (double) i));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < hc; ++c)
                for (int64_t i = 0; i < n; ++i)
                    h[(size_t) ((r * hc + c) * n + i)] = (float) (0.2 * (r + 1) + 0.05 * c + 0.01 * i);

        std::vector<float> want = h;
        for (int64_t c = 0; c < hc; ++c)
            for (int64_t i = 0; i < n; ++i)
                want[(size_t) (c * n + i)] =
                    (float) ((double) h[(size_t) (c * n + i)] +
                             scale * (double) v[(size_t) ((per_stream ? c : 0) * n + i)]);

        RadTensor t[3]{};
        t[0].data = h.data(); t[0].dtype = RAD_F32; t[0].rank = 2;
        t[0].shape[0] = rows; t[0].shape[1] = hc * n;
        t[0].stride[0] = hc * n; t[0].stride[1] = 1;
        t[1].data = v.data(); t[1].dtype = RAD_F32;
        if (per_stream) {
            t[1].rank = 2; t[1].shape[0] = hc; t[1].shape[1] = n;
            t[1].stride[0] = n; t[1].stride[1] = 1;
        } else {
            t[1].rank = 1; t[1].shape[0] = n; t[1].stride[0] = 1;
        }
        t[2].data = on.data(); t[2].dtype = RAD_I32; t[2].rank = 1;
        t[2].shape[0] = rows; t[2].stride[0] = 1;

        const RadParam ps[] = {
            RAD_RANGE("M", 1, (int64_t) rows),
            RAD_INT("n", n),
            RAD_INT("hc", hc),
            RAD_INT("vsep", per_stream ? n : 0),
            RAD_F64("scale", scale),
            RAD_STR("dtype", "f32"),
        };
        RadArgs a{};
        a.t = t; a.n_t = 3;
        a.p = ps; a.n_p = (int) (sizeof(ps) / sizeof(ps[0]));

        CHECK_OK(k->launch(&a, nullptr));
        for (size_t i = 0; i < h.size(); ++i) CHECK_NEAR(h[i], want[i], 1e-5);
        for (int64_t c = 0; c < hc; ++c)
            for (int64_t i = 0; i < n; ++i) {
                const size_t idx = (size_t) ((1 * hc + c) * n + i);
                CHECK_EQ(std::memcmp(&h[idx], &want[idx], sizeof(float)), 0);
            }
    }
}

/* Think-phase gating interactions: THINK_AFTER=N (N > 0) leaves all prefill tokens unsteered and
 * starts steering only at think decode token N, both with and without THINK_ONLY, and turns off
 * once </think> is emitted. */
TEST(think_phase_gating_think_after_and_prefill_last_only) {
    rad::Request r;
    r.sp.use_control_vector = true;
    r.sp.reasoning.open = 100;
    r.sp.reasoning.close = 101;
    r.sp.reasoning.starts_open = true;
    r.prompt = { 1, 2, 3, 4, 5 };   /* prompt_len = 5 */

    const rad::CvecGate after3{ /*think_only=*/true, /*output_only=*/false, /*prefill_last_only=*/false, /*think_after=*/3 };
    const rad::CvecGate after3_alone{ false, false, false, 3 };
    const rad::CvecGate last_only_think{ true, false, true, 0 };

    /* Prefill (output empty): THINK_AFTER=3 must leave every prefill token unsteered. */
    rad::StepEntry pf{};
    pf.req = &r; pf.ctx_len = 0; pf.n_tokens = 5;
    CHECK(!rad::cvec_entry_has_active_rows(pf, after3));
    CHECK(!rad::cvec_entry_has_active_rows(pf, after3_alone));
    /* PREFILL_LAST_ONLY with THINK_AFTER=0 steers only the final prompt token (pos == 4). */
    CHECK(rad::cvec_entry_has_active_rows(pf, last_only_think));
    for (int64_t p = 0; p < 4; ++p) CHECK(!rad::cvec_token_active(&r, p, last_only_think));
    CHECK(rad::cvec_token_active(&r, 4, last_only_think));

    /* Decode think tokens 1, 2: still below think_after=3. */
    r.output = { 10, 11 };
    rad::StepEntry dec{};
    dec.req = &r; dec.ctx_len = 6; dec.n_tokens = 1;
    CHECK(!rad::cvec_entry_has_active_rows(dec, after3));
    CHECK(!rad::cvec_entry_has_active_rows(dec, after3_alone));

    /* Decode think token 3 (rc.body == 3): steering turns ON. */
    r.output = { 10, 11, 12 };
    dec.ctx_len = 7;
    CHECK(rad::cvec_entry_has_active_rows(dec, after3));
    CHECK(rad::cvec_entry_has_active_rows(dec, after3_alone));
    /* Even if prompt is recomputed after preemption, prompt positions < 5 stay unsteered. */
    CHECK(!rad::cvec_entry_has_active_rows(pf, after3));
    for (int64_t p = 0; p < 5; ++p) CHECK(!rad::cvec_token_active(&r, p, after3));
    CHECK(rad::cvec_token_active(&r, 5, after3));

    /* After </think> (token 101): steering turns OFF. */
    r.output = { 10, 11, 12, 101 };
    dec.ctx_len = 8;
    CHECK(!rad::cvec_entry_has_active_rows(dec, after3));
    CHECK(!rad::cvec_entry_has_active_rows(dec, after3_alone));
    CHECK(!rad::cvec_entry_has_active_rows(dec, last_only_think));
}

/* Ramp gating: THINK_RAMP=4 linearly ramps from think_after=2 to full strength via negative
 * fixed-point flags in [-9999, -1], while hc_add interprets >0 as 1.0x and <0 as (-flag)/10000. */
TEST(think_ramp_gating_and_hc_add_fractional_scale) {
    rad::Request r;
    r.sp.use_control_vector = true;
    r.sp.reasoning.open = 100;
    r.sp.reasoning.close = 101;
    r.sp.reasoning.starts_open = true;
    r.prompt = { 1, 2, 3, 4, 5 };   /* prompt_len = 5 */

    const rad::CvecGate ramp{ /*think_only=*/true, /*output_only=*/false, /*prefill_last_only=*/false,
                              /*think_after=*/2, /*think_ramp=*/4 };

    /* Prefill stays unsteered. */
    for (int64_t p = 0; p < 5; ++p) CHECK_EQ(rad::cvec_row_flag(&r, p, ramp), 0);

    /* Body 0, 1: below think_after=2 -> 0. */
    r.output = { 10 };
    CHECK(!rad::cvec_req_active(&r, ramp));
    CHECK_EQ(rad::cvec_row_flag(&r, 5, ramp), 0);

    /* Body 2..5: linear ramp 1/5, 2/5, 3/5, 4/5 -> -2000, -4000, -6000, -8000. */
    r.output = { 10, 11 };
    CHECK(rad::cvec_req_active(&r, ramp));
    CHECK_EQ(rad::cvec_row_flag(&r, 6, ramp), -2000);
    /* Speculative draft tokens at pos 7, 8, 9, 10 advance along the ramp. */
    CHECK_EQ(rad::cvec_row_flag(&r, 7, ramp), -4000);
    CHECK_EQ(rad::cvec_row_flag(&r, 8, ramp), -6000);
    CHECK_EQ(rad::cvec_row_flag(&r, 9, ramp), -8000);
    CHECK_EQ(rad::cvec_row_flag(&r, 10, ramp), 1);

    /* After </think>: turns off completely. */
    r.output = { 10, 11, 12, 101 };
    CHECK(!rad::cvec_req_active(&r, ramp));
    CHECK_EQ(rad::cvec_row_flag(&r, 8, ramp), 0);

    /* Verify reference hc_add applies fractional ramp on negative flags and 1.0x on flag=1. */
    const RadKernelInfo* k = libref_kernel("hc_add");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_add kernel");
    const int64_t n = 4, hc = 2, rows = 4;
    std::vector<float> h((size_t) (rows * hc * n), 1.0f);
    std::vector<float> v((size_t) n, 2.0f);
    std::vector<int32_t> on{ 1, -5000, -2500, 0 };
    RadTensor t[3]{};
    t[0].data = h.data(); t[0].dtype = RAD_F32; t[0].rank = 2;
    t[0].shape[0] = rows; t[0].shape[1] = hc * n; t[0].stride[0] = hc * n; t[0].stride[1] = 1;
    t[1].data = v.data(); t[1].dtype = RAD_F32; t[1].rank = 1;
    t[1].shape[0] = n; t[1].stride[0] = 1;
    t[2].data = on.data(); t[2].dtype = RAD_I32; t[2].rank = 1;
    t[2].shape[0] = rows; t[2].stride[0] = 1;
    const RadParam ps[] = {
        RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_INT("vsep", 0), RAD_F64("scale", 0.5), RAD_STR("dtype", "f32"),
    };
    RadArgs a{}; a.t = t; a.n_t = 3; a.p = ps; a.n_p = (int) (sizeof(ps) / sizeof(ps[0]));
    CHECK_OK(k->launch(&a, nullptr));
    /* Row 0 (flag=1): 1.0 + 0.5*2.0 = 2.0; Row 1 (-5000): 1.5; Row 2 (-2500): 1.25; Row 3 (0): 1.0 */
    const float expected[4] = { 2.0f, 1.5f, 1.25f, 1.0f };
    for (int64_t rr = 0; rr < rows; ++rr)
        for (int64_t j = 0; j < hc * n; ++j)
            CHECK_NEAR(h[(size_t) (rr * hc * n + j)], expected[rr], 1e-5);
}

/* OUTPUT_ONLY=1: leaves prefill and <think> unsteered, turns ON immediately once </think> closes. */
TEST(output_only_gating_steers_only_post_think_output) {
    rad::Request r;
    r.sp.use_control_vector = true;
    r.sp.reasoning.open = 100;
    r.sp.reasoning.close = 101;
    r.sp.reasoning.starts_open = true;
    r.prompt = { 1, 2, 3, 4, 5 };

    const rad::CvecGate out_only{ /*think_only=*/false, /*output_only=*/true };

    /* Prefill and inside <think>: OFF. */
    rad::StepEntry pf{}; pf.req = &r; pf.ctx_len = 0; pf.n_tokens = 5;
    CHECK(!rad::cvec_entry_has_active_rows(pf, out_only));
    r.output = { 10, 11, 12 };
    rad::StepEntry dec{}; dec.req = &r; dec.ctx_len = 7; dec.n_tokens = 1;
    CHECK(!rad::cvec_entry_has_active_rows(dec, out_only));

    /* Once </think> (101) is emitted: ON for decode, still OFF for prompt recompute. */
    r.output = { 10, 11, 12, 101 };
    dec.ctx_len = 8;
    CHECK(rad::cvec_entry_has_active_rows(dec, out_only));
    CHECK_EQ(rad::cvec_row_flag(&r, 8, out_only), 1);
    CHECK_EQ(rad::cvec_row_flag(&r, 4, out_only), 0);
}

/* CAST mode: verifies phase coding (1=ROUTE, 2=THINK_EARLY, 3=THINK_LATE, 4=OUTPUT) AND
 * reference hc_cast_route + hc_cast_add latching across two concurrent slots with different routes! */
TEST(cast_sequence_latched_routing_and_phase_steering) {
    rad::Request r;
    r.sp.use_control_vector = true;
    r.sp.reasoning.open = 100;
    r.sp.reasoning.close = 101;
    r.sp.reasoning.starts_open = true;
    r.prompt = { 1, 2, 3, 4, 5 };  /* prompt_len = 5 -> last prefill pos = 4 */

    rad::CvecGate cg{};
    cg.cast_mode = true;
    cg.cast_think_after = 2;

    /* Earlier prefill positions stay 0; last prefill pos (4) emits phase 1 (ROUTE). */
    for (int64_t p = 0; p < 4; ++p) CHECK_EQ(rad::cvec_row_flag(&r, p, cg), 0);
    CHECK_EQ(rad::cvec_row_flag(&r, 4, cg), 1);
    /* Decode inside <think>: body=1 -> THINK_EARLY (2); body=2 -> THINK_LATE (3). */
    r.output = { 10 };
    CHECK_EQ(rad::cvec_row_flag(&r, 5, cg), 2);
    r.output = { 10, 11 };
    CHECK_EQ(rad::cvec_row_flag(&r, 6, cg), 3);
    /* After </think>: OUTPUT (4). */
    r.output = { 10, 11, 101 };
    CHECK_EQ(rad::cvec_row_flag(&r, 7, cg), 4);

    /* Test ref_hc_cast_route + ref_hc_cast_add on 2 routes, 2 experts, hc=2, n=4. */
    const RadKernelInfo* kr = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka = libref_kernel("hc_cast_add");
    if (!kr || !ka) ARTIFACT_MISSING("libref.so with hc_cast_route and hc_cast_add");

    const int64_t n = 4, hc = 2, hn = hc * n, n_routes = 2, n_experts = 2, max_slots = 4;
    /* rtbl = [mu(8), W0(8), W1(8), bias(2)]. W0 = +e0, W1 = +e1. */
    std::vector<float> rtbl((size_t)((1 + n_routes) * hn + n_routes), 0.0f);
    rtbl[(size_t)(1 * hn + 0)] = 1.0f;
    rtbl[(size_t)(2 * hn + 1)] = 1.0f;
    std::vector<int32_t> seq_route((size_t)max_slots, -1);

    /* Prefill batch: row 0 (slot 0) aligns with W0 -> route 0; row 1 (slot 2) aligns with W1 -> route 1. */
    std::vector<float> h_pf((size_t)(2 * hn), 0.0f);
    h_pf[0] = 5.0f;
    h_pf[(size_t)(hn + 1)] = 5.0f;
    std::vector<int32_t> on_pf = { (1 << 20) | (0 << 8) | 1, (1 << 20) | (2 << 8) | 1 };

    RadTensor tr[4]{};
    tr[0].data = h_pf.data(); tr[0].dtype = RAD_F32; tr[0].rank = 2;
    tr[0].shape[0] = 2; tr[0].shape[1] = hn; tr[0].stride[0] = hn; tr[0].stride[1] = 1;
    tr[1].data = rtbl.data(); tr[1].dtype = RAD_F32; tr[1].rank = 1;
    tr[1].shape[0] = (int64_t)rtbl.size(); tr[1].stride[0] = 1;
    tr[2].data = on_pf.data(); tr[2].dtype = RAD_I32; tr[2].rank = 1;
    tr[2].shape[0] = 2; tr[2].stride[0] = 1;
    tr[3].data = seq_route.data(); tr[3].dtype = RAD_I32; tr[3].rank = 1;
    tr[3].shape[0] = max_slots; tr[3].stride[0] = 1;
    const RadParam pr[] = {
        RAD_RANGE("M", 1, 2), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_INT("n_routes", n_routes), RAD_INT("max_slots", max_slots),
        RAD_F64("min_margin", 0.0), RAD_STR("dtype", "f32"),
    };
    RadArgs ar{}; ar.t = tr; ar.n_t = 4; ar.p = pr; ar.n_p = (int)(sizeof(pr)/sizeof(pr[0]));
    CHECK_OK(kr->launch(&ar, nullptr));
    CHECK_EQ(seq_route[0], 0);
    CHECK_EQ(seq_route[2], 1);
    CHECK_EQ(seq_route[1], -1);

    /* Route 0 -> [-1, 0, -1] (expert 0 only in THINK_LATE); Route 1 -> [-1, -1, 1] (expert 1 only in OUTPUT). */
    std::vector<int32_t> rmap = { -1, 0, -1,  -1, -1, 1 };
    /* v: expert 0 adds +10, expert 1 adds +20. */
    std::vector<float> v((size_t)(n_experts * hn), 0.0f);
    for (int64_t j = 0; j < hn; ++j) { v[(size_t)j] = 10.0f; v[(size_t)(hn + j)] = 20.0f; }

    /* Decode batch of 4 rows:
     *   row 0: slot 0, THINK_LATE (3) -> expert 0 (+10)
     *   row 1: slot 0, OUTPUT     (4) -> none     (+0)
     *   row 2: slot 2, THINK_LATE (3) -> none     (+0)
     *   row 3: slot 2, OUTPUT     (4) -> expert 1 (+20) */
    std::vector<float> h_dec((size_t)(4 * hn), 1.0f);
    std::vector<int32_t> on_dec = {
        (1 << 20) | (0 << 8) | 3,
        (1 << 20) | (0 << 8) | 4,
        (1 << 20) | (2 << 8) | 3,
        (1 << 20) | (2 << 8) | 4,
    };
    RadTensor ta[5]{};
    ta[0].data = h_dec.data(); ta[0].dtype = RAD_F32; ta[0].rank = 2;
    ta[0].shape[0] = 4; ta[0].shape[1] = hn; ta[0].stride[0] = hn; ta[0].stride[1] = 1;
    ta[1].data = v.data(); ta[1].dtype = RAD_F32; ta[1].rank = 2;
    ta[1].shape[0] = n_experts * hc; ta[1].shape[1] = n; ta[1].stride[0] = n; ta[1].stride[1] = 1;
    ta[2].data = on_dec.data(); ta[2].dtype = RAD_I32; ta[2].rank = 1;
    ta[2].shape[0] = 4; ta[2].stride[0] = 1;
    ta[3].data = seq_route.data(); ta[3].dtype = RAD_I32; ta[3].rank = 1;
    ta[3].shape[0] = max_slots; ta[3].stride[0] = 1;
    ta[4].data = rmap.data(); ta[4].dtype = RAD_I32; ta[4].rank = 1;
    ta[4].shape[0] = n_routes * 3; ta[4].stride[0] = 1;
    const RadParam pa[] = {
        RAD_RANGE("M", 1, 4), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_INT("n_routes", n_routes), RAD_INT("n_experts", n_experts),
        RAD_INT("max_slots", max_slots), RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
    };
    RadArgs aa{}; aa.t = ta; aa.n_t = 5; aa.p = pa; aa.n_p = (int)(sizeof(pa)/sizeof(pa[0]));
    CHECK_OK(ka->launch(&aa, nullptr));
    const float want[4] = { 11.0f, 1.0f, 1.0f, 21.0f };
    for (int r0 = 0; r0 < 4; ++r0)
        for (int j = 0; j < hn; ++j)
            CHECK_NEAR(h_dec[(size_t)(r0 * hn + j)], want[r0], 1e-5);
}

/* Two independent CvecCastState contexts must never clobber each other's CAST mode,
 * think_after threshold, or route_slots (multi-model Fleet isolation). */
TEST(two_cast_contexts_do_not_clobber_each_other) {
    rad::CvecCastState ctx1, ctx2;
    rad::cvec_set_cast_mode(&ctx1, true, 10);
    rad::cvec_set_cast_mode(&ctx2, false, 24);

    /* Context 2 disabled must not disable context 1. */
    const rad::CvecGate g1 = rad::cvec_gate_from_env(&ctx1);
    const rad::CvecGate g2 = rad::cvec_gate_from_env(&ctx2);
    const rad::CvecGate g0 = rad::cvec_gate_from_env(nullptr);
    CHECK_EQ(g1.cast_mode, true);
    CHECK_EQ(g1.cast_think_after, (int64_t) 10);
    CHECK_EQ(g2.cast_mode, false);
    CHECK_EQ(g0.cast_mode, false);

    /* Enable ctx2 with a different think_after=1 and drive projection_on_rows on both. */
    rad::cvec_set_cast_mode(&ctx2, true, 1);

    Step s(1, 2);
    s.reqs[0].sp.use_control_vector = true;
    s.reqs[0].sp.reasoning.open = 100;
    s.reqs[0].sp.reasoning.close = 101;
    s.reqs[0].sp.reasoning.starts_open = true;
    s.reqs[0].prompt = { 1, 2, 3 };
    s.reqs[0].output = { 10, 11, 12 };  /* body == 3: < 10 (phase 2) for ctx1, >= 1 (phase 3) for ctx2 */
    s.plan.e[0].ctx_len = 2;            /* pos 2 = prefill last (phase 1), pos 3 = decode (phase 2 or 3) */
    s.plan.e[0].card = 5;

    const int idx = rad::derive_index("projection_on_rows");
    REQUIRE(idx >= 0);

    int32_t out1[4] = {}, out2[4] = {};
    int64_t n1 = 0, n2 = 0;
    rad::DeriveInput in1{};
    in1.plan = &s.plan; in1.cu_seqlens = s.cu.data();
    in1.n_tok = s.plan.n_tok; in1.n_seq = 1; in1.cvec_cast = &ctx1;
    rad::DeriveInput in2 = in1;
    in2.cvec_cast = &ctx2;

    CHECK_OK(rad::derive_row(idx)->fn(in1, out1, 4, &n1));
    CHECK_OK(rad::derive_row(idx)->fn(in2, out2, 4, &n2));
    CHECK_EQ(n1, (int64_t) 2);
    CHECK_EQ(n2, (int64_t) 2);
    CHECK_EQ(out1[0], (1 << 20) | (5 << 8) | 1);
    CHECK_EQ(out1[1], (1 << 20) | (5 << 8) | 2);  /* think_after=10 -> THINK_EARLY */
    CHECK_EQ(out2[0], (1 << 20) | (5 << 8) | 1);
    CHECK_EQ(out2[1], (1 << 20) | (5 << 8) | 3);  /* think_after=1  -> THINK_LATE  */

    /* Resetting ctx2 and draining ctx2's slots must leave ctx1 intact. */
    rad::cvec_set_cast_mode(&ctx2, false, 24);
    (void) rad::cvec_take_cast_route_slots(&ctx2);
    CHECK_EQ(rad::cvec_gate_from_env(&ctx1).cast_mode, true);
    CHECK_EQ(rad::cvec_gate_from_env(&ctx1).cast_think_after, (int64_t) 10);

    std::memset(out1, 0, sizeof(out1));
    std::memset(out2, 0, sizeof(out2));
    CHECK_OK(rad::derive_row(idx)->fn(in1, out1, 4, &n1));
    CHECK_OK(rad::derive_row(idx)->fn(in2, out2, 4, &n2));
    CHECK_EQ(out1[0], (1 << 20) | (5 << 8) | 1);
    CHECK_EQ(out1[1], (1 << 20) | (5 << 8) | 2);
    CHECK_EQ(out2[0], 1);
    CHECK_EQ(out2[1], 1);
}

/* Adversarial geometry overflow & divide-by-zero regression (G1): both libref.so and libavx.so
 * must reject overflowing (n, hc, lowrank, n_routes, n_experts) across all hc_* and mtp_enter
 * kernels with RAD_E_SHAPE (-1) instead of wrapping, dividing by zero, or writing OOB. */
TEST(hc_kernels_reject_geometry_overflow_in_libref_and_libavx) {
    std::vector<float> fbuf(64, 1.0f);
    std::vector<int32_t> ibuf(64, 1);

    auto ften = [&](int64_t len) {
        RadTensor t{};
        t.data = fbuf.data(); t.dtype = RAD_F32; t.rank = 1;
        t.shape[0] = len; t.stride[0] = 1;
        return t;
    };
    auto iten = [&](int64_t len) {
        RadTensor t{};
        t.data = ibuf.data(); t.dtype = RAD_I32; t.rank = 1;
        t.shape[0] = len; t.stride[0] = 1;
        return t;
    };

    struct Case { int64_t n; int64_t hc; };
    const Case bad_nhc[] = {
        { 1LL << 60, 16 },              /* hc*n wraps to 0 (div-by-zero if unguarded) */
        { (1LL << 62) + 1, 4 },         /* hc*n wraps to 4 */
        { 1, 1LL << 62 },               /* hc*n fits, rows*hc overflows on 64-elem tensor */
    };

    for (const char* so : { "libref.so", "libavx.so" }) {
        const RadKernelInfo* k_enter = plugin_kernel(so, "hc_enter");
        const RadKernelInfo* k_read  = plugin_kernel(so, "hc_read");
        const RadKernelInfo* k_write = plugin_kernel(so, "hc_write");
        const RadKernelInfo* k_proj  = plugin_kernel(so, "hc_project");
        const RadKernelInfo* k_add   = plugin_kernel(so, "hc_add");
        const RadKernelInfo* k_route = plugin_kernel(so, "hc_cast_route");
        const RadKernelInfo* k_cadd  = plugin_kernel(so, "hc_cast_add");
        const RadKernelInfo* k_mtp   = plugin_kernel(so, "mtp_enter");
        if (!k_enter || !k_read || !k_write || !k_proj || !k_add || !k_route || !k_cadd || !k_mtp) {
            ARTIFACT_MISSING(std::string(so) + " with all hc_* and mtp_enter kernels");
            continue;
        }

        for (const Case& c : bad_nhc) {
            /* 1. hc_enter */
            {
                RadTensor t[2] = { ften(64), ften(64) };
                const RadParam p[] = { RAD_INT("n", c.n), RAD_INT("hc", c.hc), RAD_STR("dtype", "f32") };
                RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = 3;
                CHECK_EQ(k_enter->launch(&a, nullptr), RAD_E_SHAPE);
            }
            /* 2. hc_read */
            {
                RadTensor t[6] = { ften(64), ften(64), ften(64), ften(64), RadTensor{}, ften(64) };
                const RadParam p[] = {
                    RAD_RANGE("M", 1, 64), RAD_INT("n", c.n), RAD_INT("hc", c.hc),
                    RAD_INT("lowrank", 4), RAD_F64("eps", 1e-6), RAD_STR("dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = 6;
                CHECK_EQ(k_read->launch(&a, nullptr), RAD_E_SHAPE);
            }
            /* 3. hc_write */
            {
                RadTensor t[3] = { ften(64), ften(64), ften(64) };
                const RadParam p[] = { RAD_INT("n", c.n), RAD_INT("hc", c.hc), RAD_STR("dtype", "f32") };
                RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 3;
                CHECK_EQ(k_write->launch(&a, nullptr), RAD_E_SHAPE);
            }
            /* 4. hc_project (vsep=0 and vsep=n) */
            for (const int64_t vsep : { (int64_t)0, c.n }) {
                RadTensor t[3] = { ften(64), ften(64), iten(64) };
                const RadParam p[] = {
                    RAD_INT("n", c.n), RAD_INT("hc", c.hc), RAD_INT("vsep", vsep),
                    RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 5;
                CHECK_EQ(k_proj->launch(&a, nullptr), RAD_E_SHAPE);
            }
            /* 5. hc_add (vsep=0 and vsep=n) */
            for (const int64_t vsep : { (int64_t)0, c.n }) {
                RadTensor t[3] = { ften(64), ften(64), iten(64) };
                const RadParam p[] = {
                    RAD_INT("n", c.n), RAD_INT("hc", c.hc), RAD_INT("vsep", vsep),
                    RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 5;
                CHECK_EQ(k_add->launch(&a, nullptr), RAD_E_SHAPE);
            }
            /* 6. hc_cast_route */
            {
                RadTensor t[4] = { ften(64), ften(64), iten(64), iten(64) };
                const RadParam p[] = {
                    RAD_RANGE("M", 1, 64), RAD_INT("n", c.n), RAD_INT("hc", c.hc),
                    RAD_INT("n_routes", 2), RAD_INT("max_slots", 4),
                    RAD_F64("min_margin", 0.0), RAD_STR("dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 7;
                CHECK_EQ(k_route->launch(&a, nullptr), RAD_E_SHAPE);
            }
            /* 7. hc_cast_add */
            {
                RadTensor t[5] = { ften(64), ften(64), iten(64), iten(64), iten(64) };
                const RadParam p[] = {
                    RAD_RANGE("M", 1, 64), RAD_INT("n", c.n), RAD_INT("hc", c.hc),
                    RAD_INT("n_routes", 2), RAD_INT("n_experts", 2), RAD_INT("max_slots", 4),
                    RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 8;
                CHECK_EQ(k_cadd->launch(&a, nullptr), RAD_E_SHAPE);
            }
            /* 8. mtp_enter */
            {
                RadTensor t[7] = {
                    ften(64), ften(64), ften(64), ften(64), ften(64), ften(64), ften(64)
                };
                const RadParam p[] = {
                    RAD_RANGE("M", 1, 64), RAD_INT("n", c.n), RAD_INT("hc", c.hc),
                    RAD_F64("eps", 1e-6), RAD_STR("dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 7; a.p = p; a.n_p = 5;
                CHECK_EQ(k_mtp->launch(&a, nullptr), RAD_E_SHAPE);
            }
        }

        /* Secondary parameter overflows where hc*n itself fits in int64_t: */
        /* hc_read: lr * hn overflows */
        for (const int64_t lr : { 1LL << 60, 1LL << 62 }) {
            RadTensor t[6] = { ften(64), ften(64), ften(64), ften(64), RadTensor{}, ften(64) };
            const RadParam p[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", 4), RAD_INT("hc", 2),
                RAD_INT("lowrank", lr), RAD_F64("eps", 1e-6), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = 6;
            CHECK_EQ(k_read->launch(&a, nullptr), RAD_E_SHAPE);
        }
        /* hc_cast_route: (1 + n_routes) * hn overflows even when hn = hc * n fits */
        {
            RadTensor t[4] = { ften(64), ften(64), iten(64), iten(64) };
            const RadParam p[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", 1LL << 61), RAD_INT("hc", 2),
                RAD_INT("n_routes", 4), RAD_INT("max_slots", 4),
                RAD_F64("min_margin", 0.0), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 7;
            CHECK_EQ(k_route->launch(&a, nullptr), RAD_E_SHAPE);
        }
        /* hc_cast_add: n_experts * hn overflows; n_routes * 3 overflows */
        {
            RadTensor t[5] = { ften(64), ften(64), iten(64), iten(64), iten(64) };
            const RadParam p1[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", 1LL << 60), RAD_INT("hc", 2),
                RAD_INT("n_routes", 2), RAD_INT("n_experts", 4), RAD_INT("max_slots", 4),
                RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
            };
            RadArgs a1{}; a1.t = t; a1.n_t = 5; a1.p = p1; a1.n_p = 8;
            CHECK_EQ(k_cadd->launch(&a1, nullptr), RAD_E_SHAPE);

            const RadParam p2[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", 4), RAD_INT("hc", 2),
                RAD_INT("n_routes", 1LL << 62), RAD_INT("n_experts", 1), RAD_INT("max_slots", 4),
                RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
            };
            RadArgs a2{}; a2.t = t; a2.n_t = 5; a2.p = p2; a2.n_p = 8;
            CHECK_EQ(k_cadd->launch(&a2, nullptr), RAD_E_SHAPE);
        }
        /* mtp_enter: n * n wraps to 0 even when hc * n fits */
        {
            RadTensor t[7] = {
                ften(64), ften(64), ften(64), ften(64), ften(64), ften(64), ften(64)
            };
            const RadParam p[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", 1LL << 32), RAD_INT("hc", 2),
                RAD_F64("eps", 1e-6), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 7; a.p = p; a.n_p = 5;
            CHECK_EQ(k_mtp->launch(&a, nullptr), RAD_E_SHAPE);
        }
    }
}

/* Adversarial geometry overflow & divide-by-zero regression (G3 + siblings): both libref.so and
 * libavx.so must reject overflowing multi-parameter products in row_topk_merge, ple_gate,
 * dflash_select, and sibling ops with RAD_E_SHAPE (-1) instead of SIGFPE / SIGSEGV. */
TEST(multi_param_kernels_reject_geometry_overflow_in_libref_and_libavx) {
    std::vector<float> fbuf(64, 1.0f);
    std::vector<int32_t> ibuf(64, 1);

    auto make_t = [&](void* ptr, uint32_t dt, std::initializer_list<int64_t> dims) {
        RadTensor t{};
        t.data = ptr; t.dtype = dt; t.rank = (uint32_t)dims.size();
        int64_t st = 1;
        int i = (int)t.rank - 1;
        for (auto it = dims.end(); it != dims.begin();) {
            --it;
            t.shape[i] = *it;
            t.stride[i] = st;
            st *= (*it > 0 ? *it : 1);
            --i;
        }
        return t;
    };

    for (const char* so : { "libref.so", "libavx.so" }) {
        const RadKernelInfo* k_merge  = plugin_kernel(so, "row_topk_merge");
        const RadKernelInfo* k_ple    = plugin_kernel(so, "ple_gate");
        const RadKernelInfo* k_dfsel  = plugin_kernel(so, "dflash_select");
        const RadKernelInfo* k_parg   = plugin_kernel(so, "pair_argmax");
        const RadKernelInfo* k_dftree = plugin_kernel(so, "dflash_tree");
        const RadKernelInfo* k_dfmk   = plugin_kernel(so, "dflash_markov_greedy");
        const RadKernelInfo* k_agath  = plugin_kernel(so, "all_gather");
        const RadKernelInfo* k_ared   = plugin_kernel(so, "all_reduce");
        const RadKernelInfo* k_pconv  = plugin_kernel(so, "ple_conv");
        if (!k_merge || !k_ple || !k_dfsel || !k_parg || !k_dftree || !k_dfmk ||
            !k_agath || !k_ared || !k_pconv) {
            ARTIFACT_MISSING(std::string(so) + " with G3 and sibling kernels");
            continue;
        }

        /* 1. row_topk_merge: W * R * 2 wraps to 0 (div-by-zero SIGFPE) and M * R overflows */
        {
            RadTensor t[3] = {
                make_t(fbuf.data(), RAD_F32, { 1, 64 }),
                make_t(ibuf.data(), RAD_I32, { 1, 64 }),
                make_t(fbuf.data(), RAD_F32, { 1, 64 }),
            };
            const RadParam p1[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("R", 2), RAD_INT("world_size", 1LL << 62),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a1{}; a1.t = t; a1.n_t = 3; a1.p = p1; a1.n_p = 4;
            CHECK_EQ(k_merge->launch(&a1, nullptr), RAD_E_SHAPE);

            const RadParam p2[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("R", 1LL << 62), RAD_INT("world_size", 2),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a2{}; a2.t = t; a2.n_t = 3; a2.p = p2; a2.n_p = 4;
            CHECK_EQ(k_merge->launch(&a2, nullptr), RAD_E_SHAPE);
        }

        /* 2. ple_gate: hc * n wraps to 0 (bypasses numel, causes SIGSEGV) or wraps to 4 */
        for (const auto& nhc : std::initializer_list<std::pair<int64_t, int64_t>>{
                 { 4, 1LL << 62 }, { (1LL << 62) + 1, 4 }, { 1, 1LL << 62 } }) {
            RadTensor t[8] = {
                make_t(fbuf.data(), RAD_F32, { 1, 64 }), make_t(fbuf.data(), RAD_F32, { 1, 64 }),
                make_t(fbuf.data(), RAD_F32, { 1, 64 }), make_t(fbuf.data(), RAD_F32, { 64 }),
                make_t(fbuf.data(), RAD_F32, { 64 }),    make_t(fbuf.data(), RAD_F32, { 64 }),
                make_t(fbuf.data(), RAD_F32, { 1, 64 }), make_t(fbuf.data(), RAD_F32, { 1, 64 }),
            };
            const RadParam p[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", nhc.first), RAD_INT("hc", nhc.second),
                RAD_F64("eps", 1e-6), RAD_F64("wadd", 0.0), RAD_F64("gate_eps", 1e-6),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = 7;
            CHECK_EQ(k_ple->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 3. dflash_select: steps * top_k wraps to 0 (div-by-zero SIGFPE) and nv * rank overflows */
        {
            RadTensor t[7] = {
                make_t(ibuf.data(), RAD_I32, { 1, 64 }), make_t(fbuf.data(), RAD_F32, { 1, 64 }),
                RadTensor{},                             make_t(ibuf.data(), RAD_I32, { 1 }),
                make_t(fbuf.data(), RAD_F32, { 4, 4 }),  make_t(fbuf.data(), RAD_F32, { 4, 4 }),
                make_t(ibuf.data(), RAD_I32, { 1, 64 }),
            };
            const RadParam p1[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("steps", 1LL << 32), RAD_INT("top_k", 1LL << 32),
                RAD_INT("rank", 4), RAD_INT("n_vocab", 4), RAD_INT("anchor_stride", 1),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a1{}; a1.t = t; a1.n_t = 7; a1.p = p1; a1.n_p = 7;
            CHECK_EQ(k_dfsel->launch(&a1, nullptr), RAD_E_SHAPE);

            const RadParam p2[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("steps", 1), RAD_INT("top_k", 4),
                RAD_INT("rank", 1LL << 32), RAD_INT("n_vocab", 1LL << 32), RAD_INT("anchor_stride", 1),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a2{}; a2.t = t; a2.n_t = 7; a2.p = p2; a2.n_p = 7;
            CHECK_EQ(k_dfsel->launch(&a2, nullptr), RAD_E_SHAPE);
        }

        /* 4. Sibling pair_argmax: n * 2 wraps to 0 */
        {
            RadTensor t[3] = {
                make_t(fbuf.data(), RAD_F32, { 1, 64 }),
                make_t(ibuf.data(), RAD_I32, { 1 }),
                make_t(fbuf.data(), RAD_F32, { 1 }),
            };
            const RadParam p[] = { RAD_RANGE("M", 1, 64), RAD_INT("n", 1LL << 62), RAD_STR("dtype", "f32") };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 3;
            CHECK_EQ(k_parg->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 5. Sibling dflash_tree: steps * top_k wraps to 0 */
        {
            RadTensor t[8] = {
                make_t(ibuf.data(), RAD_I32, { 1, 64 }), make_t(fbuf.data(), RAD_F32, { 1, 64 }),
                RadTensor{},                             make_t(ibuf.data(), RAD_I32, { 1 }),
                make_t(fbuf.data(), RAD_F32, { 4, 4 }),  make_t(fbuf.data(), RAD_F32, { 4, 4 }),
                make_t(ibuf.data(), RAD_I32, { 1, 64 }), make_t(ibuf.data(), RAD_I32, { 1, 64 }),
            };
            const RadParam p[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("steps", 1LL << 32), RAD_INT("top_k", 1LL << 32),
                RAD_INT("rank", 4), RAD_INT("n_vocab", 4), RAD_INT("nodes", 1),
                RAD_F64("temp", 1.0), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = 8;
            CHECK_EQ(k_dftree->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 6. Sibling dflash_markov_greedy: steps * n_vocab wraps to 0 */
        {
            std::vector<uint16_t> bfbuf(64, 0x3c00);
            RadTensor t[7] = {
                make_t(bfbuf.data(), RAD_BF16, { 1, 64 }), make_t(ibuf.data(), RAD_I32, { 1 }),
                make_t(bfbuf.data(), RAD_BF16, { 4, 4 }),  make_t(bfbuf.data(), RAD_BF16, { 4, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 64 }),   make_t(ibuf.data(), RAD_I32, { 1, 64 }),
                make_t(ibuf.data(), RAD_I32, { 1, 64 }),
            };
            const RadParam p[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("steps", 1LL << 32), RAD_INT("rank", 4),
                RAD_INT("n_vocab", 1LL << 32), RAD_STR("dtype", "bf16"),
            };
            RadArgs a{}; a.t = t; a.n_t = 7; a.p = p; a.n_p = 5;
            CHECK_EQ(k_dfmk->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 7. Sibling all_gather & all_reduce: world_size narrowing (1LL<<32 -> 0, 1LL<<31 -> INT_MIN)
         * and shape overflow must be rejected on BOTH libref.so and libavx.so without RAD_OK or OOB. */
        {
            std::vector<float> big_x(2048, 1.0f);
            std::vector<float> small_y(1, 0.0f);
            for (const int64_t ws : { 1LL << 32, 1LL << 31, 1LL << 62 }) {
                RadTensor t[2] = {
                    make_t(fbuf.data(), RAD_F32, { 4 }), make_t(fbuf.data(), RAD_F32, { 4 }),
                };
                const RadParam p[] = {
                    RAD_RANGE("numel", 1, 4), RAD_INT("world_size", ws), RAD_STR("dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = 3;
                const int rc = k_agath->launch(&a, nullptr);
                CHECK(rc == RAD_E_SHAPE || rc == RAD_E_UNSUPPORTED);

                RadTensor ts[2] = {
                    make_t(big_x.data(), RAD_F32, { 2048 }),
                    make_t(small_y.data(), RAD_F32, { 1 }),
                };
                const RadParam ps[] = {
                    RAD_RANGE("numel", 1, 2048), RAD_INT("world_size", ws), RAD_STR("dtype", "f32"),
                };
                RadArgs as{}; as.t = ts; as.n_t = 2; as.p = ps; as.n_p = 3;
                const int rcs = k_agath->launch(&as, nullptr);
                CHECK(rcs == RAD_E_SHAPE || rcs == RAD_E_UNSUPPORTED);
            }

            for (const int64_t ws : { 1LL << 32, 1LL << 31, 0LL }) {
                RadTensor t[2] = {
                    make_t(fbuf.data(), RAD_F32, { 4 }), make_t(fbuf.data(), RAD_F32, { 4 }),
                };
                const RadParam p[] = {
                    RAD_RANGE("numel", 1, 4), RAD_INT("world_size", ws), RAD_STR("dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = 3;
                const int rc = k_ared->launch(&a, nullptr);
                CHECK(rc == RAD_E_SHAPE || rc == RAD_E_UNSUPPORTED);

                RadArgs a_inplace{}; a_inplace.t = t; a_inplace.n_t = 1; a_inplace.p = p; a_inplace.n_p = 3;
                const int rci = k_ared->launch(&a_inplace, nullptr);
                CHECK(rci == RAD_E_SHAPE || rci == RAD_E_UNSUPPORTED);

                if (k_ared->init) {
                    void* inst = nullptr;
                    const int rc_init = k_ared->init(p, 3, 0, 1, &inst);
                    CHECK(rc_init == RAD_E_SHAPE || rc_init == RAD_E_UNSUPPORTED);
                    CHECK(inst == nullptr);
                }
            }

            if (k_ared->scratch) {
                const RadParam p_ovf[] = {
                    RAD_INT("numel", 1LL << 62), RAD_INT("world_size", 2), RAD_STR("dtype", "f32"),
                };
                RadArgs a_ovf{}; a_ovf.p = p_ovf; a_ovf.n_p = 3;
                CHECK_EQ(k_ared->scratch(&a_ovf), RAD_E_SHAPE);

                const RadParam p_ws[] = {
                    RAD_INT("numel", 4), RAD_INT("world_size", 1LL << 32), RAD_STR("dtype", "f32"),
                };
                RadArgs a_ws{}; a_ws.p = p_ws; a_ws.n_p = 3;
                const int64_t sc_ws = k_ared->scratch(&a_ws);
                CHECK(sc_ws == RAD_E_SHAPE || sc_ws == RAD_E_UNSUPPORTED);
            }
        }

        /* 7b. Sibling gated_quant_fp8 (libref/ref_quant.cpp): 2 * n wraps to 0 */
        if (const RadKernelInfo* k_gqf = plugin_kernel(so, "gated_quant_fp8")) {
            RadTensor t[3] = {
                make_t(fbuf.data(), RAD_F32, { 1, 64 }),
                make_t(fbuf.data(), RAD_F32, { 1, 64 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1 }),
            };
            const RadParam p[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", 1LL << 62), RAD_INT("group", 1),
                RAD_STR("act", "silu"), RAD_STR("dtype", "fp8a8"),
            };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 5;
            CHECK_EQ(k_gqf->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 8. Sibling ple_conv: (width - 1) * dilation overflow */
        {
            RadTensor t[9] = {
                make_t(fbuf.data(), RAD_F32, { 1, 4 }), make_t(fbuf.data(), RAD_F32, { 4, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 4, 9 }), make_t(ibuf.data(), RAD_I32, { 2 }),
                make_t(fbuf.data(), RAD_F32, { 1, 4 }), RadTensor{}, RadTensor{}, RadTensor{},
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
            };
            const RadParam p[] = {
                RAD_RANGE("M", 1, 64), RAD_INT("n", 4), RAD_INT("width", (1LL << 62) + 1),
                RAD_INT("dilation", 4), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 9; a.p = p; a.n_p = 5;
            CHECK_EQ(k_pconv->launch(&a, nullptr), RAD_E_UNSUPPORTED);
        }
    }
}

/* Adversarial geometry overflow & divide-by-zero regression (G4 + proactive sweep): both
 * libref.so and libavx.so must reject overflowing multi-parameter products across all 14 G4 ops
 * and sweep-hardened sibling ops with RAD_E_SHAPE (< 0) instead of SIGFPE / SIGSEGV. */
TEST(g4_and_sweep_kernels_reject_geometry_overflow_in_libref_and_libavx) {
    std::vector<float> fbuf(128, 1.0f);
    std::vector<int32_t> ibuf(128, 0);
    ibuf[1] = 1;
    std::vector<int32_t> cu_ovf = { 0, 1 };
    std::vector<uint16_t> bfbuf(128, 0x3f80u);
    std::vector<uint16_t> bfbuf2(128, 0x3f80u);

    auto make_t = [&](void* ptr, uint32_t dt, std::initializer_list<int64_t> dims) {
        RadTensor t{};
        t.data = ptr;
        t.dtype = dt;
        t.rank = (uint32_t)dims.size();
        int64_t st = 1;
        for (int i = (int)t.rank - 1; i >= 0; --i) {
            auto it = dims.begin();
            std::advance(it, i);
            t.shape[i] = *it;
            t.stride[i] = st;
            st = (*it > 0 && st <= INT64_MAX / *it) ? st * *it : 1;
        }
        return t;
    };

    for (const char* so : { "libref.so", "libavx.so" }) {
        /* 1. attn_paged (rank-2 q): gqa * kv_heads * head_dim wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "attn_paged")) {
            RadTensor t[8] = {
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 2, 2, 4 }),
                make_t(ibuf.data(), RAD_I32, { 1, 1 }),
                make_t(ibuf.data(), RAD_I32, { 1 }),
                RadTensor{}, RadTensor{}, RadTensor{},
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("q_len", 1), RAD_INT("head_dim", 2), RAD_INT("gqa", 1LL << 62),
                RAD_INT("block_size", 2), RAD_INT("causal", 1), RAD_INT("window", 0),
                RAD_STR("q_dtype", "f32"), RAD_STR("kv_dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = 8;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 2. attn_paged_anchor_window (rank-2 q): gqa * kv_heads * head_dim wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "attn_paged_anchor_window")) {
            RadTensor t[8] = {
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 2, 2, 4 }),
                make_t(ibuf.data(), RAD_I32, { 1, 1 }),
                make_t(ibuf.data(), RAD_I32, { 1 }),
                RadTensor{}, RadTensor{}, RadTensor{},
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("q_len", 1), RAD_INT("head_dim", 2), RAD_INT("gqa", 1LL << 62),
                RAD_INT("block_size", 2), RAD_INT("causal", 1), RAD_INT("window", 2),
                RAD_STR("q_dtype", "f32"), RAD_STR("kv_dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = 8;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 3. attn_paged_sink (rank-2 q): gqa * kv_heads * head_dim wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "attn_paged_sink")) {
            RadTensor t[9] = {
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 2, 2, 4 }),
                make_t(ibuf.data(), RAD_I32, { 1, 1 }),
                make_t(ibuf.data(), RAD_I32, { 1 }),
                RadTensor{}, RadTensor{}, RadTensor{},
                make_t(fbuf.data(), RAD_F32, { 2 }),
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("q_len", 1), RAD_INT("head_dim", 2), RAD_INT("gqa", 1LL << 62),
                RAD_INT("block_size", 2), RAD_INT("causal", 0), RAD_INT("window", 0),
                RAD_STR("q_dtype", "f32"), RAD_STR("kv_dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 9; a.p = p; a.n_p = 8;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 4. attn_paged_tree (rank-2 q and rank-3 q): gqa * kv_heads * head_dim wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "attn_paged_tree")) {
            for (const auto& qshape : std::initializer_list<std::initializer_list<int64_t>>{
                     { 1, 4 }, { 1, 1LL << 62, 4 } }) {
                RadTensor t[9] = {
                    make_t(fbuf.data(), RAD_F32, qshape),
                    make_t(fbuf.data(), RAD_F32, { 1, 2, 2, 4 }),
                    make_t(ibuf.data(), RAD_I32, { 1, 1 }),
                    make_t(ibuf.data(), RAD_I32, { 1 }),
                    make_t(ibuf.data(), RAD_I32, { 1, 1 }),
                    RadTensor{}, RadTensor{},
                    make_t(fbuf.data(), RAD_F32, { 1, 4 }),
                    make_t(fbuf.data(), RAD_F32, { 1, 4 }),
                };
                const RadParam p[] = {
                    RAD_INT("q_len", 1), RAD_INT("head_dim", 2), RAD_INT("gqa", 1LL << 62),
                    RAD_INT("block_size", 2), RAD_INT("causal", 1), RAD_INT("window", 0),
                    RAD_STR("q_dtype", "f32"), RAD_STR("kv_dtype", "f32"),
                };
                RadArgs a{}; a.t = t; a.n_t = 9; a.p = p; a.n_p = 8;
                CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
            }
        }

        /* 5. attn_dense: q_heads * head_dim wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "attn_dense")) {
            RadTensor t[5] = {
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62, 4 }),
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("head_dim", 4), RAD_INT("gqa", 1),
                RAD_INT("causal", 1), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 5;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 6. attn_cross: q_heads * head_dim / kv_heads * head_dim wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "attn_cross")) {
            RadTensor t[6] = {
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62, 4 }),
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("head_dim", 4), RAD_INT("gqa", 1),
                RAD_INT("causal", 0), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = 5;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 7. gdn_conv_prep: T * head_k wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "gdn_conv_prep")) {
            RadTensor t[16];
            for (int i = 0; i < 16; ++i) t[i] = make_t(fbuf.data(), RAD_F32, { 1, 1 });
            t[6] = make_t(cu_ovf.data(), RAD_I32, { 2 });
            t[11] = make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 1LL << 32 });
            t[12] = make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 1LL << 32 });
            t[13] = make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 2 });
            const RadParam p[] = {
                RAD_INT("M", 1LL << 32), RAD_INT("head_k", 1LL << 32), RAD_INT("head_v", 2),
                RAD_INT("chunk", 2), RAD_INT("conv_width", 2),
            };
            RadArgs a{}; a.t = t; a.n_t = 16; a.p = p; a.n_p = 5;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 8. gdn_conv_update: T * head_k wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "gdn_conv_update")) {
            RadTensor t[10];
            for (int i = 0; i < 10; ++i) t[i] = make_t(fbuf.data(), RAD_F32, { 1, 1 });
            t[4] = make_t(ibuf.data(), RAD_I32, { 1, 1 });
            t[5] = make_t(ibuf.data(), RAD_I32, { 1 });
            t[6] = make_t(cu_ovf.data(), RAD_I32, { 2 });
            t[7] = make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 1LL << 32 });
            t[8] = make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 1LL << 32 });
            t[9] = make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 2 });
            const RadParam p[] = {
                RAD_INT("q_len", 1LL << 32), RAD_INT("head_k", 1LL << 32), RAD_INT("head_v", 2),
                RAD_INT("conv_width", 3),
            };
            RadArgs a{}; a.t = t; a.n_t = 10; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 9. gdn_kkt_solve: T * head_k wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "gdn_kkt_solve")) {
            RadTensor t[5] = {
                make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 1LL << 32 }),
                make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1 }),
                make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1 }),
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 2 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1LL << 32), RAD_INT("head_k", 1LL << 32), RAD_INT("chunk", 2),
            };
            RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 3;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 10. gdn_chunk_scan: T * head_k wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "gdn_chunk_scan")) {
            RadTensor t[10];
            for (int i = 0; i < 10; ++i) t[i] = make_t(fbuf.data(), RAD_F32, { 1, 1 });
            t[0] = make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1, 1LL << 32 });
            t[7] = make_t(cu_ovf.data(), RAD_I32, { 2 });
            const RadParam p[] = {
                RAD_INT("M", 1LL << 32), RAD_INT("head_k", 1LL << 32), RAD_INT("head_v", 2),
                RAD_INT("chunk", 2),
            };
            RadArgs a{}; a.t = t; a.n_t = 10; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 11. gdn_recurrent_update: Hv * V wraps to 0 and anchor K * V overflows */
        if (const RadKernelInfo* k = plugin_kernel(so, "gdn_recurrent_update")) {
            RadTensor t[14];
            for (int i = 0; i < 14; ++i) t[i] = make_t(fbuf.data(), RAD_F32, { 1, 1 });
            t[7]  = make_t(fbuf.data(), RAD_F32, { 1, 1LL << 32, 1LL << 32, 2 });
            t[8]  = make_t(ibuf.data(), RAD_I32, { 1, 1 });
            t[9]  = make_t(ibuf.data(), RAD_I32, { 1 });
            t[10] = make_t(cu_ovf.data(), RAD_I32, { 2 });
            const RadParam p1[] = {
                RAD_INT("q_len", 1), RAD_INT("head_k", 2), RAD_INT("head_v", 1LL << 32),
            };
            RadArgs a1{}; a1.t = t; a1.n_t = 14; a1.p = p1; a1.n_p = 3;
            CHECK_EQ(k->launch(&a1, nullptr), RAD_E_SHAPE);

            t[7] = make_t(fbuf.data(), RAD_F32, { 2, 1, 1LL << 62, 2 });
            const RadParam p2[] = {
                RAD_INT("q_len", 1), RAD_INT("head_k", 2), RAD_INT("head_v", 1LL << 62),
                RAD_STR("state_form", "anchor"),
            };
            RadArgs a2{}; a2.t = t; a2.n_t = 14; a2.p = p2; a2.n_p = 4;
            CHECK_EQ(k->launch(&a2, nullptr), RAD_E_SHAPE);
        }

        /* 12. vsa_select: nh * hd wraps to 0 and F * Hp * Wp overflows */
        if (const RadKernelInfo* k = plugin_kernel(so, "vsa_select")) {
            std::vector<int32_t> geom(16, 2);
            geom[0] = 1LL << 30;
            RadTensor t[7] = {
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 32, 1LL << 32 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 32, 1LL << 32 }),
                RadTensor{},
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                make_t(geom.data(), RAD_I32, { 16 }),
                make_t(ibuf.data(), RAD_I32, { 1, 1, 1 }),
                RadTensor{},
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("head_dim", 1LL << 32), RAD_INT("tile_t", 2),
                RAD_INT("tile_h", 2), RAD_INT("tile_w", 2), RAD_INT("patch", 2),
                RAD_F64("sparsity", 0.5),
            };
            RadArgs a{}; a.t = t; a.n_t = 7; a.p = p; a.n_p = 7;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 13. attn_vsa: nh * hd wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "attn_vsa")) {
            std::vector<int32_t> geom(16, 2);
            RadTensor t[9] = {
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 32, 1LL << 32 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 32, 1LL << 32 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 32, 1LL << 32 }),
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                make_t(geom.data(), RAD_I32, { 16 }),
                make_t(ibuf.data(), RAD_I32, { 1, 1, 1 }),
                RadTensor{}, RadTensor{},
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 32, 1LL << 32 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("head_dim", 1LL << 32), RAD_INT("tile_t", 2),
                RAD_INT("tile_h", 2), RAD_INT("tile_w", 2), RAD_INT("patch", 2),
                RAD_F64("sparsity", 0.5),
            };
            RadArgs a{}; a.t = t; a.n_t = 9; a.p = p; a.n_p = 7;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 14. sam_attn: nh * hd wraps to 0 (W = 0 -> div-by-zero SIGFPE) */
        if (const RadKernelInfo* k = plugin_kernel(so, "sam_attn")) {
            RadTensor t[7] = {
                make_t(bfbuf.data(), RAD_BF16, { 1, 4 }),
                make_t(bfbuf.data(), RAD_BF16, { 1, 4 }),
                make_t(bfbuf.data(), RAD_BF16, { 1, 4 }),
                make_t(bfbuf.data(), RAD_BF16, { 1, 1 }),
                make_t(bfbuf.data(), RAD_BF16, { 1, 1 }),
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                make_t(bfbuf.data(), RAD_BF16, { 1, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("head_dim", 1LL << 32), RAD_INT("n_head", 1LL << 32),
                RAD_INT("grid_h", 1), RAD_INT("grid_w", 1), RAD_INT("window", 1),
                RAD_F64("scale", 1.0), RAD_STR("dtype", "bf16"),
            };
            RadArgs a{}; a.t = t; a.n_t = 7; a.p = p; a.n_p = 8;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* Sweep siblings: gdn_conv_recurrent_update, gdn_gated_rmsnorm, qsa_score, dflash_conv,
         * ssd_update, mla_project, engram_norm, engram_gate, conv2d, chan_split, lili_attn */
        if (const RadKernelInfo* k = plugin_kernel(so, "gdn_conv_recurrent_update")) {
            RadTensor t[16];
            for (int i = 0; i < 16; ++i) t[i] = make_t(fbuf.data(), RAD_F32, { 1, 1 });
            t[4] = make_t(ibuf.data(), RAD_I32, { 1, 1 });
            t[10] = make_t(ibuf.data(), RAD_I32, { 1, 1 });
            t[11] = make_t(ibuf.data(), RAD_I32, { 1 });
            t[12] = make_t(cu_ovf.data(), RAD_I32, { 2 });
            const RadParam p[] = {
                RAD_INT("q_len", 1), RAD_INT("head_k", 2), RAD_INT("head_v", 1LL << 32),
                RAD_INT("conv_width", 3),
            };
            RadArgs a{}; a.t = t; a.n_t = 16; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "gdn_gated_rmsnorm")) {
            RadTensor t[4] = {
                make_t(fbuf.data(), RAD_F32, { 1LL << 62, 2 }),
                make_t(fbuf.data(), RAD_F32, { 1LL << 62, 2 }),
                make_t(fbuf.data(), RAD_F32, { 2 }),
                make_t(fbuf.data(), RAD_F32, { 1LL << 62, 2 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1LL << 62), RAD_INT("channels", 2), RAD_F64("eps", 1e-6),
                RAD_STR("act", "silu"),
            };
            RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "qsa_score")) {
            RadTensor t[6] = {
                make_t(bfbuf.data(), RAD_BF16, { 1, 4 }),
                make_t(bfbuf.data(), RAD_BF16, { 1, 2 }),
                make_t(ibuf.data(), RAD_I32, { 1, 1 }),
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                make_t(ibuf.data(), RAD_I32, { 1 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("n", 2), RAD_INT("heads", 1LL << 62),
                RAD_INT("blocks", 1), RAD_INT("seqs", 1), RAD_STR("dtype", "bf16"),
            };
            RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = 6;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "dflash_conv")) {
            RadTensor t[4] = {
                make_t(bfbuf.data(), RAD_BF16, { 1, 4 }),
                make_t(bfbuf.data(), RAD_BF16, { 1, 2, 2 }),
                make_t(bfbuf.data(), RAD_BF16, { 2, 4 }),
                make_t(bfbuf2.data(), RAD_BF16, { 1, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("T", 1), RAD_INT("taps", 2), RAD_INT("group_size", 2),
                RAD_INT("NG", 1LL << 62), RAD_INT("block_size", 4), RAD_STR("dtype", "bf16"),
            };
            RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 6;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "ssd_update")) {
            RadTensor t[13];
            for (int i = 0; i < 13; ++i) t[i] = make_t(fbuf.data(), RAD_F32, { 1, 1 });
            t[8] = make_t(ibuf.data(), RAD_I32, { 1, 2 });
            t[9] = make_t(cu_ovf.data(), RAD_I32, { 2 });
            t[10] = RadTensor{};
            t[11] = RadTensor{};
            const RadParam p[] = {
                RAD_INT("heads", 1), RAD_INT("head_dim", 1LL << 62), RAD_INT("d_state", 2),
                RAD_INT("groups", 1), RAD_STR("mode", "prefill"), RAD_STR("state_form", "anchor"),
            };
            RadArgs a{}; a.t = t; a.n_t = 13; a.p = p; a.n_p = 6;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "mla_project")) {
            RadTensor t[3] = {
                make_t(bfbuf.data(), RAD_BF16, { 1, 1LL << 62, 2 }),
                make_t(bfbuf.data(), RAD_BF16, { 0, 4 }),
                make_t(bfbuf.data(), RAD_BF16, { 1, 1LL << 62, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("heads", 1LL << 62), RAD_INT("head_dim", 2), RAD_INT("latent_dim", 4),
                RAD_STR("mode", "absorb"),
            };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "engram_norm")) {
            RadTensor t[3] = {
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
                make_t(fbuf.data(), RAD_F32, { 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
            };
            const RadParam p[] = {
                RAD_INT("heads", 1LL << 62), RAD_INT("n", 2), RAD_F64("eps", 1e-6),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "engram_gate")) {
            RadTensor t[8];
            for (int i = 0; i < 8; ++i) t[i] = make_t(fbuf.data(), RAD_F32, { 1, 4 });
            const RadParam p[] = {
                RAD_INT("n", 1LL << 62), RAD_INT("hc", 2), RAD_F64("eps", 1e-6),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 8; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "conv2d")) {
            RadTensor t[5] = {
                make_t(fbuf.data(), RAD_F32, { 1, 2 }),
                make_t(fbuf.data(), RAD_F32, { 1LL << 62, 18 }),
                make_t(cu_ovf.data(), RAD_I32, { 2 }),
                RadTensor{},
                make_t(fbuf.data(), RAD_F32, { 1, 1LL << 62 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("width", 1), RAD_INT("cin", 2),
                RAD_INT("cout", 1LL << 62), RAD_INT("kh", 3), RAD_INT("kw", 3),
                RAD_INT("stride", 1), RAD_INT("pad", 1), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 9;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "chan_split")) {
            RadTensor t[3] = {
                make_t(fbuf.data(), RAD_F32, { 1, 4 }),
                make_t(fbuf.data(), RAD_F32, { 1, 2 }),
                make_t(fbuf.data(), RAD_F32, { 1, 2 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("n", 1LL << 62), RAD_INT("parts", 2),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        if (const RadKernelInfo* k = plugin_kernel(so, "lili_attn")) {
            RadTensor t[5];
            for (int i = 0; i < 5; ++i) t[i] = make_t(fbuf.data(), RAD_F32, { 1, 4 });
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("heads", 1LL << 62), RAD_INT("head_dim", 2),
                RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 15. vtile_crop: H * W wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "vtile_crop")) {
            int64_t geom[3] = { 1, 1LL << 32, 1LL << 32 };
            RadTensor t[3] = {
                make_t(fbuf.data(), RAD_F32, { 1, 3 }),
                make_t(geom, RAD_I64, { 3 }),
                make_t(fbuf.data(), RAD_F32, { 1, 3 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 1), RAD_INT("tile", 1LL << 32), RAD_INT("overlap", 0),
                RAD_INT("ratio", 1), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 5;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 16. mix_rows: rows * k wraps to 0 */
        if (const RadKernelInfo* k = plugin_kernel(so, "mix_rows")) {
            RadTensor t[3] = {
                make_t(fbuf.data(), RAD_F32, { 1, 1 }),
                make_t(fbuf.data(), RAD_F32, { 1LL << 62 }),
                make_t(fbuf.data(), RAD_F32, { 4, 1 }),
            };
            const RadParam p[] = {
                RAD_INT("n", 1), RAD_INT("k", 1LL << 62), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 3;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }

        /* 17. vtile_join: H * W wraps (H=8, W=(1LL<<61)+1) and huge W without hang/std::length_error */
        if (const RadKernelInfo* k = plugin_kernel(so, "vtile_join")) {
            int64_t geom_ovf[3] = { 1, 8, (1LL << 61) + 1 };
            RadTensor t[3] = {
                make_t(fbuf.data(), RAD_F32, { 8, 1 }),
                make_t(geom_ovf, RAD_I64, { 3 }),
                make_t(fbuf.data(), RAD_F32, { 8, 1 }),
            };
            const RadParam p[] = {
                RAD_INT("M", 8), RAD_INT("tile", 1LL << 61), RAD_INT("overlap", 0),
                RAD_INT("n", 1), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 5;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);

            int64_t geom_big[3] = { 1, 1, 1LL << 60 };
            t[0] = make_t(fbuf.data(), RAD_F32, { 1, 1 });
            t[1] = make_t(geom_big, RAD_I64, { 3 });
            t[2] = make_t(fbuf.data(), RAD_F32, { 1, 1 });
            const RadParam p2[] = {
                RAD_INT("M", 1), RAD_INT("tile", 1LL << 60), RAD_INT("overlap", 0),
                RAD_INT("n", 1), RAD_STR("dtype", "f32"),
            };
            RadArgs a2{}; a2.t = t; a2.n_t = 3; a2.p = p2; a2.n_p = 5;
            CHECK_EQ(k->launch(&a2, nullptr), RAD_E_SHAPE);

            t[0] = make_t(fbuf.data(), RAD_F32, { 1LL << 60, 1 });
            CHECK_EQ(k->launch(&a2, nullptr), RAD_E_SHAPE);
        }

        /* 18. vtile_stitch: Hp * Wp / cols / frames * tile * tile overflow */
        if (const RadKernelInfo* k = plugin_kernel(so, "vtile_stitch")) {
            std::vector<uint8_t> u8buf(128, 0);
            int64_t geom1[5] = { 1, 1LL << 32, 1LL << 32, 1, 0 };
            RadTensor t[4] = {
                make_t(fbuf.data(), RAD_F32, { 1, 3 }),
                make_t(geom1, RAD_I64, { 5 }),
                make_t(fbuf.data(), RAD_F32, { 1, 3 }),
                make_t(u8buf.data(), RAD_U8, { 1, 3 }),
            };
            const RadParam p1[] = {
                RAD_INT("tile", 1LL << 32), RAD_INT("overlap", 0), RAD_INT("scale", 1),
                RAD_INT("pt", 1), RAD_INT("skip", 0), RAD_INT("keep", 1),
                RAD_INT("blend", 0), RAD_INT("period", 1),
                RAD_STR("mean", "0 0 0"), RAD_STR("std", "1 1 1"), RAD_STR("dtype", "f32"),
            };
            RadArgs a1{}; a1.t = t; a1.n_t = 4; a1.p = p1; a1.n_p = 11;
            CHECK_EQ(k->launch(&a1, nullptr), RAD_E_SHAPE);

            int64_t geom2[5] = { 1, 1, 1, 1, 0 };
            t[1] = make_t(geom2, RAD_I64, { 5 });
            const RadParam p2[] = {
                RAD_INT("tile", 1), RAD_INT("overlap", 0), RAD_INT("scale", 1LL << 32),
                RAD_INT("pt", 1), RAD_INT("skip", 0), RAD_INT("keep", 1),
                RAD_INT("blend", 0), RAD_INT("period", 1),
                RAD_STR("mean", "0 0 0"), RAD_STR("std", "1 1 1"), RAD_STR("dtype", "f32"),
            };
            RadArgs a2{}; a2.t = t; a2.n_t = 4; a2.p = p2; a2.n_p = 11;
            CHECK_EQ(k->launch(&a2, nullptr), RAD_E_SHAPE);
        }

        /* 19. im2col_nhwc: kk = cin * k * k and Hv = Hin * up overflow */
        if (const RadKernelInfo* k = plugin_kernel(so, "im2col_nhwc")) {
            RadTensor t[2] = {
                make_t(fbuf.data(), RAD_F32, { 1, 1 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1 }),
            };
            const RadParam p1[] = {
                RAD_INT("cin", 1), RAD_INT("k", 1LL << 32), RAD_INT("stride", 1),
                RAD_INT("up", 1), RAD_STR("pad", "same"), RAD_STR("dtype", "f32"),
            };
            RadArgs a1{}; a1.t = t; a1.n_t = 2; a1.p = p1; a1.n_p = 6;
            CHECK_EQ(k->launch(&a1, nullptr), RAD_E_SHAPE);

            t[0] = make_t(fbuf.data(), RAD_F32, { 1LL << 32, 1 });
            const RadParam p2[] = {
                RAD_INT("cin", 1), RAD_INT("k", 1), RAD_INT("stride", 1),
                RAD_INT("up", 1LL << 32), RAD_STR("pad", "same"), RAD_STR("dtype", "f32"),
            };
            RadArgs a2{}; a2.t = t; a2.n_t = 2; a2.p = p2; a2.n_p = 6;
            CHECK_EQ(k->launch(&a2, nullptr), RAD_E_SHAPE);
        }

        /* 20. d2s_add & s2d_avg_add: 2 * H wraps */
        if (const RadKernelInfo* k = plugin_kernel(so, "d2s_add")) {
            RadTensor t[2] = {
                make_t(fbuf.data(), RAD_F32, { 1LL << 62, 1 }),
                make_t(fbuf.data(), RAD_F32, { 1, 1 }),
            };
            const RadParam p[] = {
                RAD_INT("cin", 1), RAD_INT("cout", 1), RAD_INT("ft", 1), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }
        if (const RadKernelInfo* k = plugin_kernel(so, "s2d_avg_add")) {
            RadTensor t[2] = {
                make_t(fbuf.data(), RAD_F32, { 1, 1 }),
                make_t(fbuf.data(), RAD_F32, { 1LL << 62, 1 }),
            };
            const RadParam p[] = {
                RAD_INT("cin", 1), RAD_INT("cout", 1), RAD_INT("ft", 1), RAD_STR("dtype", "f32"),
            };
            RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = 4;
            CHECK_EQ(k->launch(&a, nullptr), RAD_E_SHAPE);
        }
    }
}

RAD_TEST_MAIN()
