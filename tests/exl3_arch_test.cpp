/* exl3_arch_test.cpp -- host unit tests for EXL3-V3 arch contracts:
 *   1. decl_exl3_weight_span with RAD_SHARD_COL (TP4 uneven spans, stacked suh.1, alignment refusals).
 *   2. MoeFP8 with gated expert_exl3i (M<=16 fused moe_exl3_gate_up_down: 56 WTABs, 18 operands,
 *      no b_xih, swiglu_limit, mixed-K).
 *   3. MoeFP8 fused GUD fallbacks (M>16, n_ff_exp > 2944, refused/undeclared op).
 *   4. MoeFP8 with ungated expert_exl3i (moe_exl3_up + moe_exl3_down + stacked-up refusal). */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include <arch/rad_arch.h>
#include <arch/exl3_dense_op.h>
#include <arch/rad_block_moe_fp8.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void test_decl_exl3_weight_span_col() {
    std::printf("[TEST] Checking decl_exl3_weight_span RAD_SHARD_COL spans and refusals...\n");
    RadEncoding enc_dn{}, enc_gu{};
    assert(exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 2688, 5376, &enc_dn) == RAD_OK);
    assert(exl3i_encoding_make(48, EXL3I_CB_MAD, 1, 256, 5376, &enc_gu) == RAD_OK);

    auto make_builder = [&]() {
        RadBuilder b{};
        b.encs.push_back({ "blk.0.ffn_down_shexp.weight", enc_dn });
        b.encs.push_back({ "blk.0.ffn_gate_up_shexp.weight", enc_gu });
        return b;
    };

    /* TP4 uneven 5376-col split: rank 0 [0, 1408), rank 2 [2816, 4096) */
    {
        RadBuilder b = make_builder();
        rad::exl3::Exl3DenseWeight w{};
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1408, 5376) == RAD_OK);
        assert(w.is_exl3i && !w.w_suh1);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rs = b.weights[w.w_suh - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        assert(rc.span_set && rc.span_lo == 0 && rc.span_hi == exl3i_row_words(1408, 64));
        assert(rc.d.shard == RAD_SHARD_COL && rc.d.shape[0] == 2688 / 16 && rc.d.shape[1] == exl3i_row_words(1408, 64));
        assert(rs.span_set && rs.span_lo == 0 && rs.span_hi == 1408 && rs.d.shard == RAD_SHARD_COL);
        assert(!rv.span_set && rv.d.shard == RAD_SHARD_NONE && rv.d.shape[0] == 2688);
    }
    {
        RadBuilder b = make_builder();
        rad::exl3::Exl3DenseWeight w{};
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1280,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 2816, 4096, 5376) == RAD_OK);
        const RecWeight& rc = b.weights[w.w_codes - 1];
        const RecWeight& rs = b.weights[w.w_suh - 1];
        const RecWeight& rv = b.weights[w.w_svh - 1];
        assert(rc.span_set && rc.span_lo == exl3i_row_words(2816, 64) && rc.span_hi == exl3i_row_words(4096, 64));
        assert(rs.span_set && rs.span_lo == 2816 && rs.span_hi == 4096);
        assert(!rv.span_set);
    }
    {   /* stacked weight: suh.1 gets the same column span */
        RadBuilder b = make_builder();
        rad::exl3::Exl3DenseWeight w{};
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_gate_up_shexp.weight", 256, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 1408, 2816, 5376) == RAD_OK);
        assert(w.w_suh1 != 0);
        const RecWeight& rs1 = b.weights[w.w_suh1 - 1];
        assert(rs1.span_set && rs1.span_lo == 1408 && rs1.span_hi == 2816 && rs1.d.shard == RAD_SHARD_COL);
    }
    {   /* refusals: unaligned lo, unaligned width, n_parts > 0, span != cols */
        RadBuilder b = make_builder();
        rad::exl3::Exl3DenseWeight w{};
        const int64_t parts[2] = { 128, 128 };
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 64, 1472, 5376) == RAD_E_SHAPE);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1344,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1344, 5376) == RAD_E_SHAPE);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1408,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 2, parts,
                                                &w, 4, 0, 1408, 5376) == RAD_E_INVAL);
        assert(rad::exl3::decl_exl3_weight_span(&b, "blk.0.ffn_down_shexp.weight", 2688, 1280,
                                                RAD_SHARD_COL, rad::arch::grp_layer(0), 0, nullptr,
                                                &w, 4, 0, 1408, 5376) == RAD_E_INVAL);
    }
    std::printf("  -> OK\n");
}

struct MoeGatedEnv {
    RadBuilder b{};
    rad::arch::Names nm;
    rad::arch::Geom g{};
    rad::arch::MoeFP8::Src src{};
    rad::arch::MoeFP8::Wire w{};
    rad::arch::MoeFP8 moe{};
};

static void init_gated_exl3i(MoeGatedEnv& env, int m_gu, int m_dn, int64_t rows, int64_t n_ff_exp,
                             double swiglu_limit, bool sigmoid_router = true, bool router_fuse = false,
                             bool with_inv = false, bool persist_inputs = false,
                             const char* refuse_op = nullptr, const char* undecl_op = nullptr,
                             int64_t max_tok = 0) {
    using rad::arch::MoeFP8;
    if (refuse_op) env.b.refuse.insert(refuse_op);
    if (undecl_op) env.b.undeclared.insert(undecl_op);

    const int64_t D = 1024;
    RadEncoding enc_gu{}, enc_dn{};
    assert(exl3i_encoding_make(m_gu, EXL3I_CB_MAD, 1, 2 * n_ff_exp, D, &enc_gu) == RAD_OK);
    assert(exl3i_encoding_make(m_dn, EXL3I_CB_MAD, 0, D, n_ff_exp, &enc_dn) == RAD_OK);
    for (int e = 0; e < 8; ++e) {
        const std::string gu_name = "blk.0.ffn_gate_up_exps." + std::to_string(e) + ".weight";
        const std::string dn_name = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
        env.b.encs.push_back({ gu_name, enc_gu });
        env.b.encs.push_back({ dn_name, enc_dn });
        env.b.shapes[gu_name] = { 2 * n_ff_exp, D };
        env.b.shapes[dn_name] = { D, n_ff_exp };
    }

    env.g.n_embd = D;
    env.g.max_tok = max_tok > 0 ? max_tok : rows;
    env.g.dtype = "bf16";
    env.g.w_bf16 = true;
    env.src.cfg.n_expert = 8;
    env.src.cfg.n_expert_all = 8;
    env.src.cfg.top_k = 4;
    env.src.cfg.n_ff_exp = n_ff_exp;
    env.src.cfg.sigmoid_router = sigmoid_router ? 1 : 0;
    env.src.cfg.router_fuse = router_fuse ? 1 : 0;
    env.src.cfg.router_k = sigmoid_router ? 2048 : 0;
    env.src.cfg.swiglu_limit = swiglu_limit;
    env.src.cfg.no_reduce = 1;
    env.src.cfg.rows = rows;
    env.src.norm = nullptr;
    env.src.shared = nullptr;
    env.src.router = "blk.0.ffn_gate_inp.weight";
    env.src.router_bias = sigmoid_router ? "blk.0.exp_probs_b.bias" : nullptr;
    env.src.experts = "blk.0.experts";

    assert(MoeFP8::probe(&env.b, env.nm, 0, env.src, &env.src.cfg) == RAD_OK);
    assert(env.src.cfg.expert_exl3i == 1);

    const uint32_t in_kind = persist_inputs ? (uint32_t)RAD_BUF_PERSIST : (uint32_t)RAD_BUF_TRANSIENT;
    env.w.x = rad::arch::decl_b(&env.b, "x", RAD_BF16, { env.g.max_tok, env.g.n_embd }, in_kind);
    env.w.h.x = rad::arch::decl_b(&env.b, "hx", RAD_BF16, { env.g.max_tok, env.g.n_embd }, in_kind);
    if (sigmoid_router)
        env.w.route = rad::arch::decl_b(&env.b, "route", RAD_BF16, { env.g.max_tok, env.src.cfg.router_k }, in_kind);
    env.w.logits = rad::arch::decl_b(&env.b, "logits", RAD_BF16, { env.g.max_tok, env.src.cfg.n_expert_all });
    env.w.ids = rad::arch::decl_b(&env.b, "ids", RAD_I32, { env.g.max_tok, env.src.cfg.top_k });
    env.w.ew = rad::arch::decl_b(&env.b, "ew", RAD_F32, { env.g.max_tok, env.src.cfg.top_k });
    env.w.eoff = rad::arch::decl_b(&env.b, "eoff", RAD_I32, { env.src.cfg.n_expert + 1 });
    env.w.ecnt = rad::arch::decl_b(&env.b, "ecnt", RAD_I32, { env.src.cfg.n_expert });
    env.w.sorted = rad::arch::decl_b(&env.b, "sorted", RAD_I32, { env.src.cfg.rows * env.src.cfg.top_k });
    if (with_inv)
        env.w.inv = rad::arch::decl_b(&env.b, "inv", RAD_I32, { env.src.cfg.rows * env.src.cfg.top_k });
    env.w.edn = rad::arch::decl_b(&env.b, "edn", RAD_BF16, { env.src.cfg.rows * env.src.cfg.top_k, env.g.n_embd });

    assert(env.moe.declare(&env.b, env.nm, env.g, 0, env.w, env.src, false, false) == RAD_OK);
}

static bool has_buf(const RadBuilder& b, const std::string& name) {
    for (const auto& buf : b.bufs)
        if (buf.name == name) return true;
    return false;
}

static int find_issue_idx(const RadBuilder& b, const RadCtx& c, const std::string& op_name, int nth = 0) {
    for (int i = 0; i < (int)c.issues.size(); ++i) {
        const RecOp* d = b.op_of(c.issues[(size_t)i].op);
        if (d && d->op == op_name && nth-- == 0) return i;
    }
    return -1;
}

static int count_op_issues(const RadBuilder& b, const RadCtx& c, const std::string& op_name) {
    int n = 0;
    for (const auto& is : c.issues) {
        const RecOp* d = b.op_of(is.op);
        if (d && d->op == op_name) ++n;
    }
    return n;
}

static void run_moe_step(const rad::arch::MoeFP8& moe, RadCtx* c, int64_t n_tok) {
    std::vector<int32_t> toks((size_t)n_tok, 0);
    int32_t out[1] = {0};
    int32_t cu[3] = {0, (int32_t)n_tok, (int32_t)n_tok};
    RadBatch batch{};
    batch.n_tok = n_tok; batch.n_seq = 1; batch.n_out = 1;
    batch.token_ids = toks.data(); batch.out_ids = out; batch.cu_seqlens = cu;
    moe.step(c, &batch);
}

static void test_moe_exl3i_gated() {
    std::printf("[TEST] Checking MoeFP8 gated SwiGLU decode (fused moe_exl3_gate_up_down)...\n");
    MoeGatedEnv env;
    init_gated_exl3i(env, 48, 64, 16, 256, 7.0);
    const RadBuilder& b = env.b;

    /* Decode-only c.rows <= 16 skips b_xih, op_gu, op_dn and declares only op_gud. */
    assert(!has_buf(b, "blk.0.moe_exl3i_h"));
    assert(env.moe.b_xih == 0);
    assert(env.moe.op_gud != 0 && env.moe.op_gu == 0 && env.moe.op_dn == 0);
    const RecOp* gud_op = find_op(b, EXL3I_OP_MOE_GUD);
    assert(gud_op && gud_op->resolved);
    assert(!find_op(b, EXL3I_OP_MOE_GU));
    assert(!find_op(b, EXL3I_OP_MOE_DN));

    /* 14 WTABs * 4 experts = 56 weights: even (gu[0..3], dn[0..2]) then odd (gu[0..3], dn[0..2]). */
    assert((int)gud_op->w.size() == 14 * 4);
    const char* const roles[7] = { "record", "suh", "suh.1", "svh", "record", "suh", "svh" };
    for (int q = 0; q < 2; ++q) {
        for (int t = 0; t < 7; ++t) {
            for (int i = 0; i < 4; ++i) {
                const rad_weight wh = gud_op->w[(size_t)((q * 7 + t) * 4 + i)];
                const RecWeight& rw = b.weights[wh - 1];
                const int exp_id = 2 * i + q;
                const std::string exp_prefix =
                    t < 4 ? "blk.0.ffn_gate_up_exps." + std::to_string(exp_id) + ".weight." + roles[t]
                          : "blk.0.ffn_down_exps." + std::to_string(exp_id) + ".weight." + roles[t];
                assert(rw.name == exp_prefix);
            }
        }
    }

    /* Parameters: p_gud[16]. */
    auto has_int = [&](const char* k, int64_t v) {
        for (const auto& pr : gud_op->p)
            if (pr.key == k && pr.kind == RAD_P_INT && pr.ival == v) return true;
        return false;
    };
    auto has_str = [&](const char* k, const char* v) {
        for (const auto& pr : gud_op->p)
            if (pr.key == k && pr.kind == RAD_P_STR && pr.sval == v) return true;
        return false;
    };
    bool saw_M = false, saw_limit = false;
    for (const auto& pr : gud_op->p) {
        if (pr.key == "M" && pr.kind == RAD_P_RANGE && pr.ival == 1 && pr.ihi == 16) saw_M = true;
        if (pr.key == "limit" && pr.kind == RAD_P_F64 && pr.dval == 7.0) saw_limit = true;
    }
    assert(saw_M && saw_limit);
    assert(has_int("N", 512) && has_int("K", 1024) && has_int("n_expert", 8) && has_int("top_k", 4));
    assert(has_int("N_odd", 512) && has_int("K_odd", 1024) && has_int("h_rot", 1) && has_int("a_rot", 0));
    assert(has_str("dtype", "3") && has_str("codebook", "mad") && has_str("dtype_dn", "4"));

    /* IO declarations: reads {hx, sorted, eoff}, writes {edn}. */
    assert(gud_op->reads.size() == 3 && gud_op->reads[0] == env.w.h.x &&
           gud_op->reads[1] == env.w.sorted && gud_op->reads[2] == env.w.eoff);
    assert(gud_op->writes.size() == 1 && gud_op->writes[0] == env.w.edn);

    /* Verify both M = 1 and M = 16 decode steps. */
    const Exl3iMoePos& pos = *exl3i_moe_positions(EXL3I_MOE_GUD);
    for (int64_t M : { int64_t(1), int64_t(16) }) {
        RadCtx c{};
        run_moe_step(env.moe, &c, M);
        assert(count_op_issues(b, c, EXL3I_OP_MOE_GUD) == 1);
        assert(count_op_issues(b, c, EXL3I_OP_MOE_GU) == 0);
        assert(count_op_issues(b, c, EXL3I_OP_MOE_DN) == 0);

        const int idx_scatter = find_issue_idx(b, c, "moe_scatter");
        const int idx_gud = find_issue_idx(b, c, EXL3I_OP_MOE_GUD);
        const int idx_gather = find_issue_idx(b, c, "moe_gather");
        assert(idx_scatter >= 0 && idx_gud > idx_scatter && idx_gather > idx_gud);

        const RecIssue& is = c.issues[(size_t)idx_gud];
        assert(is.n == M);
        assert((int)is.opd.size() == EXL3I_GUD_N_OPD);
        assert(is.opd[(size_t)pos.x].kind == RAD_OPK_BUF && is.opd[(size_t)pos.x].handle == env.w.h.x &&
               is.opd[(size_t)pos.x].rows == M);
        assert(is.opd[(size_t)pos.sorted].kind == RAD_OPK_BUF && is.opd[(size_t)pos.sorted].handle == env.w.sorted &&
               is.opd[(size_t)pos.sorted].rows == M * 4);
        assert(is.opd[(size_t)pos.offset].kind == RAD_OPK_BUF && is.opd[(size_t)pos.offset].handle == env.w.eoff &&
               is.opd[(size_t)pos.offset].rows == 9);
        assert(is.opd[(size_t)pos.y].kind == RAD_OPK_BUF && is.opd[(size_t)pos.y].handle == env.w.edn &&
               is.opd[(size_t)pos.y].rows == M * 4);

        const rad_weight expected_first[7] = {
            env.moe.xi_gu[0][0], env.moe.xi_gu[1][0], env.moe.xi_gu[2][0], env.moe.xi_gu[3][0],
            env.moe.xi_dn[1][0], env.moe.xi_dn[0][0], env.moe.xi_dn[2][0]
        };
        const rad_weight expected_odd[7] = {
            env.moe.xi_gu[0][4], env.moe.xi_gu[1][4], env.moe.xi_gu[2][4], env.moe.xi_gu[3][4],
            env.moe.xi_dn[1][4], env.moe.xi_dn[0][4], env.moe.xi_dn[2][4]
        };
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            const RadOperand& ev = is.opd[(size_t)pos.plane[0][p]];
            const RadOperand& od = is.opd[(size_t)pos.plane[1][p]];
            assert(ev.kind == RAD_OPK_WTAB && ev.handle == expected_first[p] && ev.rows == 4);
            assert(od.kind == RAD_OPK_WTAB && od.handle == expected_odd[p] && od.rows == 4);
        }
    }
    std::printf("  -> OK\n");
}

static void test_moe_exl3i_gud_fallback() {
    std::printf("[TEST] Checking MoeFP8 GUD fallbacks (M>16, F>2944, refused/undeclared)...\n");
    {   /* c.rows = 32: op_gud declared for M<=16, op_gu+op_dn+b_xih declared for M<=32; dynamic dispatch */
        MoeGatedEnv env;
        init_gated_exl3i(env, 48, 64, 32, 256, 4.0);
        assert(has_buf(env.b, "blk.0.moe_exl3i_h"));
        assert(env.moe.b_xih != 0 && env.moe.op_gud != 0 && env.moe.op_gu != 0 && env.moe.op_dn != 0);

        const RecOp* gud_op = find_op(env.b, EXL3I_OP_MOE_GUD);
        const RecOp* gu_op = find_op(env.b, EXL3I_OP_MOE_GU);
        const RecOp* dn_op = find_op(env.b, EXL3I_OP_MOE_DN);
        assert(gud_op && gu_op && dn_op);
        assert(gud_op->p[0].key == "M" && gud_op->p[0].ihi == 16);
        assert(gu_op->p[0].key == "M" && gu_op->p[0].ihi == 32);
        assert(dn_op->p[0].key == "M" && dn_op->p[0].ihi == 32);

        RadCtx c16{};
        run_moe_step(env.moe, &c16, 16);
        assert(count_op_issues(env.b, c16, EXL3I_OP_MOE_GUD) == 1);
        assert(count_op_issues(env.b, c16, EXL3I_OP_MOE_GU) == 0);
        assert(count_op_issues(env.b, c16, EXL3I_OP_MOE_DN) == 0);

        for (int64_t M : { int64_t(17), int64_t(32) }) {
            RadCtx c{};
            run_moe_step(env.moe, &c, M);
            assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GUD) == 0);
            assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GU) == 1);
            assert(count_op_issues(env.b, c, EXL3I_OP_MOE_DN) == 1);
        }
    }
    {   /* n_ff_exp = 3072 > EXL3I_MOE_FUSED_MAX_W (2944): skips op_gud, uses b_xih + op_gu + op_dn */
        MoeGatedEnv env;
        init_gated_exl3i(env, 64, 64, 16, 3072, 0.0);
        assert(env.moe.op_gud == 0 && env.moe.b_xih != 0 && env.moe.op_gu != 0 && env.moe.op_dn != 0);
        assert(!find_op(env.b, EXL3I_OP_MOE_GUD));
        assert(find_op(env.b, EXL3I_OP_MOE_GU) && find_op(env.b, EXL3I_OP_MOE_DN));

        RadCtx c{};
        run_moe_step(env.moe, &c, 4);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GUD) == 0);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GU) == 1);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_DN) == 1);
    }
    {   /* EXL3I_OP_MOE_GUD refused by plugin: optional_op marks dropped, falls back cleanly */
        MoeGatedEnv env;
        init_gated_exl3i(env, 64, 64, 16, 256, 4.0, true, false, false, false, EXL3I_OP_MOE_GUD, nullptr);
        assert(env.moe.op_gud == 0 && env.moe.b_xih != 0 && env.moe.op_gu != 0 && env.moe.op_dn != 0);
        const RecOp* gud_op = find_op(env.b, EXL3I_OP_MOE_GUD);
        assert(gud_op && !gud_op->resolved && gud_op->dropped);

        RadCtx c{};
        run_moe_step(env.moe, &c, 4);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GUD) == 0);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GU) == 1);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_DN) == 1);
    }
    {   /* EXL3I_OP_MOE_GUD undeclared: falls back cleanly without declaring op_gud */
        MoeGatedEnv env;
        init_gated_exl3i(env, 64, 64, 16, 256, 4.0, true, false, false, false, nullptr, EXL3I_OP_MOE_GUD);
        assert(env.moe.op_gud == 0 && env.moe.b_xih != 0 && env.moe.op_gu != 0 && env.moe.op_dn != 0);
        assert(!find_op(env.b, EXL3I_OP_MOE_GUD));

        RadCtx c{};
        run_moe_step(env.moe, &c, 4);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GU) == 1);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_DN) == 1);
    }
    std::printf("  -> OK\n");
}

static void test_moe_exl3i_gud_mixed_k_and_limit() {
    std::printf("[TEST] Checking MoeFP8 GUD mixed-K (R_gu != R_dn) and swiglu_limit...\n");
    {   /* Mixed-K: gu = 3.5 (m=56), dn = 4 (m=64), limit = 4.0 */
        MoeGatedEnv env;
        init_gated_exl3i(env, 56, 64, 16, 256, 4.0);
        assert(env.moe.op_gud != 0 && env.moe.op_gu == 0 && env.moe.op_dn == 0);
        const RecOp* gud_op = find_op(env.b, EXL3I_OP_MOE_GUD);
        assert(gud_op);
        std::string dtype, dtype_dn;
        double limit = -1.0;
        for (const auto& pr : gud_op->p) {
            if (pr.key == "dtype") dtype = pr.sval;
            if (pr.key == "dtype_dn") dtype_dn = pr.sval;
            if (pr.key == "limit") limit = pr.dval;
        }
        assert(dtype == "3.5" && dtype_dn == "4" && limit == 4.0);

        RadCtx c{};
        run_moe_step(env.moe, &c, 8);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GUD) == 1);
    }
    {   /* Mixed-K: gu = 4 (m=64), dn = 4.5 (m=72), limit = 0.0 (limit param omitted) */
        MoeGatedEnv env;
        init_gated_exl3i(env, 64, 72, 16, 256, 0.0);
        assert(env.moe.op_gud != 0);
        const RecOp* gud_op = find_op(env.b, EXL3I_OP_MOE_GUD);
        assert(gud_op);
        std::string dtype, dtype_dn;
        bool saw_limit = false;
        for (const auto& pr : gud_op->p) {
            if (pr.key == "dtype") dtype = pr.sval;
            if (pr.key == "dtype_dn") dtype_dn = pr.sval;
            if (pr.key == "limit") saw_limit = true;
        }
        assert(dtype == "4" && dtype_dn == "4.5" && !saw_limit);

        RadCtx c{};
        run_moe_step(env.moe, &c, 4);
        assert(count_op_issues(env.b, c, EXL3I_OP_MOE_GUD) == 1);
    }
    std::printf("  -> OK\n");
}

static void test_moe_exl3i_ungated() {
    std::printf("[TEST] Checking MoeFP8 ungated relu2 (moe_exl3_up + moe_exl3_down)...\n");
    using rad::arch::Geom;
    using rad::arch::MoeFP8;
    using rad::arch::Names;

    auto setup_builder = [](int up_stacked) {
        RadBuilder b{};
        RadEncoding enc_up{}, enc_dn{};
        assert(exl3i_encoding_make(64, EXL3I_CB_MAD, up_stacked, 256, 1024, &enc_up) == RAD_OK);
        assert(exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 1024, 256, &enc_dn) == RAD_OK);
        for (int e = 0; e < 8; ++e) {
            const std::string up_name = "blk.0.ffn_up_exps." + std::to_string(e) + ".weight";
            const std::string dn_name = "blk.0.ffn_down_exps." + std::to_string(e) + ".weight";
            b.encs.push_back({ up_name, enc_up });
            b.encs.push_back({ dn_name, enc_dn });
            b.shapes[up_name] = { 256, 1024 };
            b.shapes[dn_name] = { 1024, 256 };
        }
        return b;
    };

    auto make_geom_and_src = [](Geom* g, MoeFP8::Src* src) {
        *g = Geom{};
        g->n_embd = 1024;
        g->max_tok = 16;
        g->dtype = "bf16";
        g->w_bf16 = false;   /* verify ext_in allows act_bf16() even when w_bf16 is false */
        *src = MoeFP8::Src{};
        src->cfg.n_expert = 8;
        src->cfg.n_expert_all = 8;
        src->cfg.top_k = 4;
        src->cfg.n_ff_exp = 256;
        src->cfg.ungated = 1;
        src->cfg.sigmoid_router = 1;
        src->cfg.router_k = 2688;
        src->cfg.no_reduce = 1;
        src->cfg.rows = 16;
        src->norm = nullptr;
        src->shared = nullptr;
        src->router = "blk.0.ffn_gate_inp.weight";
        src->router_bias = "blk.0.exp_probs_b.bias";
        src->experts = "blk.0.experts";
    };

    auto make_wire = [](RadBuilder* b, const Geom& g, const MoeFP8::Config& c) {
        MoeFP8::Wire w{};
        w.x = rad::arch::decl_b(b, "x", RAD_BF16, { g.max_tok, g.n_embd });
        w.h.x = rad::arch::decl_b(b, "hx", RAD_BF16, { g.max_tok, g.n_embd });
        w.route = rad::arch::decl_b(b, "route", RAD_BF16, { g.max_tok, c.router_k });
        w.logits = rad::arch::decl_b(b, "logits", RAD_BF16, { g.max_tok, c.n_expert_all });
        w.ids = rad::arch::decl_b(b, "ids", RAD_I32, { g.max_tok, c.top_k });
        w.ew = rad::arch::decl_b(b, "ew", RAD_F32, { g.max_tok, c.top_k });
        w.eoff = rad::arch::decl_b(b, "eoff", RAD_I32, { c.n_expert + 1 });
        w.ecnt = rad::arch::decl_b(b, "ecnt", RAD_I32, { c.n_expert });
        w.sorted = rad::arch::decl_b(b, "sorted", RAD_I32, { c.rows * c.top_k });
        w.edn = rad::arch::decl_b(b, "edn", RAD_BF16, { c.rows * c.top_k, g.n_embd });
        return w;
    };

    {   /* valid ungated exl3i probe + declare + step */
        RadBuilder b = setup_builder(0);
        Names nm;
        Geom g{};
        MoeFP8::Src src{};
        make_geom_and_src(&g, &src);
        assert(MoeFP8::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        assert(src.cfg.expert_exl3i == 1);
        bool saw_up_map = false;
        for (const auto& mp : b.maps)
            if (mp.declared == "blk.0.ffn_up_exps.0.weight") saw_up_map = true;
        assert(saw_up_map);
        MoeFP8::Wire w = make_wire(&b, g, src.cfg);
        MoeFP8 moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_OK);

        const RecOp *up_op = nullptr, *dn_op = nullptr;
        for (const auto& op : b.ops) {
            if (op.op == EXL3I_OP_MOE_UP) up_op = &op;
            if (op.op == EXL3I_OP_MOE_DN) dn_op = &op;
            assert(op.op != EXL3I_OP_MOE_GU);
            assert(op.op != EXL3I_OP_MOE_GUD);
        }
        assert(up_op && dn_op);
        assert((int)up_op->w.size() == 4 * 8);
        assert((int)dn_op->w.size() == 3 * 8);
        bool saw_act = false, saw_N = false, saw_K = false, saw_hrot = false;
        for (const auto& pr : up_op->p) {
            if (pr.key == "act" && pr.sval == "relu2") saw_act = true;
            if (pr.key == "N" && pr.ival == 256) saw_N = true;
            if (pr.key == "K" && pr.ival == 1024) saw_K = true;
            if (pr.key == "h_rot" && pr.ival == 1) saw_hrot = true;
        }
        assert(saw_act && saw_N && saw_K && saw_hrot);

        RadCtx c{};
        int32_t toks[4] = {0}, out[1] = {0}, cu[3] = {0, 4, 4};
        RadBatch batch{};
        batch.n_tok = 4; batch.n_seq = 1; batch.n_out = 1;
        batch.token_ids = toks; batch.out_ids = out; batch.cu_seqlens = cu;
        moe.step(&c, &batch);
        bool issued_up = false, issued_dn = false;
        for (const auto& is : c.issues) {
            const RecOp* d = b.op_of(is.op);
            if (!d) continue;
            if (d->op == EXL3I_OP_MOE_UP) issued_up = true;
            if (d->op == EXL3I_OP_MOE_DN) issued_dn = true;
        }
        assert(issued_up && issued_dn);
    }
    {   /* stacked up weight refused */
        RadBuilder b = setup_builder(1);
        Names nm;
        Geom g{};
        MoeFP8::Src src{};
        make_geom_and_src(&g, &src);
        assert(MoeFP8::probe(&b, nm, 0, src, &src.cfg) == RAD_OK);
        MoeFP8::Wire w = make_wire(&b, g, src.cfg);
        MoeFP8 moe{};
        assert(moe.declare(&b, nm, g, 0, w, src, false, false) == RAD_E_DTYPE);
    }
    std::printf("  -> OK\n");
}

int main() {
    test_decl_exl3_weight_span_col();
    test_moe_exl3i_gated();
    test_moe_exl3i_gud_fallback();
    test_moe_exl3i_gud_mixed_k_and_limit();
    test_moe_exl3i_ungated();
    std::printf("PASS\n");
    return 0;
}
