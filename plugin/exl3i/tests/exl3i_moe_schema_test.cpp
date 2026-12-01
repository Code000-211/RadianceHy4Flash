/* exl3i_moe_schema_test.cpp -- the moe_exl3_gate_up / moe_exl3_down / moe_exl3_up schemas exl3i declares
 * (common/exl3import/include/exl3i_moe_abi.h) and, when built with stock exl3/include/exl3_abi.h, slot-for-slot
 * parity against the stock moe_exl3_gate_up and moe_exl3_down schemas as the engine's loader compares them
 * (core/plugin/loader.cpp, schema_same). */
#include "exl3i_moe_abi.h"
#ifdef EXL3I_HAVE_STOCK_EXL3_ABI
#include "exl3_abi.h"   /* the stock: exl3/include/exl3_abi.h */
#endif

#include <cstdio>
#include <cstring>

static int fails = 0;

#ifdef EXL3I_HAVE_STOCK_EXL3_ABI
static void agree(const RadOpSchema& a, const RadOpSchema& b, const char* op) {
    if (a.n_params != b.n_params) {
        std::printf("FAIL %s: %d parameters vs %d\n", op, a.n_params, b.n_params);
        ++fails;
        return;
    }
    for (int i = 0; i < a.n_params; ++i) {
        const RadParamSpec& x = a.params[i], &y = b.params[i];
        if (std::strcmp(x.key, y.key) != 0 || x.type != y.type || x.required != y.required || x.role != y.role) {
            std::printf("FAIL %s: parameter %d is '%s' vs '%s' (type %d vs %d, required %d vs %d, role %d vs %d)\n", op,
                        i, x.key, y.key, x.type, y.type, x.required, y.required, x.role, y.role);
            ++fails;
        }
    }
    if (a.n_operands != b.n_operands) {
        std::printf("FAIL %s: %d operands vs %d\n", op, a.n_operands, b.n_operands);
        ++fails;
        return;
    }
    for (int i = 0; i < a.n_operands; ++i) {
        if (a.operands[i].role != b.operands[i].role || a.operands[i].optional != b.operands[i].optional) {
            std::printf("FAIL %s: operand %d ('%s' / '%s') has role %d vs %d, optional %d vs %d\n", op, i,
                        a.operands[i].name, b.operands[i].name, a.operands[i].role, b.operands[i].role,
                        a.operands[i].optional, b.operands[i].optional);
            ++fails;
        }
    }
}
#endif

int main() {
    if (exl3i_moe_schema_count() != 4) {
        std::printf("FAIL: exl3i declares %d moe ops, want 4\n", exl3i_moe_schema_count());
        return 1;
    }
    const RadOpSchema* g = exl3i_moe_schema_at(0), *d = exl3i_moe_schema_at(1), *u = exl3i_moe_schema_at(2),
                       *f = exl3i_moe_schema_at(3);
    if (!g || !d || !u || !f || std::strcmp(g->op, "moe_exl3_gate_up") != 0 ||
        std::strcmp(d->op, "moe_exl3_down") != 0 || std::strcmp(u->op, "moe_exl3_up") != 0 ||
        std::strcmp(f->op, EXL3I_OP_MOE_GUD) != 0) {
        std::printf("FAIL: unexpected op names\n");
        return 1;
    }
    if (g->n_params != 15 || g->n_operands != EXL3I_GU_N_OPD || std::strcmp(g->params[14].key, "glu") != 0) {
        std::printf("FAIL: gate_up slot 14 or operand count mismatch\n");
        ++fails;
    }
    if (d->n_params != 10 || d->n_operands != EXL3I_DN_N_OPD) {
        std::printf("FAIL: down param or operand count mismatch\n");
        ++fails;
    }
    if (u->n_params != 11 || u->n_operands != EXL3I_UP_N_OPD ||
        std::strcmp(u->params[10].key, "act") != 0 || u->params[10].type != RAD_P_STR ||
        u->params[10].required != RAD_REQUIRED) {
        std::printf("FAIL: moe_exl3_up schema slot 10 or operand count mismatch\n");
        ++fails;
    }
    for (int i = 0; i < 10; ++i) {
        if (std::strcmp(u->params[i].key, d->params[i].key) != 0 ||
            u->params[i].type != d->params[i].type ||
            u->params[i].required != d->params[i].required) {
            std::printf("FAIL: moe_exl3_up param %d differs from moe_exl3_down\n", i);
            ++fails;
        }
    }
    if (u->operands[EXL3I_UP_A].role != RAD_OPD_IN || u->operands[EXL3I_UP_A].optional != 0 ||
        u->operands[EXL3I_UP_DN_SUH].role != RAD_OPD_WTAB || u->operands[EXL3I_UP_DN_SUH].optional != 1 ||
        u->operands[EXL3I_UP_H].role != RAD_OPD_OUT || u->operands[EXL3I_UP_H].optional != 0) {
        std::printf("FAIL: moe_exl3_up operand role/optionality mismatch\n");
        ++fails;
    }
    const Exl3iMoePos* pu = exl3i_moe_positions(EXL3I_MOE_UP);
    if (!pu || pu->n_opd != EXL3I_UP_N_OPD ||
        pu->plane[0][EXL3I_MP_SUH1] != -1 || pu->plane[1][EXL3I_MP_SUH1] != -1 ||
        pu->plane[0][EXL3I_MP_RECORD] != EXL3I_UP_RECORD ||
        pu->plane[0][EXL3I_MP_DN_SUH] != EXL3I_UP_DN_SUH) {
        std::printf("FAIL: moe_exl3_up position table mismatch\n");
        ++fails;
    }
    if (f->n_params != 16 || f->n_operands != EXL3I_GUD_N_OPD ||
        std::strcmp(f->params[15].key, "dtype_dn") != 0 || f->params[15].type != RAD_P_STR ||
        f->params[15].required != RAD_OPTIONAL) {
        std::printf("FAIL: moe_exl3_gate_up_down slot 15 or operand count mismatch\n");
        ++fails;
    }
    for (int i = 0; i < 15; ++i) {
        if (std::strcmp(f->params[i].key, g->params[i].key) != 0 ||
            f->params[i].type != g->params[i].type ||
            f->params[i].required != g->params[i].required) {
            std::printf("FAIL: moe_exl3_gate_up_down param %d differs from moe_exl3_gate_up\n", i);
            ++fails;
        }
    }
    for (int i = 0; i < EXL3I_GUD_N_OPD; ++i) {
        const int want_role = (i == EXL3I_GUD_A || i == EXL3I_GUD_SORTED || i == EXL3I_GUD_OFFSET) ? RAD_OPD_IN :
                              (i == EXL3I_GUD_Y) ? RAD_OPD_OUT : RAD_OPD_WTAB;
        const int want_opt = (i >= EXL3I_GUD_GU_RECORD_ODD && i <= EXL3I_GUD_DN_SVH_ODD) ? 1 : 0;
        if (f->operands[i].role != want_role || f->operands[i].optional != want_opt) {
            std::printf("FAIL: moe_exl3_gate_up_down operand %d ('%s') role/optionality mismatch\n",
                        i, f->operands[i].name);
            ++fails;
        }
    }
    const Exl3iMoePos* pf = exl3i_moe_positions(EXL3I_MOE_GUD);
    if (!pf || pf->n_opd != EXL3I_GUD_N_OPD || pf->x != EXL3I_GUD_A || pf->sorted != EXL3I_GUD_SORTED ||
        pf->offset != EXL3I_GUD_OFFSET || pf->y != EXL3I_GUD_Y ||
        pf->plane[0][EXL3I_MP_DN_RECORD] != EXL3I_GUD_DN_RECORD ||
        pf->plane[0][EXL3I_MP_DN_SUH] != EXL3I_GUD_DN_SUH ||
        pf->plane[0][EXL3I_MP_DN_SVH] != EXL3I_GUD_DN_SVH ||
        pf->plane[1][EXL3I_MP_DN_RECORD] != EXL3I_GUD_DN_RECORD_ODD ||
        pf->plane[1][EXL3I_MP_DN_SUH] != EXL3I_GUD_DN_SUH_ODD ||
        pf->plane[1][EXL3I_MP_DN_SVH] != EXL3I_GUD_DN_SVH_ODD ||
        std::strcmp(exl3i_moe_role(EXL3I_MP_DN_RECORD), "record") != 0 ||
        std::strcmp(exl3i_moe_role(EXL3I_MP_DN_SUH), "suh") != 0 ||
        std::strcmp(exl3i_moe_role(EXL3I_MP_DN_SVH), "svh") != 0) {
        std::printf("FAIL: moe_exl3_gate_up_down position/role table mismatch\n");
        ++fails;
    }
#ifdef EXL3I_HAVE_STOCK_EXL3_ABI
    /* stock exl3_schema_at: s[0] = moe_exl3_gate_up, s[1] = moe_exl3_down */
    agree(*g, *exl3_schema_at(0), "moe_exl3_gate_up");
    agree(*d, *exl3_schema_at(1), "moe_exl3_down");
#endif
    std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
