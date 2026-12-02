/* moe.c -- the host side of exl3i's routed-expert rows (moe_exl3_gate_up / moe_exl3_down, include/exl3i_moe_abi.h): the
 * operand checks, the argument block, the scratch (the unit table, then the rotated rows) and the tables' layout hooks.
 *
 * After radiance-exl3's kernels/exl3r4d/launch.c + layout.c (Dylan Johnston, Apache-2.0; its two-dispatch path: a prep
 * kernel and the GEMM, no counters), on exl3i's record.
 *
 * THE STORED TABLES. An expert's planes are stored exactly as exl3i_dense stores a trunk weight's (nt.c): the record's
 * tiles k-major (dtype EXL3I_DT_TILES, tag "exl3i.tiles.kmajor"), the scale vectors copied 256-B aligned. A table is the
 * engine's pointer table (stride[0] == 0: one device pointer an expert) or the stacked form a tool passes.
 *
 * THE SCRATCH: [the unit table, exl3i_moe_unit_bytes][the rotated rows f16 [T][2 K] (gate_up) or [T][K] (down, h_rot 0)].
 * Sized at the declared M (T = M top_k rows); a launch's T is its output's rows. */
#include "exl3i_moe.h"
#include "exl3i_moe_dev.h"
#include "rad_types.h"
#include "rad_w2.h"

#include <stdlib.h>
#include <string.h>

/* EXL3I_MOE_FORM=decode|prefill (tests, benches): force a form whatever the pass's tokens (default: exl3i_moe_rw_for) */
static int form_rw(int64_t T, int64_t top_k, int gate_up) {
    const char* f = getenv("EXL3I_MOE_FORM");
    if (f && !strcmp(f, "decode")) return 16;
    if (f && !strcmp(f, "prefill")) return 16 * (gate_up ? EXL3I_MOE_GU_MT : EXL3I_MOE_MT);
    return exl3i_moe_rw_for(T, top_k, gate_up);
}

static int64_t region_bytes(const Exl3iMoeGeom* g, int64_t T) {
    if (g->op == EXL3I_MOE_DOWN && g->h_rot) return 0;
    return (T * (g->op == EXL3I_MOE_GATE_UP || g->op == EXL3I_MOE_GUD ? 2 : 1) * g->K * 2 + 255) / 256 * 256;
}
static int64_t scratch_bytes(const Exl3iMoeGeom* g, int64_t T) {
    if (g->op == EXL3I_MOE_GUD) {
        const int rw = exl3i_moe_fused_rw(g->N / 2);
        return exl3i_moe_unit_bytes(T, g->n_expert, rw) + region_bytes(g, T);
    }
    /* either form's unit table (the form is the launch's: its T) */
    const int pre_mt = g->op == EXL3I_MOE_GATE_UP ? EXL3I_MOE_GU_MT : EXL3I_MOE_MT;
    const int64_t u16 = exl3i_moe_unit_bytes(T, g->n_expert, 16);
    const int64_t upre = exl3i_moe_unit_bytes(T, g->n_expert, 16 * pre_mt);
    return (u16 > upre ? u16 : upre) + region_bytes(g, T);
}
static int64_t op_scratch(const RadArgs* a, int op) {
    Exl3iMoeGeom g;
    if (exl3i_moe_geom_parse(op, a->p, a->n_p, &g) != RAD_OK) return -1;
    return scratch_bytes(&g, g.M * g.top_k);
}
int64_t exl3i_moe_gu_scratch(const RadArgs* a) { return op_scratch(a, EXL3I_MOE_GATE_UP); }
int64_t exl3i_moe_dn_scratch(const RadArgs* a) { return op_scratch(a, EXL3I_MOE_DOWN); }
int64_t exl3i_moe_up_scratch(const RadArgs* a) { return op_scratch(a, EXL3I_MOE_UP); }
int64_t exl3i_moe_gud_scratch(const RadArgs* a) { return op_scratch(a, EXL3I_MOE_GUD); }

/* One table: `need` entries of plane p of an [N, K] weight as the layout hooks store it. *s0: 0 for the pointer table,
 * else the stacked form's bytes an entry. */
static int table(const RadTensor* t, int p, int64_t N, int64_t K, int64_t dn_suh_cols, int m, int64_t need, int64_t* s0) {
    int64_t numel = 1;
    const int rec = p == EXL3I_MP_RECORD || p == EXL3I_MP_DN_RECORD;
    const int svh = p == EXL3I_MP_SVH || p == EXL3I_MP_DN_SVH;
    if (t->rank < 2 || t->shape[0] < need) return RAD_E_SHAPE;
    for (uint32_t r = 1; r < t->rank; ++r) numel *= t->shape[r];
    if (rec) {
        if (t->dtype != EXL3I_DT_TILES) return RAD_E_DTYPE;   /* natural rows only: an expert has no R16 order */
        if (t->rank != 3 || t->shape[1] != N / 16 || t->shape[2] != exl3i_row_words(K, m)) return RAD_E_SHAPE;
    } else {
        if (t->dtype != RAD_F16) return RAD_E_DTYPE;
        if (numel != (svh ? N : p == EXL3I_MP_DN_SUH ? dn_suh_cols : K)) return RAD_E_SHAPE;
    }
    if (t->stride[0] != 0 && t->stride[0] < numel) return RAD_E_STRIDE;
    *s0 = t->stride[0] * (rec ? 4 : 2);
    const size_t align = rec ? 4 : (svh ? 16 : 8);
    if (t->stride[0] != 0) {   /* the stacked form's entries: the alignment the kernels read at */
        if (!rad_ptr_aligned(t->data, align) || *s0 % (int64_t)align) return RAD_E_ALIGN;
    } else if (!rad_ptr_aligned(t->data, svh ? 16 : 8)) {
        return RAD_E_ALIGN;
    }
    return RAD_OK;
}

static int fill_common(const RadArgs* a, int op, Exl3iMoe* q, Exl3iMoeFused* qf) {
    Exl3iMoeGeom g;
    const Exl3iMoePos* at = exl3i_moe_positions(op);
    int rc = exl3i_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < at->y + 1) return RAD_E_INVAL;
    const int gate_up = op == EXL3I_MOE_GATE_UP;
    const int is_up = op == EXL3I_MOE_UP;
    const int is_gud = op == EXL3I_MOE_GUD;
    const int tok_in = gate_up || is_up || is_gud;
    const RadTensor* x = rad_arg_in(a, at->x);
    const RadTensor* y = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    const RadTensor* tab[2][EXL3I_MP_N];
    if (!x || !y || !ts || !to) return RAD_E_INVAL;
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 2; ++c)
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : 0;
            if (at->plane[c][p] < 0 || (!is_gud && p == EXL3I_MP_DN_SUH)) continue;
            if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
            if (c == 1) { ++n_want; n_odd += tab[c][p] != 0; }
        }
    if (n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
    const int n_class = n_odd ? 2 : 1;
    if ((gate_up || is_up) && g.h_rot)
        for (int c = 0; c < n_class; ++c)
            if (!tab[c][EXL3I_MP_DN_SUH]) return RAD_E_INVAL;
    if (tok_in ? x->dtype != RAD_F16 && x->dtype != RAD_BF16 : x->dtype != RAD_F16) return RAD_E_DTYPE;
    if (y->dtype != ((gate_up || is_up) ? (uint32_t)RAD_F16 : (uint32_t)RAD_BF16)) return RAD_E_DTYPE;
    if (ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || y->rank < 2) return RAD_E_SHAPE;
    if (x->stride[x->rank - 1] != 1 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t T = rad_tensor_rows(y), xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x), yp = rad_tensor_row_pitch(y);
    if (T < 1 || xrows < 1 || T > 0x7FFFFFFF / 2 || xrows > 0x7FFFFFFF) return RAD_E_SHAPE;
    if (is_gud && (T + g.top_k - 1) / g.top_k > EXL3I_MOE_DEC_TOK) return RAD_E_UNSUPPORTED;
    if (rad_tensor_lastdim(y) != g.y_cols || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!tok_in && xrows < T) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp * 2) % 8) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(y->data, 16) || (yp * 2) % 16) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4)) return RAD_E_ALIGN;

    memset(q, 0, sizeof *q);
    if (qf) memset(qf, 0, sizeof *qf);
    Exl3r4dGemm* d = &q->q.g;
    const int64_t W = is_gud ? g.N / 2 : g.y_cols;
    for (int c = 0; c < 2; ++c) {
        const int cs = c < n_class ? c : 0;
        Exl3r4dCls* k = &d->cls[c];
        const int64_t need = exl3i_moe_class_entries(g.n_expert, n_class, cs);
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            const RadTensor* t = tab[cs][p];
            if (!t || (!is_gud && p == EXL3I_MP_DN_SUH && !g.h_rot) || need == 0) continue;   /* a class of no experts: never read */
            const int is_dn_plane = (p == EXL3I_MP_DN_RECORD || p == EXL3I_MP_DN_SVH || (is_gud && p == EXL3I_MP_DN_SUH));
            const int64_t tN = is_dn_plane ? g.K : g.N;
            const int64_t tK = is_dn_plane ? W : g.K;
            const int tm = is_dn_plane ? g.m_dn : g.m;
            int64_t s0 = 0;
            rc = table(t, p, tN, tK, W, tm, need, &s0);
            if (rc != RAD_OK) return rc;
            if (p == EXL3I_MP_RECORD) { k->codes = t->data; k->codes_s0 = s0; }
            else if (p == EXL3I_MP_SUH) { k->suh = t->data; k->suh_s0 = s0; }
            else if (p == EXL3I_MP_SUH1) { k->suh1 = t->data; k->suh1_s0 = s0; }
            else if (p == EXL3I_MP_SVH) { k->svh = t->data; k->svh_s0 = s0; }
            else if (p == EXL3I_MP_DN_SUH) {
                k->dn_suh = t->data; k->dn_suh_s0 = s0;
            } else if (p == EXL3I_MP_DN_RECORD && qf) {
                qf->dn_cls[c].codes = t->data; qf->dn_cls[c].codes_s0 = s0;
            } else if (p == EXL3I_MP_DN_SVH && qf) {
                qf->dn_cls[c].svh = t->data; qf->dn_cls[c].svh_s0 = s0;
            }
        }
        k->rows = (int32_t)g.N;
        k->cols = (int32_t)g.K;
    }
    const int rw = is_gud ? exl3i_moe_fused_rw(W) : form_rw(T, g.top_k, gate_up);
    const int64_t ub = exl3i_moe_unit_bytes(T, g.n_expert, rw), need = ub + region_bytes(&g, T);
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;
    q->units = (int32_t*)a->scratch;
    q->gate_up = gate_up || is_gud;
    q->up = is_up;
    q->rw = rw;
    q->max_units = (int32_t)exl3i_moe_max_units(T, g.n_expert, rw);
    q->rot = !(op == EXL3I_MOE_DOWN && g.h_rot);
    d->x = x->data;
    d->y = y->data;
    d->sorted = (const int32_t*)ts->data;
    d->off = (const int32_t*)to->data;
    d->x_pitch = xp;
    d->y_pitch = yp;
    if (q->rot) {
        d->xr = (char*)a->scratch + ub;
        d->xr_pitch = (gate_up || is_gud ? 2 : 1) * g.K;
    } else {   /* down reads gate_up's rotated h in place */
        d->xr = x->data;
        d->xr_pitch = xp;
    }
    if ((int64_t)T * d->xr_pitch * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;   /* ars num_records is 0x7fffffff */
    d->T = (int32_t)T;
    d->n_tok = (int32_t)xrows;
    d->n_expert = (int32_t)g.n_expert;
    d->top_k = (int32_t)g.top_k;
    d->n_class = n_class;
    d->y_cols = (int32_t)g.y_cols;
    d->x_bf16 = x->dtype == RAD_BF16;
    d->y_dt = 0;   /* down / gud: bf16 (gate_up's / up's epilogue writes f16 h whatever this says) */
    d->sk = 1;
    d->chunk = 16;
    d->nslot = q->max_units;
    d->h_rot = (gate_up || is_up) ? g.h_rot : is_gud ? 1 : 0;   /* gud always rotates h internally with dn_suh */
    d->limit = (gate_up || is_gud) ? g.limit : 0.0f;   /* 0: the epilogue clips nothing */
    d->glu = (gate_up || is_gud) ? g.glu : 0;
    q->q.m = g.m;
    q->q.cb = g.cb;
    q->q.ksn = 1;
    q->chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0;
    {
        const RadTensor* tw2  = (at->w2 >= 0 && at->w2 < a->n_t) ? rad_arg_in(a, at->w2) : 0;
        const RadTensor* tw2t = (at->w2_tail >= 0 && at->w2_tail < a->n_t) ? rad_arg_in(a, at->w2_tail) : 0;
        q->w2_tail = (tw2t && tw2t->data) ? 1 : 0;
        q->w2 = q->w2_tail ? tw2t->data : (tw2 && tw2->data ? tw2->data : 0);
        if (q->w2 && q->w2_tail) {
            const int32_t tail_max = (int32_t)rad_w2_tail_tiles((uint32_t)T);
            if (tail_max < q->max_units) {
                q->max_units = tail_max;
                d->nslot = tail_max;
            }
        }
    }
    if (qf) {
        qf->base = *q;
        qf->m_dn = g.m_dn;
        qf->W = (int32_t)W;
    }
    return RAD_OK;
}

static int op_launch(const RadArgs* a, RadStream s, int op) {
    if (op == EXL3I_MOE_GUD) {
        Exl3iMoeFused qf;
        Exl3iMoe q_unused;
        const int rc = fill_common(a, op, &q_unused, &qf);
        if (rc != RAD_OK) return rc;
        if (qf.base.q.cb == EXL3I_CB_MAD) return exl3i_launch_moe_fused_mad(&qf, s);
        return RAD_E_UNSUPPORTED;
    }
    Exl3iMoe q;
    const int rc = fill_common(a, op, &q, 0);
    if (rc != RAD_OK) return rc;
    if (q.q.cb == EXL3I_CB_MAD) return exl3i_launch_moe_mad(&q, s);
    return RAD_E_UNSUPPORTED;   /* a new codebook: its translation unit's launch here (README "The codebook hook") */
}
int exl3i_moe_gu_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, EXL3I_MOE_GATE_UP); }
int exl3i_moe_dn_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, EXL3I_MOE_DOWN); }
int exl3i_moe_up_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, EXL3I_MOE_UP); }
int exl3i_moe_gud_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, EXL3I_MOE_GUD); }

/* ------------------------------------------------------------------ the layout hooks (one table entry = one plane of
 * one expert's exl3i encoding) */

static int check(int op, int operand, const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                 const RadTensor* planes, int n_planes, int* plane, int64_t* rows, int64_t* cols, int* m) {
    Exl3iMoeGeom g;
    int em, ecb, stacked, o16;
    int64_t er, ec;
    const int pl = exl3i_moe_plane_of(op, operand, 0);
    if (pl < 0) return RAD_E_UNSUPPORTED;
    if (exl3i_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (exl3i_encoding_read_r16(enc, &em, &ecb, &stacked, &er, &ec, &o16) != RAD_OK) return RAD_E_DTYPE;
    if (o16 || ecb != g.cb) return RAD_E_DTYPE;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes) return RAD_E_SHAPE;
    if (strcmp(enc->plane[sel[0]].role, exl3i_moe_role(pl)) != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2) return RAD_E_SHAPE;
    const int is_gud = op == EXL3I_MOE_GUD;
    if (is_gud && (pl == EXL3I_MP_DN_RECORD || pl == EXL3I_MP_DN_SUH || pl == EXL3I_MP_DN_SVH)) {
        const int64_t W = g.N / 2;
        if (em != g.m_dn) return RAD_E_DTYPE;
        if (er != g.K || ec != W || stacked != 0) return RAD_E_SHAPE;
        if (pl == EXL3I_MP_DN_RECORD) {
            if (planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
            if (planes[0].shape[0] != g.K / 16 || planes[0].shape[1] != exl3i_row_words(W, em)) return RAD_E_SHAPE;
        } else {
            if (planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
            if (planes[0].shape[0] * planes[0].shape[1] != (pl == EXL3I_MP_DN_SVH ? g.K : W)) return RAD_E_SHAPE;
        }
        *plane = pl == EXL3I_MP_DN_RECORD ? EXL3I_MP_RECORD : pl;
        *rows = g.K;
        *cols = W;
        *m = em;
        return RAD_OK;
    }
    if (pl == EXL3I_MP_DN_SUH) {   /* down's suh: a plane of the DOWN weight [hidden, y_cols]; its rate is down's own */
        if (ec != g.y_cols || planes[0].dtype != RAD_F16 || planes[0].shape[0] * planes[0].shape[1] != g.y_cols)
            return RAD_E_SHAPE;
    } else {
        if (em != g.m) return RAD_E_DTYPE;
        if (er != g.N || ec != g.K || stacked != (op == EXL3I_MOE_GATE_UP || is_gud)) return RAD_E_SHAPE;   /* whole experts */
        if (pl == EXL3I_MP_RECORD) {
            if (planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
            if (planes[0].shape[0] != g.N / 16 || planes[0].shape[1] != exl3i_row_words(g.K, em)) return RAD_E_SHAPE;
        } else {
            if (planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
            if (planes[0].shape[0] * planes[0].shape[1] != (pl == EXL3I_MP_SVH ? g.N : g.K)) return RAD_E_SHAPE;
        }
    }
    *plane = pl;
    *rows = g.N;
    *cols = g.K;
    *m = em;
    return RAD_OK;
}

static int64_t record_bytes(int64_t rows, int64_t cols, int m) { return rows / 16 * exl3i_row_words(cols, m) * 4; }

static int op_layout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                     const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t rows, cols;
    int m, pl;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (!out) return RAD_E_INVAL;
    memset(out, 0, sizeof *out);
    out->rank = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align = 256;
    if (pl != EXL3I_MP_RECORD) {
        out->tag = "exl3i.f16.vec";
        out->dtype = RAD_F16;
        out->bytes = planes[0].shape[0] * planes[0].shape[1] * 2;
        return RAD_OK;
    }
    out->tag = "exl3i.tiles.kmajor";
    out->dtype = EXL3I_DT_TILES;
    out->bytes = record_bytes(rows, cols, m);
    return RAD_OK;
}

static int op_relayout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                       const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {
    int64_t rows, cols;
    int m, pl;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (pl != EXL3I_MP_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
        memcpy(dst, planes[0].data, (size_t)b);
        return RAD_OK;
    }
    if (!dst || !planes[0].data || dst_bytes < record_bytes(rows, cols, m)) return RAD_E_INVAL;
    exl3i_rows_to_tiles((const uint32_t*)planes[0].data, rows, cols, m, (uint32_t*)dst);
    return RAD_OK;
}

static int op_unrelayout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                         const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {
    int64_t rows, cols;
    int m, pl;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m);
    if (rc != RAD_OK) return rc;
    if (pl != EXL3I_MP_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
        memcpy(planes[0].data, src, (size_t)b);
        return RAD_OK;
    }
    if (!src || !planes[0].data || src_bytes < record_bytes(rows, cols, m)) return RAD_E_INVAL;
    exl3i_tiles_to_rows((const uint32_t*)src, rows, cols, m, (uint32_t*)planes[0].data);
    return RAD_OK;
}

#define EXL3I_MOE_HOOKS(tag, OP)                                                                                        \
    int exl3i_moe_##tag##_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,       \
                                 const RadTensor* planes, int n_planes, RadLayout* out) {                              \
        return op_layout(OP, p, n_p, operand, enc, sel, planes, n_planes, out);                                        \
    }                                                                                                                   \
    int exl3i_moe_##tag##_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,     \
                                   const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {              \
        return op_relayout(OP, p, n_p, operand, enc, sel, planes, n_planes, dst, dst_bytes);                           \
    }                                                                                                                   \
    int exl3i_moe_##tag##_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,   \
                                     const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {      \
        return op_unrelayout(OP, p, n_p, operand, enc, sel, src, src_bytes, planes, n_planes);                         \
    }
EXL3I_MOE_HOOKS(gu, EXL3I_MOE_GATE_UP)
EXL3I_MOE_HOOKS(dn, EXL3I_MOE_DOWN)
EXL3I_MOE_HOOKS(up, EXL3I_MOE_UP)
EXL3I_MOE_HOOKS(gud, EXL3I_MOE_GUD)
#undef EXL3I_MOE_HOOKS

/* ------------------------------------------------------------------ the shape hook: the operands as a tool
 * synthesises them (tables STACKED, in the container's form; both classes present) */
static void desc(RadOpdDesc* d, uint32_t dt, uint32_t rank, const int64_t* shape, uint32_t fill) {
    memset(d, 0, sizeof *d);
    d->dtype = dt;
    d->rank = rank;
    for (uint32_t r = 0; r < rank; ++r) d->shape[r] = shape[r];
    d->fill = fill;
    d->idx_const = -1;
}
static int op_shape(int op, const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    Exl3iMoeGeom g;
    const Exl3iMoePos* at = exl3i_moe_positions(op);
    if (exl3i_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= at->n_opd || !out) return RAD_E_SHAPE;
    const int64_t T = g.M * g.top_k;
    const int is_gud = op == EXL3I_MOE_GUD;
    const int tok_in = op == EXL3I_MOE_GATE_UP || op == EXL3I_MOE_UP || is_gud;
    const int64_t W = is_gud ? g.N / 2 : g.y_cols;
    int cls = 0;
    const int pl = exl3i_moe_plane_of(op, operand, &cls);
    if (operand == at->x) {
        desc(out, RAD_F16, 2, (int64_t[]){ tok_in ? g.M : T, g.K }, RAD_FILL_NORMAL);
    } else if (operand == at->y) {
        desc(out, (op == EXL3I_MOE_GATE_UP || op == EXL3I_MOE_UP) ? RAD_F16 : RAD_BF16, 2,
             (int64_t[]){ T, g.y_cols }, RAD_FILL_NORMAL);
    } else if (operand == at->sorted) {
        desc(out, RAD_I32, 1, (int64_t[]){ T }, RAD_FILL_INDEX);
        out->idx_max = T;
    } else if (operand == at->offset) {
        desc(out, RAD_I32, 1, (int64_t[]){ g.n_expert + 1 }, RAD_FILL_INDEX);
        out->idx_max = T + 1;
    } else if (pl >= 0) {
        const int64_t ent = exl3i_moe_class_entries(g.n_expert, 2, cls);
        if (pl == EXL3I_MP_RECORD) {
            desc(out, RAD_U32, 3, (int64_t[]){ ent, g.N / 16, exl3i_row_words(g.K, g.m) }, RAD_FILL_INDEX);
            out->idx_max = (int64_t)1 << 32;
        } else if (pl == EXL3I_MP_DN_RECORD) {
            desc(out, RAD_U32, 3, (int64_t[]){ ent, g.K / 16, exl3i_row_words(W, g.m_dn) }, RAD_FILL_INDEX);
            out->idx_max = (int64_t)1 << 32;
        } else {
            const int64_t len = pl == EXL3I_MP_SVH ? g.N : pl == EXL3I_MP_DN_SVH ? g.K :
                                pl == EXL3I_MP_DN_SUH ? W : g.K;
            desc(out, RAD_F16, 2, (int64_t[]){ ent, len }, RAD_FILL_NORMAL);
            if (!is_gud && pl == EXL3I_MP_DN_SUH && !g.h_rot) out->flags = RAD_OPD_F_ABSENT;
        }
    } else if (operand == at->w2 || operand == at->w2_tail) {
        out->flags = RAD_OPD_F_ABSENT;
    } else {
        return RAD_E_SHAPE;
    }
    return RAD_OK;
}
int exl3i_moe_gu_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(EXL3I_MOE_GATE_UP, p, n_p, operand, out);
}
int exl3i_moe_dn_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(EXL3I_MOE_DOWN, p, n_p, operand, out);
}
int exl3i_moe_up_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(EXL3I_MOE_UP, p, n_p, operand, out);
}
int exl3i_moe_gud_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(EXL3I_MOE_GUD, p, n_p, operand, out);
}
