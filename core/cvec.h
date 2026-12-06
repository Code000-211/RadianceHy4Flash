/* cvec.h -- control vectors: one GGUF direction per layer, projected out of the residual stream.
 *
 * The format is llama.cpp's `controlvector` GGUF: `direction.<l>` tensors of f32, n_embd wide. The
 * operation is llama.cpp's `--cvec-mode project`
 *
 *     h <- h - s_l (h . v_l) v_l          v_l = d_l / |d_l|,  s_l = |d_l| * package scale
 *
 * applied by an architecture plugin that declares RadArchProbe::control_vector_ok (qwen4exp_fp8
 * issues `hc_project` on every stream of its gated residual). The layer range and scale come from
 * the package's JSON beside the file; without one, every direction the file carries steers at
 * scale 1.
 *
 * The vector shipped in data/vectors/ is a refusal-direction projection for Qwen3.8-Flash-Next:
 * with it on, the model declines far fewer requests. It is loaded only with --control-vector, and
 * each request can name its own choice. The same directory carries the Hy4-flash package, whose
 * rows are grouped per hyper-connection stream (controlvector.per_stream, rank = 4 * groups).
 *
 * A file is refused unless
 *
 *   - `general.architecture` is `controlvector`,
 *   - `controlvector.model_hint`, when present, is this model's architecture id,
 *   - every tensor is `direction.<l>`, F32, `[n_embd]` or `[n_embd, k]` with the same `k` on
 *     every layer and 1 <= k <= kControlVectorMaxRank, exactly the model's `n_embd` wide, and
 *     1 <= l < the model's layer count,
 *   - the layer range lies inside the model and every layer in it has a direction.
 */
#pragma once
#include "rad_internal.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace rad {

enum class TtcMode : uint8_t;

/* Stage-2 Zero-KV `</think>` sampler logit-bias exit (ported from PR #762/#772).
 * Operates purely on sampler logits while `in_think && t_think >= min_think_tokens` using a
 * token safety ceiling (`max_think_tokens`) and/or adaptive `reserve_output_tokens`, never
 * mutating residual hidden states or KV cache and never overriding `-inf` grammar masks. */
struct CastThinkExitConfig {
    bool    enabled               = false;
    int32_t think_close_token     = -1;     /* < 0 => auto-infer from reasoning.close / tokenizer */
    int32_t min_think_tokens      = 2048;   /* hard floor: NEVER fires while t_think < min_think_tokens */
    int32_t pid_gate_index        = -1;     /* optional PID gate index, -1 disables PID trigger */
    float   pid_threshold         = 0.15f;
    float   pid_full              = 1.0f;
    int32_t max_think_tokens      = 0;      /* optional absolute ceiling (0 = disabled) */
    int32_t reserve_output_tokens = 0;      /* optional adaptive reserve relative to req max_tokens */
    int32_t ramp_tokens           = 256;    /* linear ramp width (>= 1) */
    float   bias_start            = 2.0f;   /* starting additive logit boost */
    float   bias_max              = 15.0f;  /* maximum additive logit boost */

    void sanitize() {
        if (min_think_tokens < 0) min_think_tokens = 0;
        if (pid_gate_index < -1 || pid_gate_index >= 8) pid_gate_index = -1;
        if (!std::isfinite(pid_threshold) || pid_threshold < 0.0f) pid_threshold = 0.0f;
        if (!std::isfinite(pid_full) || pid_full <= pid_threshold) pid_full = pid_threshold + 1.0f;
        if (max_think_tokens < 0) max_think_tokens = 0;
        if (reserve_output_tokens < 0) reserve_output_tokens = 0;
        if (ramp_tokens < 1) ramp_tokens = 1;
        if (!std::isfinite(bias_start) || bias_start < 0.0f) bias_start = 0.0f;
        if (!std::isfinite(bias_max) || bias_max < bias_start) bias_max = bias_start;
    }
};

inline float cast_think_exit_boost(const CastThinkExitConfig& cfg, bool in_think, int64_t t_think,
                                   float pid_u, float pid_u_max = 1.0f,
                                   int64_t t_generated = -1, int64_t req_max_tokens = 0) {
    if (!cfg.enabled || !in_think || t_think < (int64_t) cfg.min_think_tokens ||
        cfg.bias_max <= 0.0f)
        return 0.0f;
    bool triggered = false;
    float progress = 0.0f;
    const float ramp_denom = (float) std::max<int32_t>(1, cfg.ramp_tokens);
    if (cfg.pid_gate_index >= 0 && std::isfinite(pid_u) && pid_u >= cfg.pid_threshold) {
        triggered = true;
        const float hi = (cfg.pid_full > cfg.pid_threshold)
                             ? cfg.pid_full
                             : std::max(pid_u_max, cfg.pid_threshold + 1.0f);
        const float denom = std::max(1e-6f, hi - cfg.pid_threshold);
        const float p_pid = std::clamp((pid_u - cfg.pid_threshold) / denom, 0.0f, 1.0f);
        if (p_pid > progress) progress = p_pid;
    }
    if (cfg.max_think_tokens > 0 && t_think >= (int64_t) cfg.max_think_tokens) {
        triggered = true;
        const float p_tok =
            std::clamp((float) (t_think - (int64_t) cfg.max_think_tokens) / ramp_denom, 0.0f, 1.0f);
        if (p_tok > progress) progress = p_tok;
    }
    if (cfg.reserve_output_tokens > 0 && req_max_tokens > (int64_t) cfg.reserve_output_tokens) {
        const int64_t gen = (t_generated >= 0) ? t_generated : t_think;
        const int64_t rstart = std::max<int64_t>(
            0, req_max_tokens - (int64_t) cfg.reserve_output_tokens -
                   (int64_t) std::max<int32_t>(1, cfg.ramp_tokens));
        if (gen >= rstart) {
            triggered = true;
            const float p_res = std::clamp((float) (gen - rstart) / ramp_denom, 0.0f, 1.0f);
            if (p_res > progress) progress = p_res;
        }
    }
    if (!triggered) return 0.0f;
    return cfg.bias_start + progress * (cfg.bias_max - cfg.bias_start);
}

inline bool cast_think_exit_apply_logit(float* row_logits, int64_t n_vocab_local,
                                        int64_t vocab_off, int32_t think_close_tok, float boost) {
    if (!row_logits || boost <= 0.0f || !std::isfinite(boost) || n_vocab_local <= 0) return false;
    if ((int64_t) think_close_tok < vocab_off ||
        (int64_t) think_close_tok >= vocab_off + n_vocab_local)
        return false;
    const int64_t loc = (int64_t) think_close_tok - vocab_off;
    if (!std::isfinite(row_logits[loc])) return false;
    row_logits[loc] += boost;
    return true;
}

/* The most directions per layer any architecture declares hooks for. The loader refuses a file
 * that carries more, so "loaded" and "steered" cannot disagree. */
constexpr int64_t kControlVectorMaxRank = RAD_CONTROL_VECTOR_MAX_RANK;

/* What a loaded vector keeps on the host, before it is uploaded per rank. `dir` is
 * [n_layers * rank * n_embd] f32, layer 0 unused (the format has no direction for layer 0); layer
 * l's direction k is at ((l*rank)+k)*n_embd. In `project` mode (`mode == RAD_CVEC_MODE_PROJECT`),
 * rows are unit-normalised and `scales[l]` is |d_l| * user scale for a rank-1 file or the package
 * scale for a rank-k basis. In `add` mode (`mode == RAD_CVEC_MODE_ADD`), raw F32 values are kept
 * unnormalised and `scales[l]` is the package scale (which may be negative). Unsteered layers carry
 * scale 0. One strength is shared by the layer's `rank` rows. */
constexpr int64_t kCastMaxSlots = 256;
constexpr int64_t kMaxTokenGates = RAD_CONTROL_VECTOR_MAX_TOKEN_GATES;

struct ControlVector {
    std::vector<float> dir;
    std::vector<float> scales;
    int64_t n_embd = 0;
    int64_t n_layers = 0;
    int64_t n_dirs = 0;               /* direction tensors the file carried (one per layer) */
    int64_t rank = 1;                 /* direction rows per layer */
    int64_t per_stream = 0;           /* 1: each group holds one direction per hc stream */
    int64_t hc_streams = 4;           /* hyper-connection streams per group (default 4 for Hy4Flash) */
    int64_t mode = RAD_CVEC_MODE_PROJECT; /* PROJECT (0), ADD (1), or CAST (2) */
    int     first = -1, last = -1;    /* inclusive layer range */
    float   user_scale = 1.0f;
    std::string path;

    /* CAST fields (populated when mode == RAD_CVEC_MODE_CAST && cast_n_routes > 0). */
    std::vector<float>   cast_router;       /* packed [(1 + n_routes) * 4 * n_embd + n_routes] f32 */
    std::vector<int32_t> cast_rmap;         /* [n_routes * 3] i32: [think_early, think_late, output] */
    int64_t              cast_router_layer = 0;
    int64_t              cast_n_routes     = 0;
    int64_t              cast_n_experts    = 0;
    int64_t              cast_think_after  = 24;
    float                cast_min_margin   = 0.0f;
    std::vector<std::string> cast_route_names;
    /* Optional per-route TTC execution mode overrides from `cast.ttc_route_mode` (host-side only,
     * zero impact on cast_salt or GPU buffers). */
    std::vector<TtcMode>     cast_ttc_route_mode;
    bool has_cast_ttc_route_mode() const { return !cast_ttc_route_mode.empty(); }

    /* CAST v3 optional expert geometry & OOD router fields (empty / 0 when unused = v1/v2 compat). */
    std::vector<int32_t> cast_expert_mode;     /* [cast_n_experts] RAD_STEER_* */
    std::vector<float>   cast_expert_target;   /* [n_layers, cast_n_experts, 4] pre-packed ecfg */
    std::vector<float>   cast_ood_basis;       /* [cast_ood_rank, 4 * n_embd] f32 */
    std::vector<float>   cast_ood_whiten;      /* [4 * n_embd] f32 diag inv_std */
    int64_t              cast_ood_rank        = 0;
    int64_t              cast_ood_whiten_mode = 0; /* 0=unit L2, 1=diag_inv_std+norm, 2=diag_mahalanobis */
    float                cast_ood_max_dist    = 0.0f; /* > 0 && finite -> enabled */

    /* CAST v2 Variant A per-token soft-ramp gates (populated when tgate_n_gates > 0).
     * `tgate_tbl` packs [mu_0..mu_{K-1}, c_0..c_{K-1}] where each vector is 4 * n_embd f32
     * (`c_g` is unit-normalised so s = (h - mu_g) . c_g / ||h - mu_g|| is a cosine in [-1, 1]).
     * `tgate_cfg` holds K rows of 5 f32: {tau_lo, tau_hi, scale, sign, (float)phase_mask}.
     * `tgate_dir` holds (tgate_last - tgate_first + 1) layers of [K * 4, n_embd] raw f32
     * unnormalised steering directions (same convention as `direction.<l>` in `add`/`cast` mode). */
    std::vector<float>       tgate_tbl;
    std::vector<float>       tgate_cfg;
    std::vector<float>       tgate_dir;
    int64_t                  tgate_gate_layer = 0;
    int                      tgate_first      = -1;
    int                      tgate_last       = -1;
    int64_t                  tgate_n_gates    = 0;
    float                    tgate_scale      = 1.0f;
    std::vector<std::string> tgate_names;

    /* CAST v3 per-gate layer ranges, geometry & DFly2-safe PID fields (empty / 0 = v2 compat). */
    std::vector<int32_t>     tgate_steer_mode;  /* [tgate_n_gates] RAD_STEER_* */
    std::vector<float>       tgate_target;      /* [n_layers, tgate_n_gates, 4] pre-packed gsteer */
    std::vector<float>       tgate_pid_cfg;     /* [tgate_n_gates, 5] {kp, ki, kd, gamma, i_max} */
    int64_t                  tgate_has_pid    = 0;
    std::vector<int32_t>     tgate_gate_layers; /* [tgate_n_gates] per-gate eval layer */
    std::vector<int32_t>     tgate_gate_first;  /* [tgate_n_gates] per-gate first layer */
    std::vector<int32_t>     tgate_gate_last;   /* [tgate_n_gates] per-gate last layer */

    /* Stage-2 Zero-KV </think> sampler logit-bias exit (default off). */
    CastThinkExitConfig                        cast_think_exit;
    std::map<std::string, CastThinkExitConfig> cast_think_exit_by_effort;

    bool loaded() const { return n_layers > 0 && n_embd > 0; }
    bool is_cast() const { return loaded() && mode == RAD_CVEC_MODE_CAST && cast_n_routes > 0; }
    bool has_token_gates() const { return loaded() && tgate_n_gates > 0; }
    bool has_think_exit() const {
        if (!loaded()) return false;
        if (cast_think_exit.enabled) return true;
        for (const auto& kv : cast_think_exit_by_effort)
            if (kv.second.enabled) return true;
        return false;
    }
    const CastThinkExitConfig& think_exit_for_effort(const std::string& effort) const {
        if (!effort.empty() && !cast_think_exit_by_effort.empty()) {
            std::string lo = effort;
            for (char& c : lo) c = (char) std::tolower((unsigned char) c);
            const auto it = cast_think_exit_by_effort.find(lo);
            if (it != cast_think_exit_by_effort.end()) return it->second;
        }
        return cast_think_exit;
    }
    bool covers_token_gates(int64_t l) const {
        if (!has_token_gates()) return false;
        if (!tgate_gate_first.empty() && tgate_gate_first.size() == tgate_gate_last.size()) {
            for (size_t g = 0; g < tgate_gate_first.size(); ++g)
                if (l >= tgate_gate_first[g] && l <= tgate_gate_last[g]) return true;
            return false;
        }
        return l >= tgate_first && l <= tgate_last;
    }
    /* Whether layer `l` is steered, i.e. a kernel has something to apply. Mirror of the loader's
     * range check, used by the architecture plugin at declare. */
    bool covers(int64_t l) const {
        return loaded() && l >= first && l <= last && l < (int64_t) scales.size() &&
               scales[(size_t) l] != 0.0f;
    }
};

/* Read and validate `path` against a model of `n_embd` and `n_model_layers`. `path`'s own
 * `<stem>.json` supplies `mode` (`project` or `add`), `layer_range` and `scale`; one that is not
 * JSON or names an unknown mode is refused. Without it, every layer the file carries steers in
 * `project` mode at scale 1. */
int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err);

/* Where a vector for `model_path` is looked for:
 * the container's sidecar, then one generic name in the container's directory, then each
 * $RADIANCE_HOME's `vectors/` directory. Mirrors gen_sidecar_path's naming so an operator who
 * already knows the generation-config convention knows this one. */
std::string control_vector_sidecar_path(const std::string& model_path);

/* Sets *found to the first candidate that exists and is non-empty, or to "" when none does. *tried receives the candidates, for the log line that says why the feature is
 * unavailable on this deployment. Discovery is a filesystem test only; whether the file is
 * compatible is control_vector_load's answer. */
int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried);

/* Build the ABI view for one rank. `dir_device` is that rank's [n_layers, rank, n_embd] f32
 * copy (the whole table; the stream is replicated, so every rank holds all of it). */
RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device);

/* Upload the host table to a fresh device buffer on rank `rank`, or null on failure. The caller
 * owns the buffer and frees it with rad_dev_free. */
const float* control_vector_upload(const ControlVector& cv, int rank);

/* Total device bytes allocated per rank by `control_vector_upload(cv, rank)` (for VRAM planning). */
int64_t control_vector_device_bytes(const ControlVector& cv);

/* The layer salt a cache uses so that blocks and linear-state snapshots computed with the mode on
 * are never handed to a request with it off (or to another vector's). 0 for "off", which is also
 * the value the engine uses with no vector loaded, so a deployment without the feature hashes
 * exactly as it did before it existed. */
uint64_t control_vector_salt(const ControlVector& cv);

}  /* namespace rad */
