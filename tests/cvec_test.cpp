/* cvec_test.cpp -- the control vector's loader (core/cvec.h).
 *
 * The vector is the published package's format: a GGUF `controlvector` with one unit f32
 * `direction.<l>` per layer and three metadata keys. These cases write such a file, then check
 * both what the loader accepts and, just as important, what it refuses: a vector from another
 * architecture, one of the wrong width, and a layer range with a gap must stop startup rather than
 * steer a model along a direction that does not describe its residual stream.
 *
 * The compatibility question the port turns on is answered here rather than assumed: the file's
 * directions are 2560 wide and a Flash-Next container's stream is 2560, and the file states
 * `qwen4exp` as its architecture hint.
 */
#include "rad_test.h"

#include "cvec.h"
#include "rad_core.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

/* A minimal GGUF writer, just enough for a control vector: the header, a string/int KV table, one
 * F32 one-dimensional tensor per direction, and the data blob at the file's alignment. */
struct GgufWriter {
    /* `k` > 1 writes the tensor as [n, k] (k directions of n), the per-layer basis form. */
    struct T { std::string name; std::vector<float> data; int64_t k = 1; };
    std::vector<std::pair<std::string, std::string>> strs;
    std::vector<std::pair<std::string, int32_t>> ints;
    std::vector<T> tensors;

    static void u32(std::string& out, uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back((char) ((v >> (8 * i)) & 0xff));
    }
    static void u64(std::string& out, uint64_t v) {
        for (int i = 0; i < 8; ++i) out.push_back((char) ((v >> (8 * i)) & 0xff));
    }
    static void str(std::string& out, const std::string& s) {
        u64(out, s.size());
        out += s;
    }

    void write(const std::string& path, uint64_t alignment = 32) const {
        std::string h;
        h += "GGUF";
        u32(h, 3);
        u64(h, tensors.size());
        u64(h, strs.size() + ints.size() + 1);   /* + general.alignment */
        for (const auto& [k, v] : strs) {
            str(h, k);
            u32(h, 8);   /* GGUF_STR */
            str(h, v);
        }
        for (const auto& [k, v] : ints) {
            str(h, k);
            u32(h, 5);   /* GGUF_I32 */
            u32(h, (uint32_t) v);
        }
        str(h, "general.alignment");
        u32(h, 4);   /* GGUF_U32 */
        u32(h, (uint32_t) alignment);

        uint64_t off = 0;
        std::string dir;
        for (const T& t : tensors) {
            str(dir, t.name);
            u32(dir, t.k > 1 ? 2 : 1);          /* n_dims */
            u64(dir, (uint64_t) t.data.size() / (uint64_t) t.k); /* ne[0] */
            if (t.k > 1) u64(dir, (uint64_t) t.k);               /* ne[1] */
            u32(dir, 0);                        /* ggml type 0 = F32 */
            const uint64_t padded = t.data.size() * 4;
            u64(dir, off);
            off += (padded + alignment - 1) / alignment * alignment;
        }
        h += dir;
        while (h.size() % alignment) h.push_back('\0');
        for (const T& t : tensors) {
            h.append((const char*) t.data.data(), t.data.size() * 4);
            while (h.size() % alignment) h.push_back('\0');
        }
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(h.data(), (std::streamsize) h.size());
    }
};

/* A vector with the published package's shape: `layers` directions of `n` values, each a unit
 * vector, plus the metadata its header carries. */
GgufWriter make_vector(int64_t n, int layers, const char* arch = "controlvector",
                       const char* hint = "qwen4exp") {
    GgufWriter w;
    w.strs.push_back({ "general.architecture", arch });
    w.strs.push_back({ "controlvector.model_hint", hint });
    w.ints.push_back({ "controlvector.layer_count", (int32_t) layers });
    for (int l = 1; l <= layers; ++l) {
        std::vector<float> d((size_t) n);
        for (int64_t i = 0; i < n; ++i) d[(size_t) i] = (float) std::sin(0.001 * (double) (l + 1) *
                                                                       (double) i + 0.1 * l);
        double ss = 0.0;
        for (float v : d) ss += (double) v * v;
        const float inv = (float) (1.0 / std::sqrt(ss));
        for (float& v : d) v *= inv;
        w.tensors.push_back({ "direction." + std::to_string(l), std::move(d) });
    }
    return w;
}

struct Loaded {
    rad::ControlVector cv;
    std::string err;
    int rc = 0;
};

/* A vector file, optionally with the package's JSON beside it (which is where the operation's
 * parameters live: there is no flag for them). */
Loaded load(const GgufWriter& w, int64_t n_embd, int64_t model_layers, const std::string& leaf,
            const std::string& json = std::string(), const std::string& arch = "qwen4exp") {
    const std::string path = radtest::tmp_path(leaf);
    w.write(path);
    if (!json.empty()) {
        const std::string side = path.substr(0, path.find_last_of('.')) + ".json";
        std::ofstream f(side, std::ios::binary | std::ios::trunc);
        f << json;
    }
    Loaded out;
    out.rc = rad::control_vector_load(path, arch, n_embd, model_layers, &out.cv, &out.err);
    return out;
}

}  // namespace

TEST(the_published_shape_loads_and_is_normalised) {
    /* 47 directions of 2560 for a 48-layer model with the published package's JSON beside it:
     * its range, 4..44, steers. */
    const char* kPublished = R"({"mode":"project","scale":1.0,"layer_range":[4,44]})";
    const Loaded f = load(make_vector(2560, 47), 2560, 48, "flash-next.gguf", kPublished);
    CHECK_OK(f.rc);
    CHECK_EQ(f.cv.n_embd, (int64_t) 2560);
    CHECK_EQ(f.cv.first, 4);
    CHECK_EQ(f.cv.last, 44);
    /* Indexed by layer, so row 0 exists (the format has no direction for it) and 47 rows follow. */
    CHECK_EQ(f.cv.n_layers, (int64_t) 48);
    CHECK_EQ(f.cv.n_dirs, (int64_t) 47);

    for (int l = 1; l <= 47; ++l) {
        double ss = 0.0;
        for (int64_t i = 0; i < 2560; ++i)
            ss += (double) f.cv.dir[(size_t) (l * 2560 + i)] *
                  (double) f.cv.dir[(size_t) (l * 2560 + i)];
        CHECK_NEAR(std::sqrt(ss), 1.0, 1e-5);
        /* Unit rows, so the stored norm -- what llama.cpp keeps as `scales[il]` -- is 1 where the
         * range steers, and 0 outside it: the plugin declares an op exactly where it is nonzero. */
        CHECK_NEAR(f.cv.scales[(size_t) l], (l >= 4 && l <= 44) ? 1.0f : 0.0f, 1e-5);
    }
    /* Outside the range nothing is steered: no op, and the scale says so too. */
    CHECK_EQ(f.cv.covers(3), false);
    CHECK_EQ(f.cv.covers(4), true);
    CHECK_EQ(f.cv.covers(44), true);
    CHECK_EQ(f.cv.covers(45), false);

    /* The cache partition: nonzero with a vector loaded, and stable across loads of one file. */
    const Loaded again = load(make_vector(2560, 47), 2560, 48, "flash-next-2.gguf", kPublished);
    CHECK_OK(again.rc);
    CHECK(rad::control_vector_salt(f.cv) != 0);
    CHECK_EQ(rad::control_vector_salt(f.cv), rad::control_vector_salt(again.cv));
}

TEST(a_vector_for_another_architecture_is_refused) {
    /* A direction inferred from another model's residual basis is noise here. The hint is the one
     * place the file names its architecture, so it is checked when present. */
    const Loaded l = load(make_vector(2560, 47, "controlvector", "gemma4"), 2560, 48,
                          "wrong-arch.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("gemma4") != std::string::npos);
}

TEST(a_vector_of_the_wrong_width_is_refused) {
    /* 2048-wide directions in a 2560-wide model: the kernel would read past the row. */
    const Loaded l = load(make_vector(2048, 47), 2560, 48, "wrong-width.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("2560") != std::string::npos);
}

TEST(a_layer_range_with_a_gap_is_refused) {
    /* A vector with no direction for layer 30 while the range covers it would serve a model that
     * is silently unsteered on that layer -- a different model from the one the file describes. */
    GgufWriter w = make_vector(2560, 47);
    std::vector<GgufWriter::T> kept;
    for (auto& t : w.tensors)
        if (t.name != "direction.30") kept.push_back(t);
    w.tensors = std::move(kept);
    const Loaded l = load(w, 2560, 48, "gap.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("30") != std::string::npos);
}

TEST(not_a_control_vector_is_refused) {
    const Loaded l = load(make_vector(2560, 47, "qwen4exp", "qwen4exp"), 2560, 48,
                          "wrong-kind.gguf");
    CHECK(l.rc < 0);
    CHECK(l.err.find("controlvector") != std::string::npos);
}

/* The operation's parameters come from the package's own JSON, not a command line. A JSON that
 * states a range or scale is honoured; without one every direction the file carries steers at
 * scale 1; one that names another mode, or is not JSON, is refused by name. */
TEST(the_packages_json_sets_the_range_and_scale) {
    const Loaded a = load(make_vector(2560, 47), 2560, 48, "json-range.gguf",
                          R"({"mode":"project","scale":0.5,"layer_range":[8,20]})");
    CHECK_OK(a.rc);
    CHECK_EQ(a.cv.first, 8);
    CHECK_EQ(a.cv.last, 20);
    CHECK_NEAR(a.cv.scales[(size_t) 8], 0.5f, 1e-5);
    CHECK_EQ(a.cv.covers(7), false);
    CHECK_EQ(a.cv.covers(21), false);
    CHECK_EQ(a.cv.scales[(size_t) 7], 0.0f);
    CHECK_EQ(a.cv.scales[(size_t) 21], 0.0f);

    /* Unknown mode is refused by name. */
    const Loaded b = load(make_vector(2560, 47), 2560, 48, "json-bad-mode.gguf",
                          R"({"mode":"multiply","scale":0.1,"layer_range":[16,32]})");
    CHECK(b.rc < 0);
    CHECK(b.err.find("'multiply'") != std::string::npos);

    /* Not JSON. */
    const Loaded c = load(make_vector(2560, 47), 2560, 48, "json-broken.gguf", "{ not json");
    CHECK(c.rc < 0);
    CHECK(c.err.find("json-broken.json") != std::string::npos);

    /* No JSON: every direction the file carries, 1..47, at scale 1. No model's layer count picks
     * a range. */
    const Loaded d = load(make_vector(2560, 47), 2560, 48, "json-none.gguf");
    CHECK_OK(d.rc);
    CHECK_EQ(d.cv.first, 1);
    CHECK_EQ(d.cv.last, 47);
    CHECK_NEAR(d.cv.scales[(size_t) 1], 1.0f, 1e-5);
    CHECK_NEAR(d.cv.scales[(size_t) 47], 1.0f, 1e-5);
}

TEST(a_unit_vector_gives_scale_one_at_every_steered_layer) {
    const std::string path = radtest::tmp_path("scaled.gguf");
    make_vector(2560, 47).write(path);
    rad::ControlVector cv;
    std::string why;
    CHECK_OK(rad::control_vector_load(path, "qwen4exp", 2560, 48, &cv, &why));
    CHECK_NEAR(cv.scales[(size_t) 4], 1.0f, 1e-5);
    CHECK_NEAR(cv.scales[(size_t) 44], 1.0f, 1e-5);
}

/* Discovery is the branch's policy -- a file beside the model makes the capability available -- so
 * the order it searches in is part of the contract: the container's sidecar, then its directory,
 * then each `$RADIANCE_HOME/vectors`, with an empty file skipped rather than reported as found. */
TEST(discovery_finds_the_sidecar_then_the_directory_then_the_home) {
    const std::string dir   = radtest::tmpdir();
    const std::string model = dir + "/model.gguf";
    const std::string home  = dir + "/home";
    const std::string hvec  = home + "/vectors/qwen4exp-control-vector.gguf";
    std::string found, tried;

    /* Nothing anywhere: no answer, and the candidates are named for the log line. */
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK(found.empty());
    CHECK(tried.find(dir + "/model.control-vector.gguf") != std::string::npos);

    /* A home's vectors/ entry is the last candidate, and an empty file there is not a vector (the
     * loader would refuse it), so discovery keeps looking rather than reporting it. */
    std::filesystem::create_directories(home + "/vectors");
    std::ofstream(hvec, std::ios::binary).close();
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK(found.empty());
    make_vector(2560, 47).write(hvec);
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK_EQ(found, hvec);

    /* The container's directory beats every home; the sidecar beats the directory. */
    make_vector(2560, 47).write(dir + "/control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK_EQ(found, dir + "/control-vector.gguf");
    make_vector(2560, 47).write(dir + "/model.control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(model, "qwen4exp", home, &found, &tried));
    CHECK_EQ(found, dir + "/model.control-vector.gguf");

    /* Homes separated by `:` are searched in order: one without a vector defers to the next. */
    const std::string dir2 = dir + "/two";
    std::filesystem::create_directories(dir2 + "/vectors");
    make_vector(2560, 47).write(dir2 + "/vectors/qwen4exp-control-vector.gguf");
    CHECK_OK(rad::control_vector_discover(dir2 + "/m.gguf", "qwen4exp", dir + "/none:" + dir2,
                                          &found, &tried));
    CHECK_EQ(found, dir2 + "/vectors/qwen4exp-control-vector.gguf");
}

/* The range is the package's, and it must lie inside the container. Twenty directions fit a
 * 32-layer model; a JSON naming 4..40 does not. */
TEST(a_layer_range_past_the_model_is_refused) {
    const Loaded l = load(make_vector(2560, 20), 2560, 32, "range-past.gguf",
                          R"({"mode":"project","scale":1.0,"layer_range":[4,40]})");
    CHECK(l.rc < 0);
    CHECK(l.err.find("runs past") != std::string::npos);
}

/* A layer index the table cannot hold: a 48-layer model's table is rows 0..47, indexed by layer, so
 * direction.48 names one row past it -- as does a JSON range ending at 48. Both are refused rather
 * than writing or reading past the table. */
TEST(a_layer_at_the_models_own_count_is_refused) {
    const Loaded a = load(make_vector(2560, 48), 2560, 48, "layer-48.gguf");
    CHECK(a.rc < 0);
    CHECK(a.err.find("outside") != std::string::npos);

    const Loaded b = load(make_vector(2560, 47), 2560, 48, "range-to-48.gguf",
                          R"({"mode":"project","scale":1.0,"layer_range":[4,48]})");
    CHECK(b.rc < 0);
    CHECK(b.err.find("runs past") != std::string::npos);
}

/* A basis of `k` orthonormal rows of `n` per layer, each layer's rows the unit axes at a layer
 * offset, so the rows of a layer are exactly orthogonal. */
GgufWriter make_basis(int64_t n, int layers, int64_t k, bool per_stream) {
    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.ints.push_back({ "controlvector.layer_count", (int32_t) layers });
    if (per_stream) w.ints.push_back({ "controlvector.per_stream", 1 });
    for (int l = 1; l <= layers; ++l) {
        std::vector<float> d((size_t) (n * k), 0.0f);
        for (int64_t j = 0; j < k; ++j) d[(size_t) (j * n + (l + j) % n)] = 2.0f;  /* norm 2 */
        GgufWriter::T t{ "direction." + std::to_string(l), std::move(d), k };
        w.tensors.push_back(std::move(t));
    }
    return w;
}

/* A [n, k] tensor is k directions for its layer: the loader keeps them in order, each unit, at
 * ((l*rank)+j)*n, and the layer's strength is the package scale (each component removed whole),
 * not the first row's norm. The layout is part of the cache identity. */
TEST(a_rank_k_basis_loads_in_order_with_the_package_scale) {
    const int64_t n = 64, k = 8;
    const Loaded f = load(make_basis(n, 6, k, true), n, 8, "basis-ps.gguf",
                          R"({"mode":"project","scale":1.0,"layer_range":[1,6]})");
    CHECK_OK(f.rc);
    CHECK_EQ(f.cv.rank, k);
    CHECK_EQ(f.cv.per_stream, (int64_t) 1);
    CHECK_EQ(f.cv.dir.size(), (size_t) (8 * k * n));
    for (int l = 1; l <= 6; ++l) {
        CHECK_NEAR(f.cv.scales[(size_t) l], 1.0f, 1e-6);
        for (int64_t j = 0; j < k; ++j)
            CHECK_NEAR(f.cv.dir[(size_t) ((l * k + j) * n + (l + j) % n)], 1.0f, 1e-6);
    }
    const RadControlVector v = rad::control_vector_view(f.cv, f.cv.dir.data());
    CHECK_EQ(v.rank, k);
    CHECK_EQ(v.per_stream, (int64_t) 1);

    /* The same rows, not marked per-stream: a different operator, so a different salt. */
    const Loaded g = load(make_basis(n, 6, k, false), n, 8, "basis-shared.gguf",
                          R"({"mode":"project","scale":1.0,"layer_range":[1,6]})");
    CHECK_OK(g.rc);
    CHECK_EQ(g.cv.per_stream, (int64_t) 0);
    CHECK(rad::control_vector_salt(f.cv) != rad::control_vector_salt(g.cv));

    /* A rank-1 file keeps the original view: rank 1, shared, strength from the file's norm. */
    const Loaded one = load(make_vector(n, 6), n, 8, "rank1.gguf");
    CHECK_OK(one.rc);
    CHECK_EQ(one.cv.rank, (int64_t) 1);
    CHECK_EQ(one.cv.per_stream, (int64_t) 0);
    CHECK_EQ(rad::control_vector_view(one.cv, one.cv.dir.data()).rank, (int64_t) 1);
}

/* A per-stream package's rows of different streams are different vectors, not a basis: only one
 * stream's rows are chained, so only they are held to orthogonality. Rows that agree across
 * streams draw no warning; rows of one stream that agree do. */
TEST(orthogonality_is_checked_within_a_stream_only) {
    const int64_t n = 64, k = 8;
    GgufWriter same = make_basis(n, 4, k, true);
    for (auto& t : same.tensors) {
        std::fill(t.data.begin(), t.data.end(), 0.0f);
        /* Group 0: every stream along axis 0; group 1: every stream along axis 1. */
        for (int64_t j = 0; j < k; ++j) t.data[(size_t) (j * n + (j < 4 ? 0 : 1))] = 1.0f;
    }
    Loaded a;
    const std::string w1 = stderr_of([&] { a = load(same, n, 8, "ps-cross.gguf"); });
    CHECK_OK(a.rc);
    CHECK(w1.find("not orthogonal") == std::string::npos);

    GgufWriter bad = same;
    for (auto& t : bad.tensors) t.data[(size_t) (4 * n + 0)] = 1.0f;   /* stream 0, group 1 */
    Loaded b;
    const std::string w2 = stderr_of([&] { b = load(bad, n, 8, "ps-same.gguf"); });
    CHECK_OK(b.rc);
    CHECK(w2.find("not orthogonal") != std::string::npos);
}

/* What a basis file may not be: per-stream with a row count no multiple of the four streams,
 * layers of different counts, or more rows than any arch declares hooks for. */
TEST(a_malformed_basis_is_refused) {
    const Loaded odd = load(make_basis(64, 4, 6, true), 64, 8, "basis-odd.gguf");
    CHECK(odd.rc < 0);
    CHECK(odd.err.find("per_stream") != std::string::npos);

    GgufWriter mixed = make_basis(64, 4, 4, false);
    mixed.tensors[2].data.resize(64 * 2);
    mixed.tensors[2].k = 2;
    mixed.tensors[2].data[5] = 1.0f;
    mixed.tensors[2].data[64 + 9] = 1.0f;
    const Loaded m = load(mixed, 64, 8, "basis-mixed.gguf");
    CHECK(m.rc < 0);
    CHECK(m.err.find("same count") != std::string::npos);

    const Loaded big = load(make_basis(64, 4, rad::kControlVectorMaxRank + 4, false), 64, 8,
                            "basis-big.gguf");
    CHECK(big.rc < 0);
    CHECK(big.err.find("at most") != std::string::npos);
}

/* Additive control vectors (`mode: "add"`): raw per-layer and per-stream magnitudes are preserved
 * without unit-normalisation, zero rows are allowed, negative scales are allowed, non-unit /
 * non-orthogonal warnings are suppressed, and prefix-cache salts stay distinct from `project`. */
TEST(additive_mode_preserves_raw_values_negative_scales_and_distinct_salt) {
    const int64_t n = 16;
    GgufWriter w;
    w.strs.push_back({ "general.architecture", "controlvector" });
    w.strs.push_back({ "controlvector.model_hint", "qwen4exp" });
    w.ints.push_back({ "controlvector.layer_count", 3 });
    /* Layer 1: norm != 1; Layer 2: all zeros (legal in add mode); Layer 3: negative entries. */
    std::vector<float> d1((size_t) n, 0.0f);
    for (int64_t i = 0; i < n; ++i) d1[(size_t) i] = 0.5f * (float) (i + 1);
    std::vector<float> d2((size_t) n, 0.0f);
    std::vector<float> d3((size_t) n, -2.25f);
    w.tensors.push_back({ "direction.1", d1, 1 });
    w.tensors.push_back({ "direction.2", d2, 1 });
    w.tensors.push_back({ "direction.3", d3, 1 });

    Loaded a;
    const std::string warn = stderr_of([&] {
        a = load(w, n, 5, "add-neg.gguf",
                 R"({"mode":"add","scale":-0.5,"layer_range":[1,3]})");
    });
    CHECK_OK(a.rc);
    CHECK_EQ(a.cv.mode, (int64_t) RAD_CVEC_MODE_ADD);
    CHECK_EQ(a.cv.first, 1);
    CHECK_EQ(a.cv.last, 3);
    CHECK_NEAR(a.cv.user_scale, -0.5f, 1e-6);
    CHECK(warn.find("not unit-normalised") == std::string::npos);
    CHECK(warn.find("not orthogonal") == std::string::npos);
    for (int l = 1; l <= 3; ++l) {
        CHECK_EQ(a.cv.covers(l), true);
        CHECK_NEAR(a.cv.scales[(size_t) l], -0.5f, 1e-6);
    }
    CHECK_EQ(a.cv.covers(0), false);
    CHECK_EQ(a.cv.covers(4), false);
    CHECK_EQ(a.cv.scales[4], 0.0f);
    /* Raw F32 values are preserved verbatim (not unit-normalised). */
    for (int64_t i = 0; i < n; ++i) {
        CHECK_EQ(a.cv.dir[(size_t) (1 * n + i)], d1[(size_t) i]);
        CHECK_EQ(a.cv.dir[(size_t) (2 * n + i)], 0.0f);
        CHECK_EQ(a.cv.dir[(size_t) (3 * n + i)], -2.25f);
    }
    const RadControlVector va = rad::control_vector_view(a.cv, a.cv.dir.data());
    CHECK_EQ(va.mode, (int64_t) RAD_CVEC_MODE_ADD);

    /* Per-stream additive with non-orthogonal, non-unit rows: loads without warnings and keeps raw
     * per-stream magnitudes. */
    const int64_t k = 8;
    GgufWriter ps = make_basis(n, 3, k, true);
    for (auto& t : ps.tensors)
        for (int64_t j = 0; j < k; ++j)
            for (int64_t i = 0; i < n; ++i)
                t.data[(size_t) (j * n + i)] = (float) (j + 1) * 0.25f;
    Loaded p;
    const std::string pwarn = stderr_of([&] {
        p = load(ps, n, 5, "add-ps.gguf",
                 R"({"mode":"add","scale":1.5,"layer_range":[1,3]})");
    });
    CHECK_OK(p.rc);
    CHECK_EQ(p.cv.mode, (int64_t) RAD_CVEC_MODE_ADD);
    CHECK_EQ(p.cv.per_stream, (int64_t) 1);
    CHECK_EQ(p.cv.rank, k);
    CHECK(pwarn.find("not unit-normalised") == std::string::npos);
    CHECK(pwarn.find("not orthogonal") == std::string::npos);
    for (int64_t j = 0; j < k; ++j)
        CHECK_NEAR(p.cv.dir[(size_t) ((1 * k + j) * n + 0)], (float) (j + 1) * 0.25f, 1e-6);

    /* Same unit vector loaded under `project` vs `add` has identical dir & scales, yet must yield
     * distinct prefix-cache salts so cached KV never aliases across modes. */
    const GgufWriter u = make_vector(n, 3);
    const Loaded up = load(u, n, 5, "salt-proj.gguf",
                           R"({"mode":"project","scale":1.0,"layer_range":[1,3]})");
    const Loaded ua = load(u, n, 5, "salt-add.gguf",
                           R"({"mode":"add","scale":1.0,"layer_range":[1,3]})");
    CHECK_OK(up.rc);
    CHECK_OK(ua.rc);
    CHECK_EQ(up.cv.mode, (int64_t) RAD_CVEC_MODE_PROJECT);
    CHECK_EQ(ua.cv.mode, (int64_t) RAD_CVEC_MODE_ADD);
    CHECK(rad::control_vector_salt(up.cv) != rad::control_vector_salt(ua.cv));

    /* Refusals in add mode: scale == 0, non-finite values, and missing layers even with scale < 0. */
    const Loaded zero_s = load(w, n, 5, "add-zero-scale.gguf",
                               R"({"mode":"add","scale":0.0,"layer_range":[1,3]})");
    CHECK(zero_s.rc < 0);

    GgufWriter bad_nan = w;
    bad_nan.tensors[0].data[3] = std::nanf("");
    const Loaded nan_r = load(bad_nan, n, 5, "add-nan.gguf",
                              R"({"mode":"add","scale":1.0,"layer_range":[1,3]})");
    CHECK(nan_r.rc < 0);
    CHECK(nan_r.err.find("non-finite") != std::string::npos);

    GgufWriter gap = w;
    gap.tensors.erase(gap.tensors.begin() + 1);   /* drop direction.2 */
    const Loaded gap_r = load(gap, n, 5, "add-gap.gguf",
                              R"({"mode":"add","scale":-1.0,"layer_range":[1,3]})");
    CHECK(gap_r.rc < 0);
    CHECK(gap_r.err.find("2") != std::string::npos);
}

/* CAST v2 Variant A per-token soft-ramp gates: tests combined CAST + token_gates, standalone
 * token_gates (n_routes=0 / omitted cast object), backwards-compatible CAST v1 (n_token_gates=0,
 * including the real 8-expert universal package if present on disk), view layout offsets, salt
 * differentiation, and validation refusals. */
TEST(cast_v2_token_gates_combined_standalone_and_backwards_compat) {
    const int64_t n = 16, hc = 4, hn = hc * n, n_layers = 8;

    auto unit_vec = [](int64_t len, int64_t hot_idx) {
        std::vector<float> v((size_t) len, 0.0f);
        v[(size_t) hot_idx] = 1.0f;
        return v;
    };

    /* ---- 1. Combined CAST v1 (2 routes, 2 experts) + CAST v2 (2 token gates) ---- */
    const int64_t n_routes = 2, n_experts = 2, n_gates = 2;
    GgufWriter comb;
    comb.strs.push_back({ "general.architecture", "controlvector" });
    comb.strs.push_back({ "controlvector.model_hint", "hyv4flash" });
    comb.ints.push_back({ "controlvector.per_stream", 1 });
    comb.tensors.push_back({ "router.mu", std::vector<float>((size_t) hn, 0.1f), hc });
    comb.tensors.push_back({ "router.w",  std::vector<float>((size_t) (n_routes * hn), 0.2f), hc * n_routes });
    for (int l = 2; l <= 6; ++l)
        comb.tensors.push_back({ "direction." + std::to_string(l),
                                 std::vector<float>((size_t) (n_experts * hn), 0.05f * (float) l),
                                 hc * n_experts });
    std::vector<float> tmu((size_t) (n_gates * hn), 0.0f);
    std::vector<float> tc((size_t) (n_gates * hn), 0.0f);
    tmu[0] = 0.25f;
    tmu[(size_t) (hn + 1)] = -0.5f;
    tc[0] = 1.0f;
    tc[(size_t) (hn + 1)] = 1.0f;
    comb.tensors.push_back({ "tgate.mu", tmu, hc * n_gates });
    comb.tensors.push_back({ "tgate.c",  tc,  hc * n_gates });
    for (int l = 4; l <= 6; ++l) {
        std::vector<float> td((size_t) (n_gates * hn), 0.0f);
        for (int64_t i = 0; i < hn; ++i) {
            td[(size_t) i]      = 0.1f * (float) l;
            td[(size_t) (hn + i)] = -0.2f * (float) l;
        }
        comb.tensors.push_back({ "tgate.dir." + std::to_string(l), std::move(td), hc * n_gates });
    }

    const std::string comb_json = R"({
      "mode": "cast",
      "scale": 1.0,
      "layer_range": [2, 6],
      "cast": {
        "router_layer": 4,
        "n_routes": 2,
        "n_experts": 2,
        "think_after": 24,
        "min_margin": 0.0,
        "route_names": ["route_a", "route_b"],
        "router_bias": [0.0, 0.0],
        "route_map": [[-1, 0, -1], [-1, -1, 1]]
      },
      "token_gates": {
        "gate_layer": 4,
        "layer_range": [4, 6],
        "scale": 1.25,
        "gates": [
          {"name": "loop_brake", "tau_lo": 0.25, "tau_hi": 0.55, "scale": 1.0, "sign": 1.0, "phase_mask": 3},
          {"name": "grounding_airbag", "tau_lo": 0.40, "tau_hi": 0.40, "scale": 0.8, "sign": -1.0, "phase_mask": 4}
        ]
      }
    })";
    Loaded lc = load(comb, n, n_layers, "cast-v2-combined.gguf", comb_json.c_str(), "hyv4flash");
    CHECK_OK(lc.rc);
    CHECK(lc.cv.is_cast());
    CHECK(lc.cv.has_token_gates());
    CHECK_EQ(lc.cv.cast_n_routes, n_routes);
    CHECK_EQ(lc.cv.tgate_n_gates, n_gates);
    CHECK_EQ(lc.cv.tgate_gate_layer, (int64_t) 4);
    CHECK_EQ(lc.cv.tgate_first, 4);
    CHECK_EQ(lc.cv.tgate_last, 6);
    CHECK_NEAR(lc.cv.tgate_scale, 1.25f, 1e-6);
    CHECK(lc.cv.covers_token_gates(4));
    CHECK(lc.cv.covers_token_gates(6));
    CHECK(!lc.cv.covers_token_gates(3));
    CHECK_EQ(lc.cv.tgate_names.size(), 2u);
    CHECK_EQ(lc.cv.tgate_names[0], std::string("loop_brake"));
    CHECK_EQ(lc.cv.tgate_names[1], std::string("grounding_airbag"));
    CHECK_NEAR(lc.cv.tgate_cfg[0], 0.25f, 1e-6);
    CHECK_NEAR(lc.cv.tgate_cfg[1], 0.55f, 1e-6);
    CHECK_NEAR(lc.cv.tgate_cfg[4], 3.0f,  1e-6);
    CHECK_NEAR(lc.cv.tgate_cfg[8], -1.0f, 1e-6);
    CHECK_NEAR(lc.cv.tgate_cfg[9], 4.0f,  1e-6);
    CHECK_NEAR(lc.cv.tgate_dir[0], 0.4f, 1e-6);
    CHECK_NEAR(lc.cv.tgate_dir[(size_t) (2 * n_gates * hn + hn)], -1.2f, 1e-6);

    /* View pointers are non-null and 64-byte aligned relative to base. */
    std::vector<float> fake_dev(16384, 0.0f);
    const RadControlVector vc = rad::control_vector_view(lc.cv, fake_dev.data());
    CHECK(vc.cast_router != nullptr);
    CHECK(vc.tgate_tbl != nullptr);
    CHECK(vc.tgate_cfg != nullptr);
    CHECK(vc.tgate_dir != nullptr);
    CHECK_EQ(vc.tgate_n_gates, n_gates);
    CHECK_EQ(vc.tgate_gate_layer, (int64_t) 4);
    CHECK_EQ(vc.tgate_first, (int64_t) 4);
    CHECK_EQ(vc.tgate_last, (int64_t) 6);
    CHECK_NEAR(vc.tgate_scale, 1.25f, 1e-6);

    /* Changing a gate threshold must produce a distinct cache salt. */
    const std::string comb_json_b = R"({
      "mode": "cast",
      "scale": 1.0,
      "layer_range": [2, 6],
      "cast": {
        "router_layer": 4,
        "n_routes": 2,
        "n_experts": 2,
        "think_after": 24,
        "router_bias": [0.0, 0.0],
        "route_map": [[-1, 0, -1], [-1, -1, 1]]
      },
      "token_gates": {
        "gate_layer": 4,
        "layer_range": [4, 6],
        "scale": 1.25,
        "gates": [
          {"name": "loop_brake", "tau_lo": 0.30, "tau_hi": 0.55, "scale": 1.0, "sign": 1.0, "phase_mask": 3},
          {"name": "grounding_airbag", "tau_lo": 0.40, "tau_hi": 0.40, "scale": 0.8, "sign": -1.0, "phase_mask": 4}
        ]
      }
    })";
    Loaded lcb = load(comb, n, n_layers, "cast-v2-combined-b.gguf", comb_json_b.c_str(), "hyv4flash");
    CHECK_OK(lcb.rc);
    CHECK(rad::control_vector_salt(lc.cv) != rad::control_vector_salt(lcb.cv));

    /* ---- 2. Standalone CAST v2 (no router.*, no direction.*, n_routes=0) ---- */
    GgufWriter solo;
    solo.strs.push_back({ "general.architecture", "controlvector" });
    solo.strs.push_back({ "controlvector.model_hint", "hyv4flash" });
    solo.ints.push_back({ "controlvector.per_stream", 1 });
    solo.tensors.push_back({ "tgate.mu", std::vector<float>((size_t) hn, 0.0f), hc });
    /* Non-unit tgate.c (norm 2.0) -> normalised on load with a warning. */
    std::vector<float> tc_nonunit = unit_vec(hn, 3);
    tc_nonunit[3] = 2.0f;
    solo.tensors.push_back({ "tgate.c", tc_nonunit, hc });
    for (int l = 3; l <= 5; ++l)
        solo.tensors.push_back({ "tgate.dir." + std::to_string(l),
                                 std::vector<float>((size_t) hn, 0.5f), hc });
    const std::string solo_json = R"({
      "mode": "cast",
      "token_gates": {
        "gate_layer": 3,
        "layer_range": [3, 5],
        "think_after": 16,
        "gates": [
          {"name": "loop_brake", "tau_lo": 0.2, "tau_hi": 0.5, "scale": 1.0, "sign": 1.0, "phase_mask": 3}
        ]
      }
    })";
    Loaded ls;
    const std::string swarn = stderr_of([&] {
        ls = load(solo, n, n_layers, "cast-v2-solo.gguf", solo_json.c_str(), "hyv4flash");
    });
    CHECK_OK(ls.rc);
    CHECK(!ls.cv.is_cast());
    CHECK(ls.cv.has_token_gates());
    CHECK_EQ(ls.cv.cast_n_routes, (int64_t) 0);
    CHECK_EQ(ls.cv.n_dirs, (int64_t) 0);
    CHECK_EQ(ls.cv.rank, (int64_t) 0);
    CHECK_EQ(ls.cv.tgate_n_gates, (int64_t) 1);
    CHECK_EQ(ls.cv.cast_think_after, (int64_t) 16);
    CHECK(swarn.find("not unit-normalised") != std::string::npos);
    CHECK_NEAR(ls.cv.tgate_tbl[(size_t) (hn + 3)], 1.0f, 1e-6);
    const RadControlVector vs = rad::control_vector_view(ls.cv, fake_dev.data());
    CHECK(vs.cast_router == nullptr);
    CHECK(vs.cast_rmap == nullptr);
    CHECK(vs.cast_seq_route == nullptr);
    CHECK_EQ(vs.cast_n_routes, (int64_t) 0);
    CHECK(vs.tgate_tbl != nullptr);
    CHECK(vs.tgate_cfg != nullptr);
    CHECK(vs.tgate_dir != nullptr);
    CHECK_EQ(vs.tgate_n_gates, (int64_t) 1);

    /* ---- 3. Backwards compatibility: legacy CAST v1 (n_token_gates == 0) ---- */
    GgufWriter v1;
    v1.strs.push_back({ "general.architecture", "controlvector" });
    v1.strs.push_back({ "controlvector.model_hint", "hyv4flash" });
    v1.ints.push_back({ "controlvector.per_stream", 1 });
    v1.tensors.push_back({ "router.mu", std::vector<float>((size_t) hn, 0.0f), hc });
    v1.tensors.push_back({ "router.w",  std::vector<float>((size_t) hn, 1.0f), hc });
    for (int l = 2; l <= 4; ++l)
        v1.tensors.push_back({ "direction." + std::to_string(l), std::vector<float>((size_t) hn, 0.25f), hc });
    const Loaded lv1 = load(v1, n, n_layers, "cast-v1-legacy.gguf",
                            R"({"mode":"cast","scale":1.0,"layer_range":[2,4],"cast":{"router_layer":3,"n_routes":1,"n_experts":1,"router_bias":[0.0],"route_map":[[-1,0,-1]]}})",
                            "hyv4flash");
    CHECK_OK(lv1.rc);
    CHECK(lv1.cv.is_cast());
    CHECK(!lv1.cv.has_token_gates());
    CHECK_EQ(lv1.cv.tgate_n_gates, (int64_t) 0);
    const RadControlVector vv1 = rad::control_vector_view(lv1.cv, fake_dev.data());
    CHECK(vv1.tgate_tbl == nullptr);
    CHECK(vv1.tgate_cfg == nullptr);
    CHECK(vv1.tgate_dir == nullptr);
    CHECK_EQ(vv1.tgate_n_gates, (int64_t) 0);

    /* Verify the real cast_8expert_universal GGUF (if present on disk) loads cleanly with n_token_gates == 0. */
    const std::string real_cast8 =
        "/root/.gemini/antigravity-cli/scratch/hy4-overthinking/vec_home/cast_8expert_universal/vectors/hyv4flash-control-vector.gguf";
    if (std::filesystem::exists(real_cast8)) {
        rad::ControlVector rcv;
        std::string rerr;
        const int rrc = rad::control_vector_load(real_cast8, "hyv4flash", 3072, 42, &rcv, &rerr);
        CHECK_OK(rrc);
        CHECK(rcv.is_cast());
        CHECK_EQ(rcv.cast_n_routes, (int64_t) 8);
        CHECK_EQ(rcv.cast_n_experts, (int64_t) 8);
        CHECK(!rcv.has_token_gates());
        CHECK_EQ(rcv.tgate_n_gates, (int64_t) 0);
    }

    /* ---- 4. Validation refusals ---- */
    /* layer_range[0] < gate_layer */
    const Loaded bad_range = load(solo, n, n_layers, "tgate-bad-range.gguf",
                                  R"({"mode":"cast","token_gates":{"gate_layer":4,"layer_range":[3,5],"gates":[{"name":"g","tau_lo":0.2,"tau_hi":0.5,"phase_mask":3}]}})",
                                  "hyv4flash");
    CHECK(bad_range.rc < 0);
    CHECK(bad_range.err.find("before gate_layer") != std::string::npos);

    /* tau_hi < tau_lo */
    const Loaded bad_tau = load(solo, n, n_layers, "tgate-bad-tau.gguf",
                                R"({"mode":"cast","token_gates":{"gate_layer":3,"layer_range":[3,5],"gates":[{"name":"g","tau_lo":0.6,"tau_hi":0.2,"phase_mask":3}]}})",
                                "hyv4flash");
    CHECK(bad_tau.rc < 0);
    CHECK(bad_tau.err.find("tau_hi < tau_lo") != std::string::npos);

    /* phase_mask out of 0..7 */
    const Loaded bad_pm = load(solo, n, n_layers, "tgate-bad-pm.gguf",
                               R"({"mode":"cast","token_gates":{"gate_layer":3,"layer_range":[3,5],"gates":[{"name":"g","tau_lo":0.2,"tau_hi":0.5,"phase_mask":8}]}})",
                               "hyv4flash");
    CHECK(bad_pm.rc < 0);
    CHECK(bad_pm.err.find("phase_mask") != std::string::npos);

    /* token_gates in mode="add" */
    const Loaded bad_mode = load(solo, n, n_layers, "tgate-bad-mode.gguf",
                                 R"({"mode":"add","token_gates":{"gate_layer":3,"layer_range":[3,5],"gates":[{"name":"g","tau_lo":0.2,"tau_hi":0.5,"phase_mask":3}]}})",
                                 "hyv4flash");
    CHECK(bad_mode.rc < 0);
    CHECK(bad_mode.err.find("requires mode 'cast'") != std::string::npos);

    /* tgate.* tensors present without token_gates JSON */
    const Loaded orphan_tg = load(comb, n, n_layers, "tgate-orphan.gguf",
                                  R"({"mode":"cast","scale":1.0,"layer_range":[2,6],"cast":{"router_layer":4,"n_routes":2,"n_experts":2,"router_bias":[0.0,0.0],"route_map":[[-1,0,-1],[-1,-1,1]]}})",
                                  "hyv4flash");
    CHECK(orphan_tg.rc < 0);
    CHECK(orphan_tg.err.find("token_gates") != std::string::npos);

    /* missing tgate.dir layer inside layer_range */
    GgufWriter solo_gap = solo;
    solo_gap.tensors.erase(solo_gap.tensors.begin() + 3); /* drop tgate.dir.4 */
    const Loaded bad_gap = load(solo_gap, n, n_layers, "tgate-gap.gguf", solo_json.c_str(), "hyv4flash");
    CHECK(bad_gap.rc < 0);
    CHECK(bad_gap.err.find("tgate.dir.4") != std::string::npos);

    /* zero-norm tgate.c */
    GgufWriter solo_zero = solo;
    solo_zero.tensors[1].data.assign((size_t) hn, 0.0f);
    const Loaded bad_zc = load(solo_zero, n, n_layers, "tgate-zero-c.gguf", solo_json.c_str(), "hyv4flash");
    CHECK(bad_zc.rc < 0);
    CHECK(bad_zc.err.find("zero norm") != std::string::npos);
}

/* Optional hook invoked by cast_cvec/build_cast_v2_gguf.py --self-test to verify externally
 * generated CAST v2 packages through rad::control_vector_load(). Inert when env var is unset. */
TEST(external_cast_v2_package_loads_cleanly) {
    const char* p = std::getenv("RADIANCE_CVEC_TEST_EXTERNAL_GGUF");
    if (!p || !*p) return;
    const char* arch_e = std::getenv("RADIANCE_CVEC_TEST_EXTERNAL_ARCH");
    const std::string arch = (arch_e && *arch_e) ? arch_e : "hyv4flash";
    const int64_t n_embd   = std::getenv("RADIANCE_CVEC_TEST_EXTERNAL_NEMBD")
                                 ? std::strtoll(std::getenv("RADIANCE_CVEC_TEST_EXTERNAL_NEMBD"), nullptr, 10)
                                 : 3072;
    const int64_t n_layers = std::getenv("RADIANCE_CVEC_TEST_EXTERNAL_NLAYERS")
                                 ? std::strtoll(std::getenv("RADIANCE_CVEC_TEST_EXTERNAL_NLAYERS"), nullptr, 10)
                                 : 42;
    rad::ControlVector cv;
    std::string err;
    const int rc = rad::control_vector_load(p, arch, n_embd, n_layers, &cv, &err);
    if (rc != RAD_OK) fprintf(stderr, "external load failed: %s\n", err.c_str());
    CHECK_OK(rc);
    if (const char* nr = std::getenv("RADIANCE_CVEC_TEST_EXTERNAL_NROUTES"))
        CHECK_EQ(cv.cast_n_routes, std::strtoll(nr, nullptr, 10));
    if (const char* ng = std::getenv("RADIANCE_CVEC_TEST_EXTERNAL_NGATES"))
        CHECK_EQ(cv.tgate_n_gates, std::strtoll(ng, nullptr, 10));
}

TEST(cast_v3_json_gguf_salt_ranges_ood_pid_and_zero_alloc) {
    const int64_t n = 16, n_layers = 6, hc = 4, hn = hc * n;
    /* Build a staggered 2-gate + 2-expert V3 package using tgate.dir.g<g>.<l> + router.ood_basis + router.ood_inv_std. */
    GgufWriter w;
    w.strs = { { "general.architecture", "controlvector" }, { "controlvector.model_hint", "hyv4flash" } };
    w.ints = { { "controlvector.per_stream", 1 } };
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t)hn, 0.0f), hc });
    std::vector<float> rw((size_t)(2 * hn), 0.0f);
    rw[0] = 1.0f; rw[(size_t)(hn + 1)] = 1.0f;
    w.tensors.push_back({ "router.w", rw, hc * 2 });
    /* Rank-2 OOD basis [n, 4*2] & inv_std [n, 4] */
    std::vector<float> ob((size_t)(2 * hn), 0.0f);
    ob[2] = 1.0f; ob[(size_t)(hn + 3)] = 1.0f;
    w.tensors.push_back({ "router.ood_basis", ob, hc * 2 });
    w.tensors.push_back({ "router.ood_inv_std", std::vector<float>((size_t)hn, 1.5f), hc });
    /* Two expert vectors on layer 1 */
    w.tensors.push_back({ "direction.1", std::vector<float>((size_t)(2 * hn), 0.1f), hc * 2 });
    /* Gate 0: gate_layer=1, range=[1, 2]; Gate 1: gate_layer=2, range=[3, 4] */
    w.tensors.push_back({ "tgate.mu", std::vector<float>((size_t)(2 * hn), 0.0f), hc * 2 });
    std::vector<float> tc((size_t)(2 * hn), 0.0f);
    tc[0] = 1.0f; tc[(size_t)(hn + 1)] = 1.0f;
    w.tensors.push_back({ "tgate.c", tc, hc * 2 });
    w.tensors.push_back({ "tgate.dir.g0.1", std::vector<float>((size_t)hn, 0.3f), hc });
    w.tensors.push_back({ "tgate.dir.g0.2", std::vector<float>((size_t)hn, 0.3f), hc });
    w.tensors.push_back({ "tgate.dir.g1.3", std::vector<float>((size_t)hn, 0.4f), hc });
    w.tensors.push_back({ "tgate.dir.g1.4", std::vector<float>((size_t)hn, 0.4f), hc });

    const char* v3_json = R"({
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [1, 1],
        "cast": {
            "router_layer": 1,
            "n_routes": 2,
            "n_experts": 2,
            "think_after": 24,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "min_margin": 0.15,
            "ood_rank": 2,
            "ood_max_dist": 0.9,
            "ood_whiten_mode": "diag_inv_std",
            "expert_inject_mode": ["norm_preserving", "clamped_norm_preserving"],
            "expert_target_cos": [0.0, 0.35]
        },
        "token_gates": {
            "gate_layer": 1,
            "layer_range": [1, 4],
            "scale": 1.0,
            "gates": [
                { "name": "g0", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7,
                  "inject_mode": "clamped_norm_preserving", "target_cos": 0.45,
                  "gate_layer": 1, "layer_range": [1, 2],
                  "pid": { "kp": 0.6, "ki": 0.3, "kd": 0.2, "gamma": 0.9, "i_max": 1.5 } },
                { "name": "g1", "tau_lo": 0.3, "tau_hi": 0.7, "scale": 0.8, "sign": 1.0, "phase_mask": 3,
                  "inject_mode": "additive", "gate_layer": 2, "layer_range": [3, 4] }
            ]
        }
    })";
    const Loaded ok_v3 = load(w, n, n_layers, "v3-full.gguf", v3_json, "hyv4flash");
    if (ok_v3.rc != RAD_OK) std::fprintf(stderr, "v3 load err: %s\n", ok_v3.err.c_str());
    REQUIRE_EQ(ok_v3.rc, RAD_OK);
    CHECK_EQ(ok_v3.cv.cast_ood_rank, 2);
    CHECK(std::fabs(ok_v3.cv.cast_min_margin - 0.15f) < 1e-6f);
    CHECK(std::fabs(ok_v3.cv.cast_ood_max_dist - 0.9f) < 1e-6f);
    CHECK_EQ(ok_v3.cv.cast_ood_whiten_mode, 1);
    CHECK_EQ(ok_v3.cv.tgate_has_pid, 1);
    CHECK_EQ(ok_v3.cv.tgate_gate_layers[0], 1);
    CHECK_EQ(ok_v3.cv.tgate_gate_first[0], 1);
    CHECK_EQ(ok_v3.cv.tgate_gate_last[0], 2);
    CHECK_EQ(ok_v3.cv.tgate_gate_layers[1], 2);
    CHECK_EQ(ok_v3.cv.tgate_gate_first[1], 3);
    CHECK_EQ(ok_v3.cv.tgate_gate_last[1], 4);
    CHECK(rad::control_vector_device_bytes(ok_v3.cv) > (int64_t)(ok_v3.cv.dir.size() * sizeof(float)));

    /* FNV-1a salt changes when V3 parameter changes (e.g. min_margin or ki). */
    const uint64_t salt1 = rad::control_vector_salt(ok_v3.cv);
    rad::ControlVector mod = ok_v3.cv;
    mod.cast_min_margin = 0.25f;
    CHECK(rad::control_vector_salt(mod) != salt1);

    /* View populates V3 fields strictly at offset >= 192. */
    const float* dummy_dev = (const float*)0x10000;
    RadControlVector rv = rad::control_vector_view(ok_v3.cv, dummy_dev);
    CHECK_EQ(rv.cast_ood_rank, 2);
    CHECK_EQ(rv.tgate_has_pid, 1);
    CHECK_EQ(rv.tgate_gate_layers[1], 2);
    CHECK_EQ(rv.tgate_gate_first[1], 3);
    CHECK_EQ(rv.tgate_gate_last[1], 4);
    CHECK(rv.cast_ood_basis != nullptr);
    CHECK(rv.cast_expert_target != nullptr);
    CHECK(rv.tgate_pid_cfg != nullptr);

    /* Invalid range: gate_layer > first */
    const char* bad_gl_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 1],
        "cast": { "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0], "route_map": [[0,0,0],[1,1,1]] },
        "token_gates": {
            "gate_layer": 3, "layer_range": [1, 2], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7,
                         "gate_layer": 3, "layer_range": [1, 2] } ]
        }
    })";
    const Loaded bad_gl = load(w, n, n_layers, "v3-bad-gl.gguf", bad_gl_json, "hyv4flash");
    CHECK(bad_gl.rc < 0);

    /* Invalid OOD: ood_rank > 0 without router.ood_basis */
    GgufWriter w_nobasis = w;
    w_nobasis.tensors.erase(w_nobasis.tensors.begin() + 2); /* drop router.ood_basis */
    const Loaded bad_ood = load(w_nobasis, n, n_layers, "v3-no-basis.gguf", v3_json, "hyv4flash");
    CHECK(bad_ood.rc < 0);

    /* Zero extra V3 device bytes when V3 features are absent. */
    GgufWriter w_v2;
    w_v2.strs = w.strs;
    w_v2.ints = w.ints;
    w_v2.tensors.push_back(w.tensors[0]); /* router.mu */
    w_v2.tensors.push_back(w.tensors[1]); /* router.w */
    w_v2.tensors.push_back(w.tensors[4]); /* direction.1 */
    const char* v2_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [1, 1],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]]
        }
    })";
    const Loaded ok_v2 = load(w_v2, n, n_layers, "v2-plain.gguf", v2_json, "hyv4flash");
    if (ok_v2.rc != RAD_OK) std::fprintf(stderr, "v2 load err: %s\n", ok_v2.err.c_str());
    REQUIRE_EQ(ok_v2.rc, RAD_OK);
    CHECK_EQ(ok_v2.cv.cast_ood_rank, 0);
    CHECK_EQ(ok_v2.cv.tgate_has_pid, 0);
    RadControlVector rv2 = rad::control_vector_view(ok_v2.cv, dummy_dev);
    CHECK(rv2.cast_ood_basis == nullptr);
    CHECK(rv2.cast_expert_target == nullptr);
    CHECK(rv2.tgate_pid_cfg == nullptr);
}

TEST(cast_v3_span_expert_targets_and_gate_layer_validation) {
    const int64_t n = 16, n_layers = 6, hc = 4, hn = hc * n;
    GgufWriter w;
    w.strs = { { "general.architecture", "controlvector" }, { "controlvector.model_hint", "hyv4flash" } };
    w.ints = { { "controlvector.per_stream", 1 } };
    w.tensors.push_back({ "router.mu", std::vector<float>((size_t)hn, 0.0f), hc });
    std::vector<float> rw((size_t)(2 * hn), 0.0f);
    rw[0] = 1.0f; rw[(size_t)(hn + 1)] = 1.0f;
    w.tensors.push_back({ "router.w", rw, hc * 2 });
    /* Layers 2..4 (first=2 > 1, last=4 < n_layers-1, span=3) */
    for (int l = 2; l <= 4; ++l) {
        w.tensors.push_back({ "direction." + std::to_string(l),
                             std::vector<float>((size_t)(2 * hn), 0.1f * (float)l), hc * 2 });
    }
    GgufWriter w_cast = w;
    w.tensors.push_back({ "tgate.mu", std::vector<float>((size_t)hn, 0.0f), hc });
    w.tensors.push_back({ "tgate.c", std::vector<float>((size_t)hn, 1.0f), hc });
    w.tensors.push_back({ "tgate.dir.2", std::vector<float>((size_t)hn, 0.2f), hc });
    w.tensors.push_back({ "tgate.dir.3", std::vector<float>((size_t)hn, 0.3f), hc });

    /* Span-length cast.expert_target_cos with first > 1 (span = 3: layers 2, 3, 4). */
    const char* span_cos_json = R"({
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [2, 4],
        "cast": {
            "router_layer": 1,
            "n_routes": 2,
            "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "expert_inject_mode": ["clamped_norm_preserving", "clamped_norm_preserving"],
            "expert_target_cos": [[0.25, 0.35, 0.45], 0.50]
        }
    })";
    const Loaded ok_cos = load(w_cast, n, n_layers, "v3-span-cos.gguf", span_cos_json, "hyv4flash");
    if (ok_cos.rc != RAD_OK) std::fprintf(stderr, "span_cos err: %s\n", ok_cos.err.c_str());
    REQUIRE_EQ(ok_cos.rc, RAD_OK);
    REQUIRE_EQ((int64_t)ok_cos.cv.cast_expert_target.size(), n_layers * 2 * 4);
    for (int64_t l = 1; l < n_layers; ++l) {
        const size_t b0 = (size_t)((l * 2 + 0) * 4);
        const size_t b1 = (size_t)((l * 2 + 1) * 4);
        if (l >= 2 && l <= 4) {
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 0], 2.0f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 1], 0.25f + 0.10f * (float)(l - 2), 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 2], 1.0f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 3], 1.0f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b1 + 1], 0.50f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b1 + 3], 1.0f, 1e-6);
        } else {
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b0 + 3], 0.0f, 1e-6);
            CHECK_NEAR(ok_cos.cv.cast_expert_target[b1 + 3], 0.0f, 1e-6);
        }
    }

    /* Span-length cast.expert_target_proj with first > 1. */
    const char* span_proj_json = R"({
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [2, 4],
        "cast": {
            "router_layer": 1,
            "n_routes": 2,
            "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "expert_inject_mode": ["clamped_norm_preserving", "norm_preserving"],
            "expert_target_proj": [[1.1, 1.2, 1.3], 0.0]
        }
    })";
    const Loaded ok_proj = load(w_cast, n, n_layers, "v3-span-proj.gguf", span_proj_json, "hyv4flash");
    REQUIRE_EQ(ok_proj.rc, RAD_OK);
    CHECK_NEAR(ok_proj.cv.cast_expert_target[(3 * 2 + 0) * 4 + 1], 1.2f, 1e-6);
    CHECK_NEAR(ok_proj.cv.cast_expert_target[(3 * 2 + 0) * 4 + 2], 0.0f, 1e-6);
    CHECK_NEAR(ok_proj.cv.cast_expert_target[(3 * 2 + 0) * 4 + 3], 1.0f, 1e-6);
    CHECK_NEAR(ok_proj.cv.cast_expert_target[(1 * 2 + 0) * 4 + 3], 0.0f, 1e-6);

    /* Invalid-length cast.expert_target_cos (size=2 != span=3). */
    const char* bad_span_json = R"({
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [2, 4],
        "cast": {
            "router_layer": 1,
            "n_routes": 2,
            "n_experts": 2,
            "router_bias": [0.0, 0.0],
            "route_map": [[0, 0, 0], [1, 1, 1]],
            "expert_inject_mode": ["clamped_norm_preserving", "additive"],
            "expert_target_cos": [[0.25, 0.35], 0.0]
        }
    })";
    CHECK(load(w_cast, n, n_layers, "v3-bad-span.gguf", bad_span_json, "hyv4flash").rc < 0);

    /* Negative / zero gate_layer in JSON must be rejected (no silent fallback to top-level). */
    const char* neg_per_gate_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": { "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0], "route_map": [[0,0,0],[1,1,1]] },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7,
                         "gate_layer": -5 } ]
        }
    })";
    CHECK(load(w, n, n_layers, "v3-neg-pg-gl.gguf", neg_per_gate_json, "hyv4flash").rc < 0);

    const char* zero_per_gate_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": { "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0], "route_map": [[0,0,0],[1,1,1]] },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7,
                         "gate_layer": 0 } ]
        }
    })";
    CHECK(load(w, n, n_layers, "v3-zero-pg-gl.gguf", zero_per_gate_json, "hyv4flash").rc < 0);

    const char* neg_top_gl_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": { "router_layer": 1, "n_routes": 2, "n_experts": 2, "router_bias": [0.0, 0.0], "route_map": [[0,0,0],[1,1,1]] },
        "token_gates": {
            "gate_layer": -5, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7 } ]
        }
    })";
    CHECK(load(w, n, n_layers, "v3-neg-top-gl.gguf", neg_top_gl_json, "hyv4flash").rc < 0);

    /* CAST v4 exact geodesic_cosine_clamp mode parses and packs mode_f=3.0f, is_cos=1.0f. */
    const char* geo_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "expert_inject_mode": ["geodesic_cosine_clamp", "additive"],
            "expert_target_cos": [0.35, 0.0]
        },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [
                { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0,
                  "phase_mask": 7, "inject_mode": "geodesic_cosine_clamp", "target_cos": 0.40 }
            ]
        }
    })";
    const Loaded ok_geo = load(w, n, n_layers, "v4-geodesic.gguf", geo_json, "hyv4flash");
    REQUIRE_EQ(ok_geo.rc, RAD_OK);
    CHECK_EQ(ok_geo.cv.cast_expert_mode[0], RAD_STEER_GEODESIC_COS);
    CHECK_NEAR(ok_geo.cv.cast_expert_target[(2 * 2 + 0) * 4 + 0], 3.0f, 1e-6);
    CHECK_NEAR(ok_geo.cv.cast_expert_target[(2 * 2 + 0) * 4 + 1], 0.35f, 1e-6);
    CHECK_NEAR(ok_geo.cv.cast_expert_target[(2 * 2 + 0) * 4 + 2], 1.0f, 1e-6);
    CHECK_NEAR(ok_geo.cv.cast_expert_target[(2 * 2 + 0) * 4 + 3], 1.0f, 1e-6);
    CHECK_EQ(ok_geo.cv.tgate_steer_mode[0], RAD_STEER_GEODESIC_COS);
    CHECK_NEAR(ok_geo.cv.tgate_target[(2 * 1 + 0) * 4 + 0], 1.0f, 1e-6);
    CHECK_NEAR(ok_geo.cv.tgate_target[(2 * 1 + 0) * 4 + 1], 3.0f, 1e-6);
    CHECK_NEAR(ok_geo.cv.tgate_target[(2 * 1 + 0) * 4 + 2], 0.40f, 1e-6);
    CHECK_NEAR(ok_geo.cv.tgate_target[(2 * 1 + 0) * 4 + 3], 1.0f, 1e-6);

    /* Optional cast.ttc_route_mode parses valid modes, preserves control_vector_salt, and rejects invalid/mismatched arrays. */
    const char* rmode_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "route_names": ["code_tech", "code_review"],
            "ttc_route_mode": ["patch", "refine"]
        },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7 } ]
        }
    })";
    const char* rmode_base_json = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "route_names": ["code_tech", "code_review"]
        },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7 } ]
        }
    })";
    const Loaded ok_rm = load(w, n, n_layers, "cast-ttc-rmode.gguf", rmode_json, "hyv4flash");
    const Loaded ok_rm_base = load(w, n, n_layers, "cast-ttc-rmode-base.gguf", rmode_base_json, "hyv4flash");
    REQUIRE_EQ(ok_rm.rc, RAD_OK);
    REQUIRE_EQ(ok_rm_base.rc, RAD_OK);
    CHECK(ok_rm.cv.has_cast_ttc_route_mode());
    REQUIRE_EQ(ok_rm.cv.cast_ttc_route_mode.size(), (size_t)2);
    CHECK(ok_rm.cv.cast_ttc_route_mode[0] == rad::TtcMode::Patch);
    CHECK(ok_rm.cv.cast_ttc_route_mode[1] == rad::TtcMode::Refine);
    /* Host-side TTC mode metadata must NOT invalidate control_vector_salt! */
    CHECK_EQ(rad::control_vector_salt(ok_rm.cv), rad::control_vector_salt(ok_rm_base.cv));

    const char* rmode_bad_len = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "ttc_route_mode": ["patch"]
        },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7 } ]
        }
    })";
    const Loaded bad_len = load(w, n, n_layers, "cast-ttc-rmode-len.gguf", rmode_bad_len, "hyv4flash");
    CHECK(bad_len.rc < 0);
    CHECK(bad_len.err.find("ttc_route_mode") != std::string::npos);

    const char* rmode_bad_val = R"({
        "mode": "cast", "scale": 1.0, "layer_range": [2, 4],
        "cast": {
            "router_layer": 1, "n_routes": 2, "n_experts": 2,
            "router_bias": [0.0, 0.0], "route_map": [[0, 0, 0], [1, 1, 1]],
            "ttc_route_mode": ["patch", "bogus"]
        },
        "token_gates": {
            "gate_layer": 2, "layer_range": [2, 3], "scale": 1.0,
            "gates": [ { "name": "g", "tau_lo": 0.2, "tau_hi": 0.6, "scale": 1.0, "sign": 1.0, "phase_mask": 7 } ]
        }
    })";
    const Loaded bad_val = load(w, n, n_layers, "cast-ttc-rmode-val.gguf", rmode_bad_val, "hyv4flash");
    CHECK(bad_val.rc < 0);
    CHECK(bad_val.err.find("ttc_route_mode") != std::string::npos);
}

RAD_TEST_MAIN()
