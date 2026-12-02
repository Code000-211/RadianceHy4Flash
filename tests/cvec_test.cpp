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
#include "device/device.h"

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
            const std::string& json = std::string()) {
    const std::string path = radtest::tmp_path(leaf);
    w.write(path);
    if (!json.empty()) {
        const std::string side = path.substr(0, path.find_last_of('.')) + ".json";
        std::ofstream f(side, std::ios::binary | std::ios::trunc);
        f << json;
    }
    Loaded out;
    out.rc = rad::control_vector_load(path, "qwen4exp", n_embd, model_layers, &out.cv, &out.err);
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

/* CAST mode (`mode: "cast"`): tests valid GGUF+JSON loading, device buffer packing/upload/view,
 * and schema validation rejecting OOB route_map expert IDs, negative think_after/min_margin,
 * wrong router_layer/rank, missing router tensors, and malformed layer_range/scale. */
TEST(cast_mode_loads_packs_device_layout_and_validates_schema) {
    const int64_t n = 16, layers = 4, n_routes = 2, n_experts = 3, hc = 4;
    const int64_t hn = hc * n;
    const int64_t rank = hc * n_experts;

    auto make_cast = [&](int64_t router_n_routes, int64_t dir_rank, bool with_router,
                         bool per_stream = true) {
        GgufWriter w;
        w.strs.push_back({ "general.architecture", "controlvector" });
        w.strs.push_back({ "controlvector.model_hint", "hyv4flash" });
        w.ints.push_back({ "controlvector.layer_count", (int32_t) layers });
        if (per_stream) w.ints.push_back({ "controlvector.per_stream", 1 });
        if (with_router) {
            std::vector<float> mu((size_t) (n * hc));
            for (int64_t i = 0; i < (int64_t) mu.size(); ++i) mu[(size_t) i] = 0.01f * (float) (i + 1);
            w.tensors.push_back({ "router.mu", std::move(mu), hc });

            std::vector<float> rw((size_t) (n * hc * router_n_routes));
            for (int64_t i = 0; i < (int64_t) rw.size(); ++i) rw[(size_t) i] = -0.02f * (float) (i + 1);
            w.tensors.push_back({ "router.w", std::move(rw), hc * router_n_routes });
        }
        for (int l = 1; l <= layers; ++l) {
            std::vector<float> d((size_t) (n * dir_rank));
            for (int64_t k = 0; k < dir_rank; ++k)
                for (int64_t i = 0; i < n; ++i)
                    d[(size_t) (k * n + i)] = 0.5f * (float) (l + k) + 0.01f * (float) i;
            w.tensors.push_back({ "direction." + std::to_string(l), std::move(d), dir_rank });
        }
        return w;
    };

    auto load_cast = [&](const GgufWriter& w, const std::string& leaf, const std::string& json) {
        const std::string path = radtest::tmp_path(leaf);
        w.write(path);
        const std::string side = path.substr(0, path.find_last_of('.')) + ".json";
        {
            std::ofstream f(side, std::ios::binary | std::ios::trunc);
            f << json;
        }
        Loaded out;
        out.rc = rad::control_vector_load(path, "hyv4flash", n, 6, &out.cv, &out.err, hc);
        return out;
    };

    const std::string valid_json = R"({
        "mode": "cast",
        "scale": -0.75,
        "layer_range": [1, 4],
        "cast": {
            "router_layer": 2,
            "n_routes": 2,
            "n_experts": 3,
            "think_after": 12,
            "min_margin": 0.25,
            "router_bias": [0.1, -0.2],
            "route_map": [[0, 1, -1], [2, -1, 0]],
            "route_names": ["r0", "r1"]
        }
    })";
    const Loaded ok_cast = load_cast(make_cast(n_routes, rank, true), "cast-valid.gguf", valid_json);
    CHECK_OK(ok_cast.rc);
    CHECK_EQ(ok_cast.cv.mode, (int64_t) RAD_CVEC_MODE_CAST);
    CHECK_EQ(ok_cast.cv.is_cast(), true);
    CHECK_EQ(ok_cast.cv.cast_router_layer, (int64_t) 2);
    CHECK_EQ(ok_cast.cv.cast_n_routes, n_routes);
    CHECK_EQ(ok_cast.cv.cast_n_experts, n_experts);
    CHECK_EQ(ok_cast.cv.cast_think_after, (int64_t) 12);
    CHECK_NEAR(ok_cast.cv.cast_min_margin, 0.25f, 1e-6);
    CHECK_NEAR(ok_cast.cv.user_scale, -0.75f, 1e-6);
    CHECK_EQ(ok_cast.cv.cast_rmap.size(), (size_t) 6);
    CHECK_EQ(ok_cast.cv.cast_rmap[2], -1);
    CHECK_EQ(ok_cast.cv.cast_rmap[3], 2);
    CHECK_EQ(ok_cast.cv.cast_route_names.size(), (size_t) 2);
    CHECK_EQ(ok_cast.cv.cast_router.size(), (size_t) ((1 + n_routes) * hn + n_routes));
    CHECK_NEAR(ok_cast.cv.cast_router[(size_t) ((1 + n_routes) * hn + 0)], 0.1f, 1e-6);
    CHECK_NEAR(ok_cast.cv.cast_router[(size_t) ((1 + n_routes) * hn + 1)], -0.2f, 1e-6);

    /* Salt must differ from ADD mode on identical direction tensors. */
    const Loaded add_same = load_cast(make_cast(n_routes, rank, false), "cast-vs-add.gguf",
                                      R"({"mode":"add","scale":-0.75,"layer_range":[1,4]})");
    CHECK_OK(add_same.rc);
    CHECK(rad::control_vector_salt(ok_cast.cv) != rad::control_vector_salt(add_same.cv));

    /* Verify control_vector_upload + control_vector_view layout packing & seq_route init (-1). */
    const float* d_buf = rad::control_vector_upload(ok_cast.cv, 0);
    CHECK(d_buf != nullptr);
    if (d_buf) {
        const RadControlVector view = rad::control_vector_view(ok_cast.cv, d_buf);
        CHECK_EQ(view.mode, (int64_t) RAD_CVEC_MODE_CAST);
        CHECK_EQ(view.cast_router_layer, (int64_t) 2);
        CHECK_EQ(view.cast_n_routes, n_routes);
        CHECK_EQ(view.cast_n_experts, n_experts);
        CHECK_EQ(view.cast_think_after, (int64_t) 12);
        CHECK_EQ(view.cast_max_slots, rad::kCastMaxSlots);
        CHECK_NEAR(view.cast_min_margin, 0.25f, 1e-6);
        CHECK(view.cast_router != nullptr);
        CHECK(view.cast_rmap != nullptr);
        CHECK(view.cast_seq_route != nullptr);
        CHECK_EQ(((uintptr_t) view.cast_router - (uintptr_t) view.dir) & 63, (uintptr_t) 0);
        CHECK_EQ(((uintptr_t) view.cast_rmap - (uintptr_t) view.dir) & 63, (uintptr_t) 0);
        CHECK_EQ(((uintptr_t) view.cast_seq_route - (uintptr_t) view.dir) & 63, (uintptr_t) 0);

        std::vector<float> got_rt(ok_cast.cv.cast_router.size());
        std::vector<int32_t> got_rm(ok_cast.cv.cast_rmap.size());
        std::vector<int32_t> got_sr((size_t) rad::kCastMaxSlots, 0);
        RadStream st = nullptr;
        CHECK_OK(rad_stream_create(&st, 0));
        CHECK_OK(rad_memcpy_async(got_rt.data(), view.cast_router, got_rt.size() * 4, st));
        CHECK_OK(rad_memcpy_async(got_rm.data(), view.cast_rmap, got_rm.size() * 4, st));
        CHECK_OK(rad_memcpy_async(got_sr.data(), view.cast_seq_route, got_sr.size() * 4, st));
        CHECK_OK(rad_stream_sync(st));
        rad_stream_destroy(st);
        for (size_t i = 0; i < got_rt.size(); ++i) CHECK_EQ(got_rt[i], ok_cast.cv.cast_router[i]);
        for (size_t i = 0; i < got_rm.size(); ++i) CHECK_EQ(got_rm[i], ok_cast.cv.cast_rmap[i]);
        for (int32_t s : got_sr) CHECK_EQ(s, -1);
        rad_dev_free((void*) d_buf, RAD_MEM_DEVICE);
    }

    /* Rejections: OOB route_map expert IDs (99 and -2). */
    const Loaded oob_hi = load_cast(make_cast(n_routes, rank, true), "cast-oob-hi.gguf",
        R"({"mode":"cast","scale":1.0,"layer_range":[1,4],"cast":{"router_layer":2,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,99,-1],[1,2,0]]}})");
    CHECK(oob_hi.rc < 0);
    CHECK(oob_hi.err.find("route_map") != std::string::npos);

    const Loaded oob_lo = load_cast(make_cast(n_routes, rank, true), "cast-oob-lo.gguf",
        R"({"mode":"cast","scale":1.0,"layer_range":[1,4],"cast":{"router_layer":2,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,-2,-1],[1,2,0]]}})");
    CHECK(oob_lo.rc < 0);

    /* Rejections: negative think_after and negative min_margin. */
    const Loaded neg_ta = load_cast(make_cast(n_routes, rank, true), "cast-neg-ta.gguf",
        R"({"mode":"cast","scale":1.0,"layer_range":[1,4],"cast":{"router_layer":2,"n_routes":2,"n_experts":3,"think_after":-5,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,1,-1],[2,1,0]]}})");
    CHECK(neg_ta.rc < 0);

    const Loaded neg_mm = load_cast(make_cast(n_routes, rank, true), "cast-neg-mm.gguf",
        R"({"mode":"cast","scale":1.0,"layer_range":[1,4],"cast":{"router_layer":2,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":-0.1,"router_bias":[0,0],"route_map":[[0,1,-1],[2,1,0]]}})");
    CHECK(neg_mm.rc < 0);

    /* Rejections: wrong router_layer (0 or >= n_model_layers), wrong rank, missing router tensors. */
    const Loaded bad_rl0 = load_cast(make_cast(n_routes, rank, true), "cast-rl0.gguf",
        R"({"mode":"cast","scale":1.0,"layer_range":[1,4],"cast":{"router_layer":0,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,1,-1],[2,1,0]]}})");
    CHECK(bad_rl0.rc < 0);

    const Loaded bad_rl6 = load_cast(make_cast(n_routes, rank, true), "cast-rl6.gguf",
        R"({"mode":"cast","scale":1.0,"layer_range":[1,4],"cast":{"router_layer":6,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,1,-1],[2,1,0]]}})");
    CHECK(bad_rl6.rc < 0);

    const Loaded bad_rank = load_cast(make_cast(n_routes, hc * 2, true), "cast-bad-rank.gguf", valid_json);
    CHECK(bad_rank.rc < 0);

    const Loaded no_router = load_cast(make_cast(n_routes, rank, false), "cast-no-router.gguf", valid_json);
    CHECK(no_router.rc < 0);

    /* Rejections: malformed layer_range and non-finite/non-numeric scale must return RAD_E_FORMAT. */
    const Loaded bad_lr = load_cast(make_cast(n_routes, rank, true), "cast-bad-lr.gguf",
        R"({"mode":"cast","scale":1.0,"layer_range":[1,2,3],"cast":{"router_layer":2,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,1,-1],[2,1,0]]}})");
    CHECK_EQ(bad_lr.rc, (int) RAD_E_FORMAT);

    const Loaded bad_lr_type = load_cast(make_cast(n_routes, rank, true), "cast-bad-lrt.gguf",
        R"({"mode":"cast","scale":1.0,"layer_range":["1","4"],"cast":{"router_layer":2,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,1,-1],[2,1,0]]}})");
    CHECK_EQ(bad_lr_type.rc, (int) RAD_E_FORMAT);

    const Loaded bad_scale = load_cast(make_cast(n_routes, rank, true), "cast-bad-scale.gguf",
        R"({"mode":"cast","scale":"not_a_number","layer_range":[1,4],"cast":{"router_layer":2,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,1,-1],[2,1,0]]}})");
    CHECK_EQ(bad_scale.rc, (int) RAD_E_FORMAT);

    const Loaded inf_scale = load_cast(make_cast(n_routes, rank, true), "cast-inf-scale.gguf",
        R"({"mode":"cast","scale":1e309,"layer_range":[1,4],"cast":{"router_layer":2,"n_routes":2,"n_experts":3,"think_after":0,"min_margin":0.0,"router_bias":[0,0],"route_map":[[0,1,-1],[2,1,0]]}})");
    CHECK_EQ(inf_scale.rc, (int) RAD_E_FORMAT);
}

RAD_TEST_MAIN()
