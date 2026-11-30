/* shipped_plugins_test.cpp -- the plugins this tree ships, loaded through the engine's loader.
 *
 * rad-avx-check keeps its own copy of the loader's schema comparison, and only rad-kbench and the
 * out-of-tree test load the shipped libraries through the Registry, both slowly. A change to the
 * loader's rules, or to a shipped plugin's schemas or selection key, fails here in milliseconds.
 */
#include "rad_test.h"

#include "plugin/registry.h"
#include "rad_builder.h"

#include <dirent.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace rad;

namespace {

std::string dir_of(const char* sub) { return home() + "/" + sub; }

std::string errors(const Registry& r) {
    std::string s;
    for (const auto& e : r.load_errors()) s += "    " + e + "\n";
    return s;
}

}  /* namespace */

/* The CPU-only engine's kernels: libavx ahead of libref, as `--kernels libavx,libref` orders them.
 * They load with no refusal (the loader refuses two plugins that disagree on an op's schema),
 * libref is the reference and ranks below, and every op libavx serves libref serves too, so a
 * libavx row that declines always has a reference behind it. */
TEST(the_host_kernel_libraries_load_together_through_the_loader) {
    Registry r;
    const int st = r.load_dir(dir_of("kernels"), { "libavx", "libref" });
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the kernel libraries under " + dir_of("kernels"));
    if (!r.load_errors().empty()) fprintf(stderr, "%s", errors(r).c_str());
    CHECK_OK(st);
    CHECK(r.load_errors().empty());
    const Plugin* avx = r.plugin("libavx");
    const Plugin* ref = r.plugin("libref");
    REQUIRE(avx != nullptr && ref != nullptr);
    CHECK(avx->order < ref->order);
    CHECK(ref->reference);
    CHECK(!avx->reference);
    CHECK(avx->n_kernels > 0 && ref->n_kernels > 0);
    std::set<std::string> avx_ops, ref_ops;
    for (const KernelRow& k : r.rows()) {
        if (k.plugin == avx->name) avx_ops.insert(k.info->op);
        if (k.plugin == ref->name) ref_ops.insert(k.info->op);
    }
    int orphans = 0;
    for (const auto& op : avx_ops) {
        if (!ref_ops.count(op)) {
            fprintf(stderr, "    libavx serves '%s' and libref does not\n", op.c_str());
            ++orphans;
        }
        CHECK(r.schema(op) != nullptr);
    }
    CHECK_EQ(orphans, 0);
    CHECK(avx_ops.size() > 50);
    /* Every op has one schema, fixed by the first library to declare it. */
    for (const auto& op : r.op_names()) {
        const Plugin* owner = r.schema_owner(op);
        REQUIRE(owner != nullptr);
        if (avx_ops.count(op)) CHECK_EQ(owner->name, avx->name);
    }
}

/* Every kernel library this tree ships declares each op it shares with another under the same
 * schema. The loader fixes an op's schema from the first library to declare it and refuses a whole
 * later library that disagrees, so one stale declaration (#323: #275 made attn_dense's max_seqlen a
 * capacity in libavx and libr4d, not in libref) stops a server at startup with every op of the
 * refused library gone. Each library is loaded alone here, so every disagreeing op is named with
 * both libraries and the slot that differs, whichever library a server would have loaded first;
 * then the whole set loads together with no refusal. The comparison is the loader's rule (keys,
 * kinds, requiredness, roles, operand roles and optionality; core/plugin/loader.cpp, schema_same),
 * restated so a change to either shows up as a difference between them. */
TEST(every_shipped_kernel_library_declares_a_shared_op_with_one_schema) {
    const std::string dir = dir_of("kernels");
    std::vector<std::string> files;
    if (DIR* d = opendir(dir.c_str())) {
        while (const dirent* e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 3 && n.compare(n.size() - 3, 3, ".so") == 0) files.push_back(n);
        }
        closedir(d);
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) ARTIFACT_MISSING("the kernel libraries under " + dir);

    struct Lib {
        std::string name;
        std::unique_ptr<Registry> reg;
    };
    std::vector<Lib> libs;
    for (const std::string& f : files) {
        auto r = std::make_unique<Registry>();
        r->set_no_device_code(true);
        const int st = r->load_plugin(dir + "/" + f, 0);
        if (!r->load_errors().empty()) fprintf(stderr, "%s", errors(*r).c_str());
        CHECK(st >= 0);
        if (st != 0 || r->plugins().empty()) continue;      /* declined this machine */
        const Plugin& p = r->plugins().front();
        if (p.kind != RAD_PLUGIN_KERNEL || p.n_schemas == 0) continue;
        libs.push_back({ p.name, std::move(r) });
    }
    std::set<std::string> names;
    for (const Lib& l : libs) names.insert(l.name);
    CHECK(names.count("libavx") && names.count("libref"));

    auto kind = [](int k) { return std::string(param_kind_name(k)); };
    auto differ = [&](const RadOpSchema& a, const RadOpSchema& b) -> std::string {
        if (a.n_params != b.n_params)
            return fmt("%d parameters vs %d", a.n_params, b.n_params);
        for (int i = 0; i < a.n_params; ++i) {
            const RadParamSpec& x = a.params[i];
            const RadParamSpec& y = b.params[i];
            const std::string kx = x.key ? x.key : "", ky = y.key ? y.key : "";
            if (kx != ky) return fmt("parameter %d is '%s' vs '%s'", i, kx.c_str(), ky.c_str());
            if (x.type != y.type)
                return fmt("parameter '%s' is %s vs %s", kx.c_str(), kind(x.type).c_str(),
                           kind(y.type).c_str());
            if (x.required != y.required)
                return fmt("parameter '%s' requiredness %d vs %d", kx.c_str(), x.required,
                           y.required);
            if (x.role != y.role)
                return fmt("parameter '%s' has role %d vs %d", kx.c_str(), x.role, y.role);
        }
        if (a.n_operands != b.n_operands)
            return fmt("%d operands vs %d", a.n_operands, b.n_operands);
        for (int i = 0; i < a.n_operands; ++i)
            if (a.operands[i].role != b.operands[i].role ||
                a.operands[i].optional != b.operands[i].optional)
                return fmt("operand %d has a different role or optionality", i);
        return "";
    };

    int shared = 0, disagree = 0;
    for (size_t i = 0; i < libs.size(); ++i) {
        for (size_t j = i + 1; j < libs.size(); ++j) {
            for (const std::string& op : libs[i].reg->op_names()) {
                const RadOpSchema* a = libs[i].reg->schema(op);
                const RadOpSchema* b = libs[j].reg->schema(op);
                if (!a || !b) continue;
                ++shared;
                const std::string why = differ(*a, *b);
                if (why.empty()) continue;
                ++disagree;
                fprintf(stderr, "    op '%s': '%s' and '%s' disagree (%s)\n", op.c_str(),
                        libs[i].name.c_str(), libs[j].name.c_str(), why.c_str());
            }
        }
    }
    CHECK(shared > 50);
    CHECK_EQ(disagree, 0);

    /* The set a server loads: every kernel library at once, refused by nothing. */
    Registry all;
    all.set_no_device_code(true);
    const int st = all.load_dir(dir, {});
    if (!all.load_errors().empty()) fprintf(stderr, "%s", errors(all).c_str());
    CHECK_OK(st);
    CHECK(all.load_errors().empty());
    for (const Lib& l : libs) CHECK(all.plugin(l.name) != nullptr);
}

/* Every shipped architecture plugin loads, exports declare and step, and claims its own
 * (architecture id, quantisation descriptor) pair, the key a container selects it by: two
 * plugins on one pair would make the choice arbitrary. */
TEST(the_shipped_architectures_load_with_distinct_selection_keys) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    if (!r.load_errors().empty()) fprintf(stderr, "%s", errors(r).c_str());
    CHECK_OK(st);
    std::map<std::pair<std::string, std::string>, std::string> keys;
    for (const Plugin& p : r.plugins()) {
        if (p.kind != RAD_PLUGIN_ARCH) continue;
        CHECK(p.arch_declare != nullptr);
        CHECK(p.arch_step != nullptr);
        CHECK(keys.emplace(std::make_pair(p.arch_id, p.arch_quant), p.name).second);
    }
    const std::set<std::pair<std::string, std::string>> want = {
        { "hyv4flash", "" } };
    std::set<std::pair<std::string, std::string>> got;
    for (const auto& [k, name] : keys) got.insert(k);
    if (got != want)
        for (const auto& [k, name] : keys)
            fprintf(stderr, "    %s claims (%s, '%s')\n", name.c_str(), k.first.c_str(),
                    k.second.c_str());
    CHECK(got == want);
}

RAD_TEST_MAIN()

/* libr4d's rows that chain answer 2 to rad_kernel_chain: every chained form of theirs ends its wait
 * in r4d_chain_acquire, which empties the scalar data cache behind the fence, and that is what
 * lets an engine issue their packets without the packet processor's acquire
 * (core/device/aql.cpp, "the acquire of a chained launch"). One row answering 1 keeps the acquire
 * on every chained packet of an engine that loads it, so a row added with a wait of its own shows
 * up here rather than as a slower step. */
TEST(libr4ds_rows_that_chain_acquire_for_themselves) {
#ifndef RAD_TEST_HAS_LIBR4D
    SKIP("this build makes no libr4d");
#endif
    Registry r;
    const int st = r.load_dir(dir_of("kernels"), { "libr4d_hy4flash", "libref" });
    if (!r.plugin("libr4d_hy4flash")) {
        (void)st;
        ARTIFACT_MISSING("libr4d_hy4flash under " + dir_of("kernels"));
    }
    int chained = 0;
    for (const KernelRow& k : r.rows()) {
        if (!k.chain) continue;
        ++chained;
        CHECK(k.chain_fenced);
        if (!k.chain_fenced) fprintf(stderr, "    %s chains and answers 1\n", k.info->name);
    }
    CHECK(chained > 0);
}
