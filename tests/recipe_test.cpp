/* recipe_test.cpp -- the rules rad-convert quantises by (core/format/recipe.h).
 *
 * A recipe decides every weight of a conversion that can take hours, and a rule that matches the
 * wrong weights (or none) shows only when the container is measured afterwards. These cases pin
 * the matching, the order and the two spellings to spec §4.4.
 */
#include "rad_test.h"
#include "format/recipe.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

using namespace rad;

TEST(a_glob_matches_the_whole_name) {
    CHECK(recipe_glob("blk.*.ffn_*_exps.*.weight", "blk.12.ffn_down_exps.511.weight"));
    CHECK(recipe_glob("*", "output.weight"));
    CHECK(recipe_glob("output.weight", "output.weight"));
    CHECK(recipe_glob("blk.?.attn_q.weight", "blk.7.attn_q.weight"));
    CHECK(!recipe_glob("blk.?.attn_q.weight", "blk.17.attn_q.weight"));   /* ? is one character */
    CHECK(recipe_glob("blk.*.weight", "blk.1.2.3.weight"));               /* * crosses dots */
    CHECK(!recipe_glob("blk.*.weight", "blk.1.scale"));
    CHECK(!recipe_glob("output", "output.weight"));                        /* not a prefix match */
    CHECK(recipe_glob("*_exps.*", "blk.0.ffn_gate_up_exps.3.weight"));
    CHECK(recipe_glob("a*b*c", "aXXbYYbZc"));                              /* backtracks */
    CHECK(!recipe_glob("a*b*c", "aXXbYY"));
}

TEST(the_first_rule_that_matches_decides) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("blk.*.ffn_down_exps.*.weight  gptq codes=i4 group=128\n"
                          "blk.*.weight                  rtn  codes=fp8_e4m3 block=128x128\n",
                          "r", &why), RAD_OK);
    const RecipeRule* a = r.match("blk.3.ffn_down_exps.7.weight");
    const RecipeRule* b = r.match("blk.3.attn_q.weight");
    REQUIRE(a && b);
    CHECK_EQ(a->quantizer, std::string("gptq"));
    CHECK_EQ(b->quantizer, std::string("rtn"));
    CHECK(r.match("output.weight") == nullptr);                 /* kept as the checkpoint holds it */
}

TEST(a_command_line_rule_goes_ahead_of_the_file) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_flag("output.weight=rtn:codes=fp8_e4m3,block=128x128,scale=bf16", &why),
               RAD_OK);
    REQUIRE_EQ(r.add_text("* rtn codes=i8 group=128\n", "file", &why), RAD_OK);
    const RecipeRule* m = r.match("output.weight");
    REQUIRE(m != nullptr);
    CHECK_EQ(m->origin, std::string("--quant"));
    CHECK_EQ(m->options.size(), (size_t)3);
    CHECK_EQ(m->options[0].first, std::string("codes"));
    CHECK_EQ(m->options[2].second, std::string("bf16"));
    CHECK_EQ(r.match("blk.0.attn_q.weight")->origin, std::string("file:1"));
}

TEST(comments_and_blank_lines_are_not_rules_and_a_bad_line_is_named) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("# a recipe\n\n   \nout* rtn codes=i8  # trailing\n", "x.recipe", &why),
               RAD_OK);
    CHECK_EQ(r.rules().size(), (size_t)1);
    CHECK_EQ(r.rules()[0].options.size(), (size_t)1);
    CHECK_EQ(r.rules()[0].origin, std::string("x.recipe:4"));

    Recipe bad;
    CHECK_EQ(bad.add_text("a rtn\nlonely\n", "y.recipe", &why), RAD_E_FORMAT);
    CHECK(why.find("y.recipe:2") != std::string::npos);
    CHECK_EQ(bad.add_text("a rtn group\n", "z", &why), RAD_E_FORMAT);   /* not key=value */
    CHECK_EQ(bad.add_text("a rtn k=1 k=2\n", "z", &why), RAD_E_FORMAT); /* given twice */
    CHECK(why.find("twice") != std::string::npos);
    CHECK_EQ(bad.add_flag("noquantiser", &why), RAD_E_FORMAT);
    CHECK_EQ(bad.add_flag("p=:k=v", &why), RAD_E_FORMAT);
}

/* $NAME expands from the environment, so one recipe serves every machine. An unset name is
 * refused: quantising against an empty calibration directory would silently do something else. */
TEST(a_variable_is_the_environments_and_an_unset_one_is_refused) {
    ::setenv("RAD_RECIPE_TEST_DIR", "/data/calib", 1);
    ::unsetenv("RAD_RECIPE_TEST_UNSET");
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_text("* gptq calib=$RAD_RECIPE_TEST_DIR/q38 tag=${RAD_RECIPE_TEST_DIR}x\n",
                          "v", &why), RAD_OK);
    CHECK_EQ(r.rules()[0].options[0].second, std::string("/data/calib/q38"));
    CHECK_EQ(r.rules()[0].options[1].second, std::string("/data/calibx"));
    CHECK_EQ(r.add_text("* gptq calib=$RAD_RECIPE_TEST_UNSET\n", "v", &why), RAD_E_FORMAT);
    CHECK(why.find("RAD_RECIPE_TEST_UNSET") != std::string::npos);
    CHECK_EQ(r.add_text("* gptq calib=${RAD_RECIPE_TEST_DIR\n", "v", &why), RAD_E_FORMAT);
}

/* A container records the options in one canonical spelling, so --reuse compares two
 * conversions by what they asked for, not by how the rule was typed. */
TEST(the_recorded_options_do_not_depend_on_how_they_were_written) {
    Recipe a, b;
    std::string why;
    REQUIRE_EQ(a.add_text("* rtn scale=bf16 codes=i4 group=128\n", "a", &why), RAD_OK);
    REQUIRE_EQ(b.add_flag("*=rtn:group=128,codes=i4,scale=bf16", &why), RAD_OK);
    CHECK_EQ(a.rules()[0].options_text(), b.rules()[0].options_text());
    CHECK_EQ(a.rules()[0].options_text(), std::string("codes=i4,group=128,scale=bf16"));
}

/* The recipe a container carries reads back as the same rules. */
TEST(the_recorded_recipe_reads_back_as_the_same_rules) {
    Recipe r;
    std::string why;
    REQUIRE_EQ(r.add_flag("output.weight=rtn:codes=fp8_e4m3,block=128x128", &why), RAD_OK);
    REQUIRE_EQ(r.add_text("blk.*.weight gptq codes=i4 group=128 damp=0.02\n", "f", &why), RAD_OK);
    Recipe back;
    REQUIRE_EQ(back.add_text(r.text(), "header", &why), RAD_OK);
    REQUIRE_EQ(back.rules().size(), r.rules().size());
    for (size_t i = 0; i < r.rules().size(); ++i) {
        CHECK_EQ(back.rules()[i].pattern, r.rules()[i].pattern);
        CHECK_EQ(back.rules()[i].quantizer, r.rules()[i].quantizer);
        CHECK(back.rules()[i].options == r.rules()[i].options);
    }
}

namespace {
bool has_opt(const RecipeRule* r, const char* k, const char* v) {
    for (const auto& [kk, vv] : r->options)
        if (kk == k && vv == v) return true;
    return false;
}
bool has_key(const RecipeRule* r, const char* k) {
    for (const auto& kv : r->options)
        if (kv.first == k) return true;
    return false;
}
}  /* namespace */

TEST(the_hy4flash_iqr_recipe_trellis_runs_are_whole_on_every_rank) {
    std::string dir = __FILE__;
    dir = dir.substr(0, dir.find_last_of('/')) + "/../data/recipes";
    std::ifstream in(dir + "/hy4-flash-iqr-gptq.recipe");
    REQUIRE(in.good());
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const char* old = std::getenv("CALIB");
    const std::string saved = old ? old : "";
    setenv("CALIB", "/tmp/hy4-calib", 1);
    Recipe r;
    std::string why;
    const int rc = r.add_text(text, "hy4-flash-iqr-gptq.recipe", &why);
    if (old) setenv("CALIB", saved.c_str(), 1);
    else unsetenv("CALIB");
    REQUIRE_EQ(rc, RAD_OK);
    /* rows of one stacked part, whole model: {weight, Hy4-flash sparse / sliding, gpu-mini} */
    struct Geo { int64_t heads, swa_heads, ff, ff_shared, ff_exp; int max_tp; };
    const Geo geos[] = { { 32, 64, 13824, 1536, 1536, 4 },    /* Tencent Hy4-flash */
                         { 32, 64, 1024, 256, 256, 2 } };     /* gpu-mini */
    for (const Geo& g : geos) {
        struct Lin { const char* name; int64_t part_rows[2]; };
        const Lin lins[] = {
            { "blk.1.attn_q_nope.weight", { g.heads * 192, g.swa_heads * 192 } },
            { "blk.1.attn_q_rope.weight", { g.heads * 64, g.swa_heads * 64 } },
            { "blk.1.attn_gate.weight", { g.heads * 256, g.swa_heads * 256 } },
            { "blk.0.ffn_gate_up.weight", { g.ff, g.ff } },
            { "blk.1.ffn_gate_up_shexp.weight", { g.ff_shared, g.ff_shared } },
            { "blk.1.ffn_gate_up_exps.7.weight", { g.ff_exp, g.ff_exp } },
        };
        for (const Lin& l : lins) {
            const RecipeRule* m = r.match(l.name);
            REQUIRE(m != nullptr);
            int64_t run = 0;
            for (const auto& kv : m->options)
                if (kv.first == "tcq_rows") run = std::atoll(kv.second.c_str());
            REQUIRE(run > 0);
            for (int tp = 2; tp <= g.max_tp; tp *= 2)
                for (int64_t rows : l.part_rows) {
                    const bool whole = rows % tp == 0 && (rows / tp) % run == 0;
                    if (!whole)
                        fprintf(stderr, "  %s: %lld rows a part at TP%d cut %lld-row runs\n", l.name,
                                (long long)(rows / tp), tp, (long long)run);
                    CHECK(whole);
                }
        }
    }
}

RAD_TEST_MAIN()
