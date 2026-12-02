"""Tier 2 Boundary, Corner & Negative Graceful-Error E2E tests for Features F1..F9
(>= 5 tests per feature = 45 tests).
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import List

from harness import (
    E2EContext,
    SkipTest,
    TestCase,
    assert_avx_check_passed,
    assert_rad_test_passed,
    assert_rc,
    create_mini_hy4_checkpoint,
    write_byte_bpe_tokenizer,
    write_calib_site_safetensors,
    write_npy_f32,
    write_text,
)
from tier1_cli_r3 import _ensure_shared_mini_rad, _write_basic_yaml


# ---------------------------------------------------------------------------
# F1: rad-info negative & boundary
# ---------------------------------------------------------------------------

def t2_f1_no_args(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    res = ctx.run([str(rad_info)])
    assert_rc(res, 2, "rad-info no args")
    return "rad-info with no args exited 2"


def t2_f1_missing_file(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    res = ctx.run([str(rad_info), str(ctx.scratch_dir / "does_not_exist.rad")])
    assert_rc(res, 1, "rad-info missing file")
    return "rad-info on missing file exited 1"


def t2_f1_corrupt_file(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    cdir = ctx.case_dir("T2-F1-03")
    bad = cdir / "corrupt.rad"
    bad.write_bytes(b"RADF\x00\x01\x02\x03truncated-garbage")
    res = ctx.run([str(rad_info), str(bad)])
    assert_rc(res, 1, "rad-info corrupt file")
    return "rad-info on truncated corrupt file exited 1 cleanly"


def t2_f1_bad_flags(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    rad_path = _ensure_shared_mini_rad(ctx)
    for args in (
        ["--profile", "-1", str(rad_path)],
        ["--profile", "12k", str(rad_path)],
        ["--unknown-flag", str(rad_path)],
    ):
        res = ctx.run([str(rad_info)] + args)
        assert_rc(res, 2, f"rad-info {args}")
    return "rad-info rejected negative/suffix --profile and unknown flag with exit 2"


def t2_f1_extra_positional_and_zero_unref(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    rad_path = _ensure_shared_mini_rad(ctx)
    r_two = ctx.run([str(rad_info), str(rad_path), str(rad_path)])
    assert_rc(r_two, 2, "rad-info two positionals")
    r_unref = ctx.run([str(rad_info), "--unreferenced", "0", str(rad_path)])
    assert_rc(r_unref, 2, "rad-info --unreferenced 0")
    return "rad-info rejected duplicate positional and --unreferenced 0 with exit 2"


# ---------------------------------------------------------------------------
# F2: rad-schemas & ops_doc_check.sh negative & boundary
# ---------------------------------------------------------------------------

def t2_f2_no_args(ctx: E2EContext) -> str:
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    res = ctx.run([str(rad_schemas)])
    assert_rc(res, 2, "rad-schemas no args")
    return "rad-schemas no args exited 2"


def t2_f2_missing_so(ctx: E2EContext) -> str:
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    res = ctx.run([str(rad_schemas), str(ctx.scratch_dir / "missing_plugin.so")])
    assert_rc(res, 1, "rad-schemas missing.so")
    return "rad-schemas on nonexistent .so exited 1"


def t2_f2_non_kernel_plugin(ctx: E2EContext) -> str:
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    arch_so = ctx.require_file(ctx.arch_so("hyv4flash.so"), "hyv4flash.so")
    res = ctx.run([str(rad_schemas), str(arch_so)])
    assert_rc(res, 1, "rad-schemas non-kernel plugin")
    return "rad-schemas rejected arch .so (non-kernel plugin) with exit 1"


def t2_f2_ops_doc_check_bad_args_and_skip(ctx: E2EContext) -> str:
    script = ctx.require_file(ctx.repo_root / "tools" / "ops_doc_check.sh", "ops_doc_check.sh")
    doc = ctx.require_file(ctx.repo_root / "docs" / "OPS.md", "docs/OPS.md")
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    r_args = ctx.run(["bash", str(script), str(doc), str(rad_schemas)])
    assert_rc(r_args, 2, "ops_doc_check.sh < 3 args")
    r_miss = ctx.run(["bash", str(script), str(doc), str(rad_schemas), str(ctx.scratch_dir / "missing.so")])
    assert_rc(r_miss, 77, "ops_doc_check.sh missing plugin")
    return "ops_doc_check.sh returned 2 for <3 args and 77 for missing .so"


def t2_f2_ops_doc_check_mismatch(ctx: E2EContext) -> str:
    script = ctx.require_file(ctx.repo_root / "tools" / "ops_doc_check.sh", "ops_doc_check.sh")
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    cdir = ctx.case_dir("T2-F2-05")
    empty_doc = write_text(cdir / "EMPTY_OPS.md", "# Empty Ops Doc\n")
    res = ctx.run(["bash", str(script), str(empty_doc), str(rad_schemas), str(libref)])
    assert_rc(res, 1, "ops_doc_check.sh mismatch")
    return "ops_doc_check.sh detected undocumented ops with exit 1"


# ---------------------------------------------------------------------------
# F3: rad-avx-check negative & boundary
# ---------------------------------------------------------------------------

def t2_f3_missing_ref(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run([str(avx_check), "--ref", str(ctx.scratch_dir / "missing_ref.so"), "--avx", str(libavx)])
    assert_rc(res, 2, "rad-avx-check missing ref")
    return "rad-avx-check missing --ref exited 2"


def t2_f3_missing_avx(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    res = ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(ctx.scratch_dir / "missing_avx.so")])
    assert_rc(res, 2, "rad-avx-check missing avx")
    return "rad-avx-check missing --avx exited 2"


def t2_f3_level_boundary_clamped(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(libavx), "--op", "rmsnorm", "--level", "99"])
    assert_rc(res, 0, "rad-avx-check --level 99")
    assert "PASS" in res.stdout and "clamped to" in res.stdout and "schemas:" in res.stdout, res.stdout
    return "rad-avx-check --level 99 clamped cleanly and passed"


def t2_f3_nonexistent_op(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(libavx), "--op", "nonexistent_op_xyz"])
    assert_avx_check_passed(res, "rad-avx-check unknown --op", require_checked=False)
    return f"rad-avx-check --op nonexistent_op_xyz exited {res.returncode} without crash"


def t2_f3_non_plugin_so(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    arch_so = ctx.require_file(ctx.arch_so("hyv4flash.so"), "hyv4flash.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run([str(avx_check), "--ref", str(arch_so), "--avx", str(libavx)])
    assert_rc(res, 2, "rad-avx-check non-kernel .so")
    return "rad-avx-check rejected non-kernel .so with exit 2"


# ---------------------------------------------------------------------------
# F4: rad-tokcheck, rad-gbnf-check, rad-chatparse negative & boundary
# ---------------------------------------------------------------------------

def t2_f4_tokcheck_bad_args(ctx: E2EContext) -> str:
    tokcheck = ctx.require_file(ctx.bin("rad-tokcheck"), "rad-tokcheck")
    tok_json = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "nemotron35" / "tokenizer-subset.json",
        "tokenizer-subset.json",
    )
    cdir = ctx.case_dir("T2-F4-01")
    corpus = write_text(cdir / "c.txt", "hello\n")
    for args in (
        [str(tok_json)],
        ["--turns", "-1", str(tok_json), str(corpus)],
        ["--repeat", "0", str(tok_json), str(corpus)],
    ):
        res = ctx.run([str(tokcheck)] + args)
        assert_rc(res, 2, f"rad-tokcheck {args}")
    return "rad-tokcheck rejected <2 args, --turns -1, --repeat 0 with exit 2"


def t2_f4_tokcheck_hf_mismatch(ctx: E2EContext) -> str:
    tokcheck = ctx.require_file(ctx.bin("rad-tokcheck"), "rad-tokcheck")
    cdir = ctx.case_dir("T2-F4-02")
    tok_json = write_byte_bpe_tokenizer(cdir / "tokenizer.json")
    corpus = write_text(cdir / "doc.txt", "ABCD")
    hf_dir = cdir / "hf"
    hf_dir.mkdir(exist_ok=True)
    # Intentionally wrong IDs
    (hf_dir / "doc.txt.ids").write_bytes(struct.pack("<4i", 1, 2, 3, 4))
    res = ctx.run(
        [str(tokcheck), "--no-ref", "--hf-dir", str(hf_dir), "--turns", "1", "--repeat", "1", str(tok_json), str(corpus)]
    )
    assert_rc(res, 1, "rad-tokcheck hf mismatch")
    return "rad-tokcheck detected HF token id mismatch with exit 1"


def t2_f4_gbnf_bad_args(ctx: E2EContext) -> str:
    gbnf = ctx.require_file(ctx.bin("rad-gbnf-check"), "rad-gbnf-check")
    tok_json = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "nemotron35" / "tokenizer-subset.json",
        "tokenizer-subset.json",
    )
    tmpl = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "hy4flash" / "chat_template.jinja",
        "hy4flash chat_template.jinja",
    )
    for args in (
        ["--help"],
        ["--tokenizer", str(tok_json)],
        ["--tokenizer", str(tok_json), "--template", str(tmpl), "--oracle", "bogus"],
    ):
        res = ctx.run([str(gbnf)] + args)
        assert_rc(res, 2, f"rad-gbnf-check {args}")
    return "rad-gbnf-check returned exit 2 for --help, missing --template, invalid --oracle"


def t2_f4_chatparse_bad_args(ctx: E2EContext) -> str:
    chatparse = ctx.require_file(ctx.bin("rad-chatparse"), "rad-chatparse")
    for args in (["--help"], ["--model", "unknown_arch=/nonexistent_e2e_model"]):
        res = ctx.run([str(chatparse)] + args)
        assert_rc(res, 2, f"rad-chatparse {args}")
    return "rad-chatparse returned exit 2 for --help and unknown --model"


def t2_f4_chatparse_render_raw_errors(ctx: E2EContext) -> str:
    chatparse = ctx.require_file(ctx.bin("rad-chatparse"), "rad-chatparse")
    tmpl = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "hy4flash" / "chat_template.jinja",
        "hy4flash chat_template.jinja",
    )
    cdir = ctx.case_dir("T2-F4-05")
    bad_json = write_text(cdir / "bad.json", "{not valid json")
    r_bad = ctx.run([str(chatparse), "--render-raw", str(tmpl), "--context", str(bad_json)])
    assert_rc(r_bad, 2, "rad-chatparse --render-raw invalid JSON")

    refused_ctx = write_text(
        cdir / "refused_effort.json",
        json.dumps(
            {
                "bos_token": "",
                "eos_token": "",
                "reasoning_effort": "max",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        ),
    )
    r_refused = ctx.run([str(chatparse), "--render-raw", str(tmpl), "--context", str(refused_ctx)])
    assert_rc(r_refused, 1, "rad-chatparse --render-raw template error")
    payload = json.loads(r_refused.stdout)
    assert "error" in payload, payload
    return "rad-chatparse --render-raw returned 2 on bad JSON and 1 JSON error on template refusal"


# ---------------------------------------------------------------------------
# F5: rad-convert negative & boundary
# ---------------------------------------------------------------------------

def t2_f5_missing_args(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    r1 = ctx.run([str(rad_convert)])
    assert_rc(r1, 2, "rad-convert no args")
    r2 = ctx.run([str(rad_convert), str(ctx.scratch_dir)])
    assert_rc(r2, 2, "rad-convert missing -o")
    return "rad-convert exited 2 when missing input or -o"


def t2_f5_unset_calib_env_in_recipe(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    cdir = ctx.case_dir("T2-F5-02")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=11)
    env = ctx.build_env(rocr_visible="99", extra={"CALIB": None})
    res = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(cdir / "out.rad"),
            "--recipe",
            str(ctx.recipe("hy4-flash-iqr-gptq.recipe")),
        ],
        env=env,
    )
    assert_rc(res, 2, "rad-convert unset $CALIB")
    return "rad-convert exited 2 when $CALIB unset in recipe"


def t2_f5_bad_quant_flag(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    cdir = ctx.case_dir("T2-F5-03")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=12)
    for qarg in ("badrule_no_equals", "blk.0.*=nonexistent_quantizer"):
        res = ctx.run(
            [str(rad_convert), str(ckpt), "-o", str(cdir / "out.rad"), "--quant", qarg],
            env=ctx.build_env(rocr_visible="99"),
        )
        assert_rc(res, 2, f"rad-convert --quant {qarg}")
    return "rad-convert rejected malformed/unknown --quant with exit 2"


def t2_f5_conflicting_flags(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    cdir = ctx.case_dir("T2-F5-04")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=13)
    rad_path = _ensure_shared_mini_rad(ctx)
    for args in (
        [str(ckpt), "--in-place"],
        [str(ckpt), "-o", str(cdir / "o.rad"), "--reuse", str(rad_path), "--in-place", "--changed", str(cdir / "c.rad")],
        [str(ckpt), "-o", str(cdir / "o2.rad"), "--skeleton", "--lora", f"a={cdir}"],
    ):
        res = ctx.run([str(rad_convert)] + args, env=ctx.build_env(rocr_visible="99"))
        assert_rc(res, 2, f"rad-convert conflict {args}")
    return "rad-convert rejected incompatible flag combinations with exit 2"


def t2_f5_add_vision_and_bad_kvdtype(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    cdir = ctx.case_dir("T2-F5-05")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=14)
    rad_path = _ensure_shared_mini_rad(ctx)
    # LOW-16 caveat: assert returncode == 2 without hardcoding old vs new error message.
    r_vis = ctx.run(
        [str(rad_convert), str(ckpt), "-o", str(cdir / "out.rad"), "--add-vision", str(rad_path)],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(r_vis, 2, "rad-convert --add-vision (LOW-16)")
    r_kv = ctx.run(
        [str(rad_convert), str(ckpt), "-o", str(cdir / "out2.rad"), "--kv-cache-dtype", "fp8_v4"],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(r_kv, 2, "rad-convert --kv-cache-dtype fp8_v4")
    return "rad-convert exited 2 for --add-vision (LOW-16) and --kv-cache-dtype fp8_v4"


# ---------------------------------------------------------------------------
# F6: Calibration & KLD negative & boundary
# ---------------------------------------------------------------------------

def t2_f6_calib_check_missing_stem(ctx: E2EContext) -> str:
    st2gram = ctx.require_file(ctx.repo_root / "tools" / "calib_st2gram.py", "calib_st2gram.py")
    cdir = ctx.case_dir("T2-F6-01")
    in_dir = cdir / "sites"
    write_calib_site_safetensors(in_dir / "s0.safetensors", k=4, rows=8, linears=("blk.0.attn_q_a",))
    weights = write_text(cdir / "weights.txt", "blk.0.attn_q_a\nblk.99.missing_weight\n")
    res = ctx.run([sys.executable, str(st2gram), str(in_dir), "--check", "--weights", str(weights)])
    assert_rc(res, 1, "calib_st2gram.py --check missing stem")
    return "calib_st2gram.py --check exited 1 on missing weight stem"


def t2_f6_calib_bad_triangle_size(ctx: E2EContext) -> str:
    st2gram = ctx.require_file(ctx.repo_root / "tools" / "calib_st2gram.py", "calib_st2gram.py")
    cdir = ctx.case_dir("T2-F6-02")
    in_dir = cdir / "sites"
    write_calib_site_safetensors(
        in_dir / "bad.safetensors",
        k=8,
        rows=16,
        linears=("blk.0.attn_q_a",),
        override_tri_len=3,  # wrong for k=8 (needs 36)
    )
    res = ctx.run([sys.executable, str(st2gram), str(in_dir), "-o", str(cdir / "out")])
    assert res.returncode != 0, "Expected non-zero exit for mismatched hessian_upper size"
    return f"calib_st2gram.py rejected wrong hessian_upper size with exit {res.returncode}"


def t2_f6_kld_no_overwrite(ctx: E2EContext) -> str:
    try:
        import numpy  # noqa: F401
    except ImportError as exc:
        raise SkipTest(f"numpy not installed: {exc}")
    kld_py = ctx.require_file(ctx.repo_root / "tools" / "hf_logits_to_kld.py", "hf_logits_to_kld.py")
    cdir = ctx.case_dir("T2-F6-03")
    V = 20
    ids = [0, 1, 2]
    write_npy_f32(cdir / "doc0.npy", [[0.1 * c for c in range(V)] for _ in ids])
    docs = write_text(cdir / "docs.jsonl", json.dumps({"ids": ids}) + "\n")
    out = cdir / "ref"
    r1 = ctx.run([sys.executable, str(kld_py), str(out), "--docs", str(docs), "--logits-dir", str(cdir)])
    assert_rc(r1, 0, "hf_logits_to_kld initial")
    r2 = ctx.run([sys.executable, str(kld_py), str(out), "--docs", str(docs), "--logits-dir", str(cdir)])
    assert r2.returncode != 0, "hf_logits_to_kld.py overwrote existing kld.json"
    return "hf_logits_to_kld.py refused to overwrite existing kld.json"


def t2_f6_kld_bad_vocab_and_top(ctx: E2EContext) -> str:
    try:
        import numpy  # noqa: F401
    except ImportError as exc:
        raise SkipTest(f"numpy not installed: {exc}")
    kld_py = ctx.require_file(ctx.repo_root / "tools" / "hf_logits_to_kld.py", "hf_logits_to_kld.py")
    cdir = ctx.case_dir("T2-F6-04")
    V = 20
    ids = [0, 1, 2]
    write_npy_f32(cdir / "doc0.npy", [[0.1 * c for c in range(V)] for _ in ids])
    docs = write_text(cdir / "docs.jsonl", json.dumps({"ids": ids}) + "\n")
    r_vocab = ctx.run(
        [sys.executable, str(kld_py), str(cdir / "o1"), "--docs", str(docs), "--logits-dir", str(cdir), "--n-vocab", "60"]
    )
    assert r_vocab.returncode != 0
    r_top = ctx.run(
        [sys.executable, str(kld_py), str(cdir / "o2"), "--docs", str(docs), "--logits-dir", str(cdir), "--top", "9999"]
    )
    assert_rc(r_top, 2, "hf_logits_to_kld --top 9999")
    return "hf_logits_to_kld.py rejected narrow logits and --top 9999"


def t2_f6_radiance_calib_kld_conflicts(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F6-05")
    bad_configs = (
        f"    calib-corpus: {cdir}/c.txt\n    calib-dir: {cdir}/d\n    calib-layers: 2:2\n",
        f"    calib-corpus: {cdir}/c.txt\n",
        f"    calib-corpus: {cdir}/c.txt\n    calib-dir: {cdir}/d\n    kld-ref: {cdir}/k\n",
    )
    for idx, extra in enumerate(bad_configs):
        y = _write_basic_yaml(cdir / f"bad_calib_{idx}.yaml", model_extra=extra)
        res = ctx.run([str(radiance), "--config", str(y), "--check"])
        assert_rc(res, 2, f"radiance bad calib/kld config {idx}")
    return "radiance --check rejected invalid calib-layers, missing calib-dir, and calib+kld conflict"


# ---------------------------------------------------------------------------
# F7: Control Vectors negative & boundary
# ---------------------------------------------------------------------------

def t2_f7_invalid_cvec_mode(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F7-01")
    y = _write_basic_yaml(cdir / "bad_cvec.yaml", model_extra="    control-vector: bogus\n")
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 2, "radiance control-vector: bogus")
    return "radiance --check rejected control-vector: bogus with exit 2"


def t2_f7_variant_when_disabled(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F7-02")
    y = _write_basic_yaml(
        cdir / "disabled_variant.yaml",
        model_extra="    control-vector: disabled\n    control-vector-variant: uncensored\n",
    )
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 2, "radiance variant while disabled")
    return "radiance --check rejected control-vector-variant when disabled"


def t2_f7_variant_colon_and_lora_collision(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F7-03")
    y_colon = _write_basic_yaml(
        cdir / "colon_variant.yaml",
        model_extra="    control-vector: on\n    control-vector-variant: bad:name\n",
    )
    assert_rc(ctx.run([str(radiance), "--config", str(y_colon), "--check"]), 2, "cvec variant colon")

    lora_dir = cdir / "dup"
    lora_dir.mkdir(exist_ok=True)
    y_dup = _write_basic_yaml(
        cdir / "dup_variant.yaml",
        model_extra=(
            f"    lora:\n      - shared_name={lora_dir}\n"
            "    control-vector: on\n"
            "    control-vector-variant: shared_name\n"
        ),
    )
    assert_rc(ctx.run([str(radiance), "--config", str(y_dup), "--check"]), 2, "cvec variant == lora name")
    return "radiance --check rejected colon in variant and variant/lora name collision"


def t2_f7_cvec_test_refusal_cases(ctx: E2EContext) -> str:
    cvec_test = ctx.require_file(ctx.test_bin("cvec_test"), "cvec_test")
    res = ctx.run(
        [
            str(cvec_test),
            "a_vector_for_another_architecture_is_refused",
            "a_vector_of_the_wrong_width_is_refused",
            "a_layer_range_with_a_gap_is_refused",
            "not_a_control_vector_is_refused",
        ],
        env=ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"}),
    )
    assert_rad_test_passed(res, "cvec_test refusal cases")
    return "cvec_test arch/width/gap/kind refusal assertions passed"


def t2_f7_cvec_test_basis_and_range_refusal(ctx: E2EContext) -> str:
    cvec_test = ctx.require_file(ctx.test_bin("cvec_test"), "cvec_test")
    res = ctx.run(
        [
            str(cvec_test),
            "a_malformed_basis_is_refused",
            "a_layer_range_past_the_model_is_refused",
            "a_layer_at_the_models_own_count_is_refused",
        ],
        env=ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"}),
    )
    assert_rad_test_passed(res, "cvec_test basis/range refusal cases")
    return "cvec_test malformed basis and out-of-range layer refusals passed"


# ---------------------------------------------------------------------------
# F8: Vision & Multimodal negative & boundary
# ---------------------------------------------------------------------------

def t2_f8_negative_mm_max_patches(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F8-01")
    y = _write_basic_yaml(cdir / "neg_patches.yaml", model_extra="    mm-max-patches: -1\n")
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 2, "radiance mm-max-patches: -1")
    return "radiance --check rejected numeric mm-max-patches: -1 with exit 2"


def t2_f8_image_min_gt_max(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F8-02")
    y = _write_basic_yaml(
        cdir / "img_bounds.yaml",
        model_extra="    image-min-pixels: 2048\n    image-max-pixels: 1024\n",
    )
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 2, "image-min-pixels > image-max-pixels")
    return "radiance --check rejected image-min-pixels > image-max-pixels"


def t2_f8_video_min_gt_max_frames(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F8-03")
    y = _write_basic_yaml(
        cdir / "vid_frames.yaml",
        model_extra="    video-min-frames: 10\n    video-max-frames: 4\n",
    )
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 2, "video-min-frames > video-max-frames")
    return "radiance --check rejected video-min-frames > video-max-frames"


def t2_f8_invalid_video_fps(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F8-04")
    for fps in ("0", "-1.5"):
        y = _write_basic_yaml(cdir / f"fps_{fps}.yaml", model_extra=f"    video-fps: {fps}\n")
        res = ctx.run([str(radiance), "--config", str(y), "--check"])
        assert_rc(res, 2, f"video-fps: {fps}")
    return "radiance --check rejected video-fps <= 0 with exit 2"


def t2_f8_invalid_tower_placement(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F8-05")
    y = _write_basic_yaml(cdir / "disk_tower.yaml", model_extra="    vision-tower-placement: disk\n")
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 2, "vision-tower-placement: disk")
    return "radiance --check rejected vision-tower-placement: disk with exit 2"


# ---------------------------------------------------------------------------
# F9: radiance CLI / YAML / KV-i8 / LoRA negative & boundary
# ---------------------------------------------------------------------------

def t2_f9_legacy_cli_flags_refused(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    for args in (["--model", "foo.rad"], ["--version"], ["--port", "8000"]):
        res = ctx.run([str(radiance)] + args)
        assert_rc(res, 2, f"radiance {args}")
        assert "YAML" in res.stderr or "--config" in res.stderr, res.stderr
    return "radiance refused legacy CLI flags with exit 2 and YAML hint"


def t2_f9_malformed_or_incomplete_yaml(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F9-02")
    yamls = [
        write_text(cdir / "empty.yaml", ""),
        write_text(cdir / "no_models.yaml", "server:\n  port: 8000\n"),
        write_text(cdir / "unknown_key.yaml", "models:\n  hy4:\n    model: m.rad\n    bogus-opt: 1\n"),
        write_text(cdir / "dup_key.yaml", "models:\n  hy4:\n    model: a.rad\n    model: b.rad\n"),
    ]
    for y in yamls:
        res = ctx.run([str(radiance), "--config", str(y), "--check"])
        assert_rc(res, 2, f"radiance --check {y.name}")
    return "radiance --check rejected empty, no-models, unknown-key, and duplicate-key YAMLs"


def t2_f9_invalid_kv_and_memory_conflict(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F9-03")
    for bad_kv in ("fp8_v4", "k6_v4", "bogus"):
        y = _write_basic_yaml(cdir / f"kv_{bad_kv}.yaml", model_extra=f"    kv-cache-dtype: {bad_kv}\n")
        assert_rc(ctx.run([str(radiance), "--config", str(y), "--check"]), 2, f"kv-cache-dtype {bad_kv}")

    y_mem = _write_basic_yaml(
        cdir / "mem_conflict.yaml",
        memory_extra="  gpu-headroom-mib: 96\n  gpu-memory-mib: 2048\n",
    )
    assert_rc(ctx.run([str(radiance), "--config", str(y_mem), "--check"]), 2, "gpu-memory + gpu-headroom conflict")
    return "radiance --check rejected unsupported kv-cache-dtype & memory conflict"


def t2_f9_invalid_lora_configs(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F9-04")
    d = cdir / "d"
    d.mkdir(exist_ok=True)
    bad_extras = [
        "    lora:\n      - bad_no_equals\n",
        f"    lora:\n      - dup={d}\n      - dup={d}\n",
        "    max-lora-rank: 16\n",
        f"    lora-dir: {cdir}/does_not_exist_lora_dir\n",
    ]
    for idx, extra in enumerate(bad_extras):
        y = _write_basic_yaml(cdir / f"bad_lora_{idx}.yaml", model_extra=extra)
        res = ctx.run([str(radiance), "--config", str(y), "--check"])
        assert_rc(res, 2, f"radiance bad lora {idx}")
    return "radiance --check rejected malformed/duplicate lora, orphan rank, missing lora-dir"


def t2_f9_missing_model_runtime_graceful_error(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T2-F9-05")
    y = _write_basic_yaml(cdir / "missing_model.yaml", model_path=str(cdir / "nonexistent_model.rad"))
    res = ctx.run(
        [str(radiance), "--config", str(y)],
        env=ctx.build_env(rocr_visible="99"),
        timeout=30,
    )
    assert res.returncode != 0, "Expected non-zero exit when model file is missing"
    return f"radiance with missing model exited {res.returncode} gracefully (no crash)"


def get_cases() -> List[TestCase]:
    return [
        # F1
        TestCase("T2-F1-01", 2, "F1", "rad-info with no arguments exits 2", t2_f1_no_args),
        TestCase("T2-F1-02", 2, "F1", "rad-info on nonexistent file exits 1", t2_f1_missing_file),
        TestCase("T2-F1-03", 2, "F1", "rad-info on truncated corrupt file exits 1 cleanly", t2_f1_corrupt_file),
        TestCase("T2-F1-04", 2, "F1", "rad-info rejects negative/suffix --profile and unknown flag", t2_f1_bad_flags),
        TestCase("T2-F1-05", 2, "F1", "rad-info rejects duplicate positional and --unreferenced 0", t2_f1_extra_positional_and_zero_unref),
        # F2
        TestCase("T2-F2-01", 2, "F2", "rad-schemas with no args exits 2", t2_f2_no_args),
        TestCase("T2-F2-02", 2, "F2", "rad-schemas on nonexistent .so exits 1", t2_f2_missing_so),
        TestCase("T2-F2-03", 2, "F2", "rad-schemas rejects non-kernel plugin .so with exit 1", t2_f2_non_kernel_plugin),
        TestCase("T2-F2-04", 2, "F2", "ops_doc_check.sh returns 2 on <3 args and 77 on missing .so", t2_f2_ops_doc_check_bad_args_and_skip),
        TestCase("T2-F2-05", 2, "F2", "ops_doc_check.sh exits 1 on undocumented ops mismatch", t2_f2_ops_doc_check_mismatch),
        # F3
        TestCase("T2-F3-01", 2, "F3", "rad-avx-check with missing --ref exits 2", t2_f3_missing_ref),
        TestCase("T2-F3-02", 2, "F3", "rad-avx-check with missing --avx exits 2", t2_f3_missing_avx),
        TestCase("T2-F3-03", 2, "F3", "rad-avx-check clamps --level 99 boundary without crash", t2_f3_level_boundary_clamped),
        TestCase("T2-F3-04", 2, "F3", "rad-avx-check with unknown --op handles cleanly without crash", t2_f3_nonexistent_op),
        TestCase("T2-F3-05", 2, "F3", "rad-avx-check rejects non-kernel .so with exit 2", t2_f3_non_plugin_so),
        # F4
        TestCase("T2-F4-01", 2, "F4", "rad-tokcheck rejects <2 args, --turns -1, --repeat 0 with exit 2", t2_f4_tokcheck_bad_args),
        TestCase("T2-F4-02", 2, "F4", "rad-tokcheck --hf-dir exits 1 on mismatched .ids", t2_f4_tokcheck_hf_mismatch),
        TestCase("T2-F4-03", 2, "F4", "rad-gbnf-check exits 2 on --help, missing --template, bad --oracle", t2_f4_gbnf_bad_args),
        TestCase("T2-F4-04", 2, "F4", "rad-chatparse exits 2 on --help and unknown --model", t2_f4_chatparse_bad_args),
        TestCase("T2-F4-05", 2, "F4", "rad-chatparse --render-raw handles bad JSON (2) & template error (1)", t2_f4_chatparse_render_raw_errors),
        # F5
        TestCase("T2-F5-01", 2, "F5", "rad-convert exits 2 when missing input or -o", t2_f5_missing_args),
        TestCase("T2-F5-02", 2, "F5", "rad-convert exits 2 when $CALIB is unset in recipe", t2_f5_unset_calib_env_in_recipe),
        TestCase("T2-F5-03", 2, "F5", "rad-convert rejects malformed or unknown --quant rule with exit 2", t2_f5_bad_quant_flag),
        TestCase("T2-F5-04", 2, "F5", "rad-convert rejects mutually exclusive flag combinations", t2_f5_conflicting_flags),
        TestCase("T2-F5-05", 2, "F5", "rad-convert exits 2 for --add-vision (LOW-16) and --kv-cache-dtype fp8_v4", t2_f5_add_vision_and_bad_kvdtype),
        # F6
        TestCase("T2-F6-01", 2, "F6", "calib_st2gram.py --check exits 1 on missing weight stem", t2_f6_calib_check_missing_stem),
        TestCase("T2-F6-02", 2, "F6", "calib_st2gram.py fails cleanly on wrong hessian_upper length", t2_f6_calib_bad_triangle_size),
        TestCase("T2-F6-03", 2, "F6", "hf_logits_to_kld.py refuses to overwrite existing kld.json", t2_f6_kld_no_overwrite),
        TestCase("T2-F6-04", 2, "F6", "hf_logits_to_kld.py refuses narrow logits and --top 9999", t2_f6_kld_bad_vocab_and_top),
        TestCase("T2-F6-05", 2, "F6", "radiance --check rejects invalid calib-layers & calib/kld conflicts", t2_f6_radiance_calib_kld_conflicts),
        # F7
        TestCase("T2-F7-01", 2, "F7", "radiance --check rejects control-vector: bogus with exit 2", t2_f7_invalid_cvec_mode),
        TestCase("T2-F7-02", 2, "F7", "radiance --check rejects control-vector-variant when disabled", t2_f7_variant_when_disabled),
        TestCase("T2-F7-03", 2, "F7", "radiance --check rejects colon in variant & lora name collision", t2_f7_variant_colon_and_lora_collision),
        TestCase("T2-F7-04", 2, "F7", "cvec_test arch, width, gap, and kind refusal cases pass", t2_f7_cvec_test_refusal_cases),
        TestCase("T2-F7-05", 2, "F7", "cvec_test malformed basis and out-of-range layer refusals pass", t2_f7_cvec_test_basis_and_range_refusal),
        # F8
        TestCase("T2-F8-01", 2, "F8", "radiance --check rejects numeric mm-max-patches: -1", t2_f8_negative_mm_max_patches),
        TestCase("T2-F8-02", 2, "F8", "radiance --check rejects image-min-pixels > image-max-pixels", t2_f8_image_min_gt_max),
        TestCase("T2-F8-03", 2, "F8", "radiance --check rejects video-min-frames > video-max-frames", t2_f8_video_min_gt_max_frames),
        TestCase("T2-F8-04", 2, "F8", "radiance --check rejects video-fps <= 0", t2_f8_invalid_video_fps),
        TestCase("T2-F8-05", 2, "F8", "radiance --check rejects vision-tower-placement: disk", t2_f8_invalid_tower_placement),
        # F9
        TestCase("T2-F9-01", 2, "F9", "radiance refuses legacy CLI flags with exit 2 and YAML hint", t2_f9_legacy_cli_flags_refused),
        TestCase("T2-F9-02", 2, "F9", "radiance --check rejects empty, no-models, unknown, duplicate YAMLs", t2_f9_malformed_or_incomplete_yaml),
        TestCase("T2-F9-03", 2, "F9", "radiance --check rejects fp8_v4/bogus kv-dtype & memory conflict", t2_f9_invalid_kv_and_memory_conflict),
        TestCase("T2-F9-04", 2, "F9", "radiance --check rejects malformed/duplicate lora & missing lora-dir", t2_f9_invalid_lora_configs),
        TestCase("T2-F9-05", 2, "F9", "radiance with missing model file exits gracefully without crash", t2_f9_missing_model_runtime_graceful_error),
    ]
