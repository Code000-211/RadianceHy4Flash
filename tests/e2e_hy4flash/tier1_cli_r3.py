"""Tier 1 Happy-Path E2E tests for Features F1..F9 (>= 5 tests per feature = 45 tests)."""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import List

from harness import (
    E2EContext,
    SkipTest,
    TestCase,
    assert_avx_check_passed,
    assert_ops_doc_check_passed,
    assert_rad_test_passed,
    assert_rc,
    create_mini_hy4_checkpoint,
    write_byte_bpe_tokenizer,
    write_calib_site_safetensors,
    write_cvec_gguf,
    write_engram_add_safetensors,
    write_npy_f32,
    write_text,
)


def _ensure_shared_mini_rad(ctx: E2EContext) -> Path:
    rad_path = ctx.scratch_dir / "shared_mini_hy4.rad"
    if rad_path.exists():
        return rad_path
    ckpt = ctx.scratch_dir / "shared_mini_ckpt"
    if not (ckpt / "model.safetensors").exists():
        create_mini_hy4_checkpoint(ckpt, seed=4, dfly_cfg=True)
    convert_bin = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    env = ctx.build_env(rocr_visible="99")
    res = ctx.run(
        [
            str(convert_bin),
            str(ckpt),
            "-o",
            str(rad_path),
            "--recipe",
            str(ctx.recipe("hy4-flash-bf16.recipe")),
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=env,
        timeout=120,
    )
    assert_rc(res, 0, "shared mini.rad creation")
    ctx.require_file(rad_path, "shared_mini_hy4.rad")
    return rad_path


def _write_basic_yaml(
    path: Path,
    model_path: str = "/nonexistent/model.rad",
    *,
    model_extra: str = "",
    server_extra: str = "",
    memory_extra: str = "  gpu-headroom-mib: 96\n",
    top_extra: str = "",
) -> Path:
    body = (
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 18000\n"
        f"{server_extra}"
        "memory:\n"
        f"{memory_extra}"
        f"{top_extra}"
        "models:\n"
        "  hy4:\n"
        f"    model: {model_path}\n"
        f"{model_extra}"
    )
    return write_text(path, body)


# ---------------------------------------------------------------------------
# F1: rad-info
# ---------------------------------------------------------------------------

def t1_f1_help(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    res = ctx.run([str(rad_info), "--help"])
    assert_rc(res, 0, "rad-info --help")
    assert "--plugins" in res.stdout and "rad-info" in res.stdout, res.stdout
    return "rad-info --help printed usage"


def t1_f1_plugins(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    res = ctx.run([str(rad_info), "--plugins", "--home", str(ctx.radiance_home)])
    assert_rc(res, 0, "rad-info --plugins")
    for expected in ("hyv4flash", "libquant", "libref", "libavx"):
        assert expected in res.stdout, f"Missing plugin {expected!r} in:\n{res.stdout}"
    return "rad-info --plugins listed core plugins"


def t1_f1_inspect_container(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    rad_path = _ensure_shared_mini_rad(ctx)
    res_plain = ctx.run([str(rad_info), str(rad_path)])
    assert_rc(res_plain, 0, "rad-info <rad>")
    assert "hyv4flash" in res_plain.stdout, res_plain.stdout
    res_verb = ctx.run([str(rad_info), "-v", str(rad_path)])
    assert_rc(res_verb, 0, "rad-info -v <rad>")
    assert "token_embd.weight" in res_verb.stdout, res_verb.stdout
    return "rad-info & -v inspected mini Hy4 container"


def t1_f1_meta_vocab_recipe(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    rad_path = _ensure_shared_mini_rad(ctx)
    r_meta = ctx.run([str(rad_info), "--meta", str(rad_path)])
    assert_rc(r_meta, 0, "rad-info --meta")
    assert len(r_meta.stdout.strip()) > 0
    r_vocab = ctx.run([str(rad_info), "--vocab", str(rad_path)])
    assert_rc(r_vocab, 0, "rad-info --vocab")
    r_rec = ctx.run([str(rad_info), "--recipe", str(rad_path)])
    assert_rc(r_rec, 0, "rad-info --recipe")
    assert "engram_table" in r_rec.stdout or "recipe" in r_rec.stdout.lower(), r_rec.stdout
    return "rad-info --meta, --vocab, --recipe succeeded"


def t1_f1_profile_planes_unref(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    rad_path = _ensure_shared_mini_rad(ctx)
    r_prof = ctx.run([str(rad_info), "--profile", "5", str(rad_path)])
    assert_rc(r_prof, 0, "rad-info --profile 5")
    r_planes = ctx.run([str(rad_info), "--planes", "blk.0.*", str(rad_path)])
    assert_rc(r_planes, 0, "rad-info --planes blk.0.*")
    assert "blk.0." in r_planes.stdout, r_planes.stdout
    r_unref = ctx.run([str(rad_info), "--unreferenced", "1", str(rad_path)])
    assert_rc(r_unref, 0, "rad-info --unreferenced 1")
    return "rad-info --profile, --planes, --unreferenced succeeded"


# ---------------------------------------------------------------------------
# F2: rad-schemas & ops_doc_check.sh
# ---------------------------------------------------------------------------

def t1_f2_help(ctx: E2EContext) -> str:
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    res = ctx.run([str(rad_schemas), "--help"])
    assert_rc(res, 0, "rad-schemas --help")
    assert "rad-schemas" in res.stdout, res.stdout
    return "rad-schemas --help exited 0"


def t1_f2_single_libref(ctx: E2EContext) -> str:
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    res = ctx.run([str(rad_schemas), str(libref)])
    assert_rc(res, 0, "rad-schemas libref.so")
    assert "libref --" in res.stdout and "ops" in res.stdout, res.stdout
    return "rad-schemas printed libref op schemas"


def t1_f2_diff_libref_libavx(ctx: E2EContext) -> str:
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run([str(rad_schemas), str(libref), str(libavx)])
    assert_rc(res, 0, "rad-schemas libref libavx")
    assert "0 disagree." in res.stdout, res.stdout
    return "rad-schemas libref vs libavx: 0 disagree"


def t1_f2_ops_doc_check_host(ctx: E2EContext) -> str:
    script = ctx.require_file(ctx.repo_root / "tools" / "ops_doc_check.sh", "ops_doc_check.sh")
    doc = ctx.require_file(ctx.repo_root / "docs" / "OPS.md", "docs/OPS.md")
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run(["bash", str(script), str(doc), str(rad_schemas), str(libref), str(libavx)])
    assert_ops_doc_check_passed(res, "ops_doc_check.sh libref libavx")
    return "ops_doc_check.sh matched docs/OPS.md for libref + libavx"


def t1_f2_diff_all_available_plugins(ctx: E2EContext) -> str:
    script = ctx.require_file(ctx.repo_root / "tools" / "ops_doc_check.sh", "ops_doc_check.sh")
    doc = ctx.require_file(ctx.repo_root / "docs" / "OPS.md", "docs/OPS.md")
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    plugins = [
        ctx.require_file(ctx.kernel_so("libref.so"), "libref.so"),
        ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so"),
        ctx.require_file(ctx.kernel_so("spechub.so"), "spechub.so"),
    ]
    r4d = ctx.kernel_so("libr4d_hy4flash.so")
    if r4d.exists():
        plugins.append(r4d)
    res_diff = ctx.run([str(rad_schemas)] + [str(p) for p in plugins])
    assert_rc(res_diff, 0, "rad-schemas multi-plugin diff")
    assert "0 disagree." in res_diff.stdout, res_diff.stdout
    res_doc = ctx.run(["bash", str(script), str(doc), str(rad_schemas)] + [str(p) for p in plugins])
    assert_ops_doc_check_passed(res_doc, "ops_doc_check.sh multi-plugin")
    return f"rad-schemas & ops_doc_check passed across {len(plugins)} plugins"


# ---------------------------------------------------------------------------
# F3: rad-avx-check & rad-avx-bench
# ---------------------------------------------------------------------------

def t1_f3_help(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    res = ctx.run([str(avx_check), "--help"])
    assert_rc(res, 0, "rad-avx-check --help")
    assert "--ref" in res.stdout and "--avx" in res.stdout, res.stdout
    return "rad-avx-check --help printed usage"


def t1_f3_op_rmsnorm(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(libavx), "--op", "rmsnorm", "--threads", "2"])
    assert_avx_check_passed(res, "rad-avx-check rmsnorm")
    return "rad-avx-check --op rmsnorm --threads 2 passed"


def t1_f3_op_cast_scalar(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(libavx), "--op", "cast", "--level", "0", "-v"])
    assert_avx_check_passed(res, "rad-avx-check cast level 0")
    return "rad-avx-check --op cast --level 0 passed"


def t1_f3_full_suite(ctx: E2EContext) -> str:
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    res = ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(libavx)], timeout=180)
    assert_avx_check_passed(res, "rad-avx-check full")
    return "rad-avx-check full suite passed"


def t1_f3_bench(ctx: E2EContext) -> str:
    avx_bench = ctx.require_file(ctx.kernel_so("rad-avx-bench"), "rad-avx-bench")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    r_help = ctx.run([str(avx_bench), "--help"])
    assert_rc(r_help, 0, "rad-avx-bench --help")
    assert "--ref" in r_help.stdout and "--avx" in r_help.stdout, r_help.stdout
    r_run = ctx.run(
        [str(avx_bench), "--ref", str(libref), "--avx", str(libavx), "--op", "rmsnorm", "--iters", "1", "--m", "1"]
    )
    assert_rc(r_run, 0, "rad-avx-bench rmsnorm")
    assert "per op," in r_run.stdout and "rmsnorm" in r_run.stdout and "GB/s" in r_run.stdout, r_run.stdout
    return "rad-avx-bench --help and micro-bench passed"


# ---------------------------------------------------------------------------
# F4: rad-tokcheck, rad-gbnf-check, rad-chatparse
# ---------------------------------------------------------------------------

def t1_f4_tokcheck_help(ctx: E2EContext) -> str:
    tokcheck = ctx.require_file(ctx.bin("rad-tokcheck"), "rad-tokcheck")
    res = ctx.run([str(tokcheck), "--help"])
    assert_rc(res, 0, "rad-tokcheck --help")
    assert "rad-tokcheck" in res.stdout, res.stdout
    return "rad-tokcheck --help exited 0"


def t1_f4_tokcheck_subset(ctx: E2EContext) -> str:
    tokcheck = ctx.require_file(ctx.bin("rad-tokcheck"), "rad-tokcheck")
    tok_json = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "nemotron35" / "tokenizer-subset.json",
        "tokenizer-subset.json",
    )
    cdir = ctx.case_dir("T1-F4-02")
    corpus = write_text(cdir / "sample.txt", "Hello world! Testing tokenizer parity 123.\nSecond line.\n")
    res = ctx.run([str(tokcheck), "--turns", "4", "--repeat", "1", str(tok_json), str(corpus)])
    assert_rc(res, 0, "rad-tokcheck subset")
    assert "reference  identical" in res.stdout and "0 difference(s)" in res.stdout, res.stdout
    return "rad-tokcheck passed on nemotron35 subset"


def t1_f4_tokcheck_hf_dir(ctx: E2EContext) -> str:
    tokcheck = ctx.require_file(ctx.bin("rad-tokcheck"), "rad-tokcheck")
    cdir = ctx.case_dir("T1-F4-03")
    tok_json = write_byte_bpe_tokenizer(cdir / "tokenizer.json")
    text = "ABC123!"
    corpus = write_text(cdir / "doc.txt", text)
    hf_dir = cdir / "hf"
    hf_dir.mkdir(exist_ok=True)
    # Byte-level BPE with no merges encodes ASCII byte b -> token id b
    ids = [ord(ch) for ch in text]
    (hf_dir / "doc.txt.ids").write_bytes(struct.pack(f"<{len(ids)}i", *ids))
    res = ctx.run(
        [str(tokcheck), "--no-ref", "--hf-dir", str(hf_dir), "--turns", "2", "--repeat", "1", str(tok_json), str(corpus)]
    )
    assert_rc(res, 0, "rad-tokcheck --hf-dir")
    assert (
        "huggingface identical" in res.stdout
        and "1 file(s) checked against huggingface; 0 difference(s)" in res.stdout
    ), res.stdout
    return "rad-tokcheck --hf-dir matched deterministic byte-level .ids"


def t1_f4_gbnf_check(ctx: E2EContext) -> str:
    gbnf = ctx.require_file(ctx.bin("rad-gbnf-check"), "rad-gbnf-check")
    tok_json = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "nemotron35" / "tokenizer-subset.json",
        "tokenizer-subset.json",
    )
    tmpl = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "hy4flash" / "chat_template.jinja",
        "hy4flash chat_template.jinja",
    )
    res = ctx.run(
        [
            str(gbnf),
            "--tokenizer",
            str(tok_json),
            "--template",
            str(tmpl),
            "--walks",
            "1",
            "--walk-steps",
            "10",
            "--passes",
            "1",
            "--oracle",
            "cold",
        ]
    )
    assert_rc(res, 0, "rad-gbnf-check")
    assert "== all grammars" in res.stdout and "0 mismatches" in res.stdout, res.stdout
    return "rad-gbnf-check passed with 0 oracle mismatches"


def t1_f4_chatparse_render_raw(ctx: E2EContext) -> str:
    chatparse = ctx.require_file(ctx.bin("rad-chatparse"), "rad-chatparse")
    tmpl = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "hy4flash" / "chat_template.jinja",
        "hy4flash chat_template.jinja",
    )
    cdir = ctx.case_dir("T1-F4-05")
    ctx_json = write_text(
        cdir / "ctx.json",
        json.dumps(
            {
                "bos_token": "<｜hy_start:opensource｜>",
                "eos_token": "<｜hy_end:opensource｜>",
                "add_generation_prompt": True,
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "What is 2+2?"},
                ],
            }
        ),
    )
    res = ctx.run([str(chatparse), "--render-raw", str(tmpl), "--context", str(ctx_json)])
    assert_rc(res, 0, "rad-chatparse --render-raw")
    payload = json.loads(res.stdout)
    assert "prompt" in payload and "What is 2+2?" in payload["prompt"], payload
    return "rad-chatparse --render-raw rendered Hy4 chat template"


# ---------------------------------------------------------------------------
# F5: rad-convert, recipes, codebooks
# ---------------------------------------------------------------------------

def t1_f5_help_and_list_quantizers(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    r_help = ctx.run([str(rad_convert), "--help"])
    assert_rc(r_help, 0, "rad-convert --help")
    r_list = ctx.run([str(rad_convert), "--list-quantizers"])
    assert_rc(r_list, 0, "rad-convert --list-quantizers")
    for qname in ("rtn", "gptq", "awq", "import"):
        assert qname in r_list.stdout, f"Missing quantizer {qname} in:\n{r_list.stdout}"
    return "rad-convert --help & --list-quantizers succeeded"


def t1_f5_plan_only(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    cdir = ctx.case_dir("T1-F5-02")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=5)
    out = cdir / "should_not_exist.rad"
    res = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out),
            "--plan-only",
            "--recipe",
            str(ctx.recipe("hy4-flash-bf16.recipe")),
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(res, 0, "rad-convert --plan-only")
    assert "--plan-only:" in (res.stdout + res.stderr), res.stdout + res.stderr
    assert not out.exists(), "--plan-only unexpectedly created output .rad"
    return "rad-convert --plan-only planned conversion without writing output"


def t1_f5_convert_bf16_recipe(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    cdir = ctx.case_dir("T1-F5-03")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=6)
    out = cdir / "hy4_bf16.rad"
    res = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out),
            "--recipe",
            str(ctx.recipe("hy4-flash-bf16.recipe")),
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(res, 0, "rad-convert bf16 recipe")
    assert out.is_file() and out.stat().st_size > 0
    r_info = ctx.run([str(rad_info), str(out)])
    assert_rc(r_info, 0, "rad-info converted bf16.rad")
    assert "hyv4flash" in r_info.stdout, r_info.stdout
    return "rad-convert hy4-flash-bf16.recipe produced valid .rad"


def t1_f5_convert_i8_with_add(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    cdir = ctx.case_dir("T1-F5-04")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=7)
    add_st = write_engram_add_safetensors(cdir / "engram-tables.safetensors")
    out = cdir / "hy4_i8.rad"
    res = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out),
            "--add",
            str(add_st),
            "--recipe",
            str(ctx.recipe("hy4-flash-i8.recipe")),
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(res, 0, "rad-convert i8 recipe + --add")
    r_info = ctx.run([str(rad_info), "-v", str(out)])
    assert_rc(r_info, 0, "rad-info i8.rad")
    assert "blk.1.engram_mult" in r_info.stdout, r_info.stdout
    return "rad-convert hy4-flash-i8.recipe + --add engram tables passed"


def t1_f5_convert_w4_skeleton_and_codebooks(ctx: E2EContext) -> str:
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    cdir = ctx.case_dir("T1-F5-05")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=8)
    out_w4 = cdir / "hy4_w4.rad"
    r_w4 = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out_w4),
            "--recipe",
            str(ctx.recipe("hy4-flash-w4nl64-rtn.recipe")),
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(r_w4, 0, "rad-convert w4nl64 recipe")
    assert "wrote " in (r_w4.stdout + r_w4.stderr) and out_w4.is_file() and out_w4.stat().st_size > 0
    out_skel = cdir / "hy4_skel.rad"
    r_skel = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out_skel),
            "--skeleton",
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(r_skel, 0, "rad-convert --skeleton")
    assert "wrote " in (r_skel.stdout + r_skel.stderr) and out_skel.is_file() and out_skel.stat().st_size > 0
    for cb in ("iqr-scalar.txt", "iqr-vq2-4x256.txt", "iqr-tcq-L12-k2.txt"):
        p = ctx.require_file(ctx.codebook(cb), cb)
        assert p.stat().st_size > 0
    return "rad-convert w4nl64-rtn + --skeleton + codebook assets verified"


# ---------------------------------------------------------------------------
# F6: Calibration & KLD Toolchain
# ---------------------------------------------------------------------------

def t1_f6_tools_help(ctx: E2EContext) -> str:
    st2gram = ctx.require_file(ctx.repo_root / "tools" / "calib_st2gram.py", "calib_st2gram.py")
    kld_py = ctx.require_file(ctx.repo_root / "tools" / "hf_logits_to_kld.py", "hf_logits_to_kld.py")
    r1 = ctx.run([sys.executable, str(st2gram), "--help"])
    assert_rc(r1, 0, "calib_st2gram.py --help")
    r2 = ctx.run([sys.executable, str(kld_py), "--help"])
    assert_rc(r2, 0, "hf_logits_to_kld.py --help")
    return "calib_st2gram.py & hf_logits_to_kld.py --help exited 0"


def t1_f6_calib_st2gram_convert(ctx: E2EContext) -> str:
    st2gram = ctx.require_file(ctx.repo_root / "tools" / "calib_st2gram.py", "calib_st2gram.py")
    cdir = ctx.case_dir("T1-F6-02")
    in_dir = cdir / "sites"
    out_dir = cdir / "grams"
    write_calib_site_safetensors(
        in_dir / "site0.safetensors",
        k=8,
        rows=128,
        domain=1,
        linears=("blk.0.attn_q_a", "blk.0.ffn_gate_up"),
    )
    res = ctx.run([sys.executable, str(st2gram), str(in_dir), "-o", str(out_dir)])
    assert_rc(res, 0, "calib_st2gram.py convert")
    g1 = out_dir / "gram.r0.blk.0.attn_q_a.bin"
    g2 = out_dir / "gram.r0.blk.0.ffn_gate_up.bin"
    assert g1.is_file() and g2.is_file()
    raw = g1.read_bytes()
    assert raw[:8] == b"RADGRAM2", raw[:8]
    k, rank, rows, domain, _ = struct.unpack("<IIQII", raw[8:32])
    assert (k, rank, rows, domain) == (8, 0, 128, 1), (k, rank, rows, domain)
    assert len(raw) == 32 + 8 * 8 * 4
    assert os.stat(g1).st_ino == os.stat(g2).st_ino, "Expected hard-linked gram files"
    return "calib_st2gram.py generated valid RADGRAM2 hard-linked grams"


def t1_f6_calib_st2gram_check(ctx: E2EContext) -> str:
    st2gram = ctx.require_file(ctx.repo_root / "tools" / "calib_st2gram.py", "calib_st2gram.py")
    cdir = ctx.case_dir("T1-F6-03")
    in_dir = cdir / "sites"
    write_calib_site_safetensors(
        in_dir / "site0.safetensors",
        k=4,
        rows=16,
        linears=("blk.0.attn_q_a", "blk.0.attn_gate"),
    )
    weights = write_text(cdir / "weights.txt", "blk.0.attn_q_a\nblk.0.attn_gate\n")
    res = ctx.run([sys.executable, str(st2gram), str(in_dir), "--check", "--weights", str(weights)])
    assert_rc(res, 0, "calib_st2gram.py --check")
    assert "0 weight(s) without a Gram" in res.stdout, res.stdout
    return "calib_st2gram.py --check matched all stems"


def t1_f6_hf_logits_to_kld(ctx: E2EContext) -> str:
    try:
        import numpy  # noqa: F401
    except ImportError as exc:
        raise SkipTest(f"numpy not installed: {exc}")
    kld_py = ctx.require_file(ctx.repo_root / "tools" / "hf_logits_to_kld.py", "hf_logits_to_kld.py")
    cdir = ctx.case_dir("T1-F6-04")
    V = 16
    ids = [1, 3, 5, 7, 9]
    logits = [[float((r + c) % 5) * 0.25 for c in range(V)] for r in range(len(ids))]
    write_npy_f32(cdir / "doc0.npy", logits)
    docs_file = write_text(cdir / "docs.jsonl", json.dumps({"ids": ids, "source": "d0"}) + "\n")
    out0 = cdir / "kld_full"
    r_full = ctx.run([sys.executable, str(kld_py), str(out0), "--docs", str(docs_file), "--logits-dir", str(cdir), "--top", "0"])
    assert_rc(r_full, 0, "hf_logits_to_kld.py --top 0")
    man0 = json.loads((out0 / "kld.json").read_text(encoding="utf-8"))
    assert man0["format"] == "radiance-kld-1" and man0["n_vocab"] == V and man0["rows"] == 4
    assert (out0 / "logp.f16").is_file()

    out6 = cdir / "kld_top6"
    r_top = ctx.run([sys.executable, str(kld_py), str(out6), "--docs", str(docs_file), "--logits-dir", str(cdir), "--top", "6"])
    assert_rc(r_top, 0, "hf_logits_to_kld.py --top 6")
    man6 = json.loads((out6 / "kld.json").read_text(encoding="utf-8"))
    assert man6["format"] == "radiance-kld-top-1" and man6["top"] == 6 and not (out6 / "logp.f16").exists()
    return "hf_logits_to_kld.py produced valid full & top-6 KLD references"


def t1_f6_radiance_calib_kld_yaml(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F6-05")
    y_calib = _write_basic_yaml(
        cdir / "calib.yaml",
        model_extra=(
            f"    calib-corpus: {cdir}/corpus.txt\n"
            f"    calib-dir: {cdir}/calib_out\n"
            "    calib-layers: 0:2\n"
        ),
    )
    r1 = ctx.run([str(radiance), "--config", str(y_calib), "--check"])
    assert_rc(r1, 0, "radiance --check calib YAML")
    assert "model hy4 =" in (r1.stdout + r1.stderr) and "tp 1" in (r1.stdout + r1.stderr), r1.stdout + r1.stderr

    y_kld = _write_basic_yaml(
        cdir / "kld.yaml",
        model_extra=(
            f"    kld-record: {cdir}/kld_out\n"
            f"    kld-corpus: {cdir}/corpus.txt\n"
            "    kld-top: 16\n"
        ),
    )
    r2 = ctx.run([str(radiance), "--config", str(y_kld), "--check"])
    assert_rc(r2, 0, "radiance --check kld YAML")
    assert "model hy4 =" in (r2.stdout + r2.stderr) and "tp 1" in (r2.stdout + r2.stderr), r2.stdout + r2.stderr
    return "radiance --check accepted valid calib-* and kld-* YAML configs"


# ---------------------------------------------------------------------------
# F7: Control Vectors
# ---------------------------------------------------------------------------

def t1_f7_inspect_repo_vector(ctx: E2EContext) -> str:
    gguf = ctx.require_file(ctx.repo_root / "data" / "vectors" / "hyv4flash-control-vector.gguf", "cvec gguf")
    js = ctx.require_file(ctx.repo_root / "data" / "vectors" / "hyv4flash-control-vector.json", "cvec json")
    head = gguf.read_bytes()[:8]
    assert head[:4] == b"GGUF", head[:4]
    version = struct.unpack("<I", head[4:8])[0]
    assert version == 3, version
    meta = json.loads(js.read_text(encoding="utf-8"))
    assert meta["mode"] == "project" and meta["per_stream"] is True and meta["layer_range"] == [1, 41], meta
    return "Verified shipped hyv4flash-control-vector GGUF v3 & JSON metadata"


def t1_f7_yaml_on_variant(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F7-02")
    y = _write_basic_yaml(
        cdir / "cvec_on.yaml",
        model_extra="    control-vector: on\n    control-vector-variant: uncensored\n",
    )
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 0, "radiance --check cvec on+variant")
    combined = res.stdout + res.stderr
    assert "model hy4 =" in combined and "tp 1" in combined, combined
    return "radiance --check accepted control-vector: on + variant"


def t1_f7_yaml_off_disabled(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F7-03")
    for mode in ("off", "disabled"):
        y = _write_basic_yaml(cdir / f"cvec_{mode}.yaml", model_extra=f"    control-vector: {mode}\n")
        res = ctx.run([str(radiance), "--config", str(y), "--check"])
        assert_rc(res, 0, f"radiance --check cvec {mode}")
        combined = res.stdout + res.stderr
        assert "model hy4 =" in combined and "tp 1" in combined, combined
    return "radiance --check accepted control-vector: off and disabled"


def t1_f7_synthetic_gguf_and_cvec_test(ctx: E2EContext) -> str:
    cvec_test = ctx.require_file(ctx.test_bin("cvec_test"), "cvec_test")
    cdir = ctx.case_dir("T1-F7-04")
    p_proj = write_cvec_gguf(
        cdir / "proj.gguf",
        n_embd=32,
        layers=3,
        rank=4,
        per_stream=True,
        json_sidecar=json.dumps({"mode": "project", "scale": 1.0, "layer_range": [1, 3]}),
    )
    p_add = write_cvec_gguf(
        cdir / "add.gguf",
        n_embd=32,
        layers=3,
        rank=4,
        per_stream=True,
        json_sidecar=json.dumps({"mode": "add", "scale": -0.5, "layer_range": [1, 3]}),
    )
    p_cast = write_cvec_gguf(
        cdir / "cast.gguf",
        n_embd=32,
        layers=3,
        rank=4,
        per_stream=True,
        cast_routes=2,
        json_sidecar=json.dumps(
            {
                "mode": "cast",
                "scale": 1.0,
                "layer_range": [1, 3],
                "cast": {
                    "router_layer": 1,
                    "n_routes": 2,
                    "n_experts": 1,
                    "router_bias": [0.0, 0.1],
                    "route_map": [[0, 0, 0], [1, 1, 1]],
                },
            }
        ),
    )
    for p in (p_proj, p_add, p_cast):
        assert p.read_bytes()[:4] == b"GGUF" and p.with_suffix(".json").is_file()
    res = ctx.run([str(cvec_test)], env=ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"}))
    assert_rad_test_passed(res, "cvec_test")
    return "cvec_test passed and project/add/cast GGUFs generated"


def t1_f7_cvec_add_and_rank_k_cases(ctx: E2EContext) -> str:
    cvec_test = ctx.require_file(ctx.test_bin("cvec_test"), "cvec_test")
    res = ctx.run(
        [
            str(cvec_test),
            "additive_mode_preserves_raw_values_negative_scales_and_distinct_salt",
            "a_rank_k_basis_loads_in_order_with_the_package_scale",
        ],
        env=ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"}),
    )
    assert_rad_test_passed(res, "cvec_test filtered add+rank_k")
    return "cvec_test additive & rank-k basis cases passed"


# ---------------------------------------------------------------------------
# F8: Vision & Multimodal
# ---------------------------------------------------------------------------

def t1_f8_yaml_mm_patches_and_placement(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F8-01")
    for idx, extra in enumerate(
        (
            "    mm-max-patches: auto\n    vision-tower-placement: vram\n",
            "    mm-max-patches: 16384\n    vision-tower-placement: ram\n",
            "    mm-max-patches: 0\n",
        )
    ):
        y = _write_basic_yaml(cdir / f"mm_{idx}.yaml", model_extra=extra)
        res = ctx.run([str(radiance), "--config", str(y), "--check"])
        assert_rc(res, 0, f"radiance --check mm config {idx}")
        combined = res.stdout + res.stderr
        assert "model hy4 =" in combined and "tp 1" in combined, combined
    return "radiance --check accepted mm-max-patches & vision-tower-placement"


def t1_f8_yaml_media_bounds(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F8-02")
    y = _write_basic_yaml(
        cdir / "media_bounds.yaml",
        model_extra=(
            "    image-min-pixels: 1024\n"
            "    image-max-pixels: 65536\n"
            "    video-min-frames: 2\n"
            "    video-max-frames: 16\n"
            "    video-fps: 2.0\n"
            "    image-tokens: 64\n"
        ),
    )
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 0, "radiance --check media bounds")
    combined = res.stdout + res.stderr
    assert "model hy4 =" in combined and "tp 1" in combined, combined
    return "radiance --check accepted valid image/video media bounds"


def t1_f8_mm_test_and_media_assets(ctx: E2EContext) -> str:
    media_dir = ctx.repo_root / "tests" / "data" / "media"
    for asset in ("red.png", "quad-alpha.png", "red-h264.mp4"):
        ctx.require_file(media_dir / asset, f"media/{asset}")
    mm_test = ctx.require_file(ctx.test_bin("mm_test"), "mm_test")
    res = ctx.run(
        [str(mm_test)],
        env=ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"}),
        timeout=180,
    )
    assert_rad_test_passed(res, "mm_test")
    return "mm_test passed against tests/data/media/*"


def t1_f8_hyv4flash_arch_test(ctx: E2EContext) -> str:
    arch_test = ctx.require_file(ctx.test_bin("hyv4flash_arch_test"), "hyv4flash_arch_test")
    res = ctx.run(
        [str(arch_test)],
        env=ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"}),
        timeout=180,
    )
    assert_rad_test_passed(res, "hyv4flash_arch_test")
    return "hyv4flash_arch_test passed (vision + trunk + dfly2 declare)"


def t1_f8_vision_preserved_in_rad(ctx: E2EContext) -> str:
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    rad_path = _ensure_shared_mini_rad(ctx)
    res = ctx.run([str(rad_info), "-v", str(rad_path)])
    assert_rc(res, 0, "rad-info -v vision tensors")
    for tensor_name in ("v.patch.weight", "v.blk.0.attn_qkv.weight", "v.merger.newline"):
        assert tensor_name in res.stdout, f"Missing vision tensor {tensor_name} in rad-info output"
    return "Vision tower tensors preserved cleanly in converted Hy4 .rad"


# ---------------------------------------------------------------------------
# F9: radiance CLI / YAML / KV-i8 / LoRA
# ---------------------------------------------------------------------------

def t1_f9_help(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    res = ctx.run([str(radiance), "--help"])
    assert_rc(res, 0, "radiance --help")
    for tok in ("models:", "kv-cache-dtype", "gpu-headroom-mib"):
        assert tok in res.stdout, f"Missing {tok!r} in radiance --help"
    return "radiance --help printed YAML schema reference"


def t1_f9_kv_i8_and_headroom(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F9-02")
    y = _write_basic_yaml(
        cdir / "kv_i8.yaml",
        model_extra="    kv-cache-dtype: i8\n",
        memory_extra="  gpu-headroom-mib: 96\n",
    )
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 0, "radiance --check kv-cache-dtype i8")
    combined = res.stdout + res.stderr
    assert "tp 1" in combined, combined
    return "radiance --check validated kv-cache-dtype: i8 & gpu-headroom-mib: 96"


def t1_f9_lora_config(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F9-03")
    adapter_dir = cdir / "adapter1"
    adapter_dir.mkdir(exist_ok=True)
    y = _write_basic_yaml(
        cdir / "lora.yaml",
        model_extra=(
            f"    lora:\n      - adapter1={adapter_dir}\n"
            "    max-loras: 2\n"
            "    max-lora-rank: 16\n"
            "    lora-target-modules:\n      - q_a_proj\n      - o_proj\n"
        ),
    )
    res = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(res, 0, "radiance --check lora YAML")
    combined = res.stdout + res.stderr
    assert "model hy4 =" in combined and "tp 1" in combined, combined
    return "radiance --check validated LoRA YAML configuration"


def t1_f9_defaults_anchors_tp2_apikey(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F9-04")
    y = write_text(
        cdir / "fleet_tp2.yaml",
        (
            "x-meta:\n"
            "  note: e2e-test\n"
            "server:\n"
            "  host: 127.0.0.1\n"
            "  port: 18001\n"
            "  api-key-env: RAD_E2E_API_KEY\n"
            "cards: [0, 1]\n"
            "defaults:\n"
            "  kv-cache-dtype: i8\n"
            "models:\n"
            "  hy4:\n"
            "    model: /nonexistent/model.rad\n"
            "    tp: 2\n"
        ),
    )
    env = ctx.build_env(extra={"RAD_E2E_API_KEY": "secret-e2e-token"})
    res = ctx.run([str(radiance), "--config", str(y), "--check"], env=env)
    assert_rc(res, 0, "radiance --check fleet TP2")
    combined = res.stdout + res.stderr
    assert "tp 2" in combined, combined
    return "radiance --check validated defaults, x-* anchor, cards [0,1], tp 2, api-key-env"


def t1_f9_kv_bf16_fp8_threads(ctx: E2EContext) -> str:
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T1-F9-05")
    for dt in ("bf16", "fp8"):
        y = _write_basic_yaml(
            cdir / f"kv_{dt}.yaml",
            server_extra="  http-threads: 4\n",
            model_extra=f"    kv-cache-dtype: {dt}\n",
        )
        res = ctx.run([str(radiance), "--config", str(y), "--check"])
        assert_rc(res, 0, f"radiance --check kv-cache-dtype {dt}")
        combined = res.stdout + res.stderr
        assert "model hy4 =" in combined and "tp 1" in combined, combined
    return "radiance --check validated kv-cache-dtype bf16 & fp8 + http-threads: 4"


def get_cases() -> List[TestCase]:
    return [
        # F1
        TestCase("T1-F1-01", 1, "F1", "rad-info --help prints usage and exits 0", t1_f1_help),
        TestCase("T1-F1-02", 1, "F1", "rad-info --plugins lists core plugins from --home", t1_f1_plugins),
        TestCase("T1-F1-03", 1, "F1", "rad-info and -v inspect converted mini Hy4 .rad container", t1_f1_inspect_container),
        TestCase("T1-F1-04", 1, "F1", "rad-info --meta, --vocab, and --recipe succeed on mini .rad", t1_f1_meta_vocab_recipe),
        TestCase("T1-F1-05", 1, "F1", "rad-info --profile, --planes, and --unreferenced succeed on mini .rad", t1_f1_profile_planes_unref),
        # F2
        TestCase("T1-F2-01", 1, "F2", "rad-schemas --help prints usage and exits 0", t1_f2_help),
        TestCase("T1-F2-02", 1, "F2", "rad-schemas inspects single plugin libref.so", t1_f2_single_libref),
        TestCase("T1-F2-03", 1, "F2", "rad-schemas diffs libref.so vs libavx.so with 0 disagreements", t1_f2_diff_libref_libavx),
        TestCase("T1-F2-04", 1, "F2", "ops_doc_check.sh verifies docs/OPS.md against libref.so + libavx.so", t1_f2_ops_doc_check_host),
        TestCase("T1-F2-05", 1, "F2", "rad-schemas & ops_doc_check pass across all available kernel plugins", t1_f2_diff_all_available_plugins),
        # F3
        TestCase("T1-F3-01", 1, "F3", "rad-avx-check --help prints usage and exits 0", t1_f3_help),
        TestCase("T1-F3-02", 1, "F3", "rad-avx-check --op rmsnorm --threads 2 passes", t1_f3_op_rmsnorm),
        TestCase("T1-F3-03", 1, "F3", "rad-avx-check --op cast --level 0 scalar path passes", t1_f3_op_cast_scalar),
        TestCase("T1-F3-04", 1, "F3", "rad-avx-check full libref vs libavx verification passes", t1_f3_full_suite),
        TestCase("T1-F3-05", 1, "F3", "rad-avx-bench --help and rmsnorm micro-bench pass", t1_f3_bench),
        # F4
        TestCase("T1-F4-01", 1, "F4", "rad-tokcheck --help prints usage and exits 0", t1_f4_tokcheck_help),
        TestCase("T1-F4-02", 1, "F4", "rad-tokcheck passes on nemotron35 tokenizer-subset.json", t1_f4_tokcheck_subset),
        TestCase("T1-F4-03", 1, "F4", "rad-tokcheck --hf-dir matches deterministic byte-level .ids", t1_f4_tokcheck_hf_dir),
        TestCase("T1-F4-04", 1, "F4", "rad-gbnf-check passes on hy4flash template with cold oracle", t1_f4_gbnf_check),
        TestCase("T1-F4-05", 1, "F4", "rad-chatparse --render-raw renders hy4flash template cleanly", t1_f4_chatparse_render_raw),
        # F5
        TestCase("T1-F5-01", 1, "F5", "rad-convert --help & --list-quantizers succeed", t1_f5_help_and_list_quantizers),
        TestCase("T1-F5-02", 1, "F5", "rad-convert --plan-only succeeds without writing output .rad", t1_f5_plan_only),
        TestCase("T1-F5-03", 1, "F5", "rad-convert with hy4-flash-bf16.recipe produces valid .rad", t1_f5_convert_bf16_recipe),
        TestCase("T1-F5-04", 1, "F5", "rad-convert with hy4-flash-i8.recipe & --add engram tables succeeds", t1_f5_convert_i8_with_add),
        TestCase("T1-F5-05", 1, "F5", "rad-convert w4nl64-rtn + --skeleton + codebook assets verified", t1_f5_convert_w4_skeleton_and_codebooks),
        # F6
        TestCase("T1-F6-01", 1, "F6", "calib_st2gram.py & hf_logits_to_kld.py --help succeed", t1_f6_tools_help),
        TestCase("T1-F6-02", 1, "F6", "calib_st2gram.py writes valid RADGRAM2 hard-linked Gram files", t1_f6_calib_st2gram_convert),
        TestCase("T1-F6-03", 1, "F6", "calib_st2gram.py --check --weights exits 0 on complete coverage", t1_f6_calib_st2gram_check),
        TestCase("T1-F6-04", 1, "F6", "hf_logits_to_kld.py writes valid full & top-6 KLD references", t1_f6_hf_logits_to_kld),
        TestCase("T1-F6-05", 1, "F6", "radiance --check validates calib-* and kld-* YAML configs", t1_f6_radiance_calib_kld_yaml),
        # F7
        TestCase("T1-F7-01", 1, "F7", "Shipped hyv4flash-control-vector.gguf & .json match contract", t1_f7_inspect_repo_vector),
        TestCase("T1-F7-02", 1, "F7", "radiance --check accepts control-vector: on + variant", t1_f7_yaml_on_variant),
        TestCase("T1-F7-03", 1, "F7", "radiance --check accepts control-vector: off and disabled", t1_f7_yaml_off_disabled),
        TestCase("T1-F7-04", 1, "F7", "Synthetic project/add/cast GGUFs valid & cvec_test passes", t1_f7_synthetic_gguf_and_cvec_test),
        TestCase("T1-F7-05", 1, "F7", "cvec_test additive & rank-k basis cases pass", t1_f7_cvec_add_and_rank_k_cases),
        # F8
        TestCase("T1-F8-01", 1, "F8", "radiance --check accepts mm-max-patches & vision-tower-placement", t1_f8_yaml_mm_patches_and_placement),
        TestCase("T1-F8-02", 1, "F8", "radiance --check accepts valid image/video media bounds", t1_f8_yaml_media_bounds),
        TestCase("T1-F8-03", 1, "F8", "mm_test passes against tests/data/media/* fixtures", t1_f8_mm_test_and_media_assets),
        TestCase("T1-F8-04", 1, "F8", "hyv4flash_arch_test passes (Vision tower + Hy4 declare)", t1_f8_hyv4flash_arch_test),
        TestCase("T1-F8-05", 1, "F8", "Converted Hy4 .rad preserves v.* vision tower tensors", t1_f8_vision_preserved_in_rad),
        # F9
        TestCase("T1-F9-01", 1, "F9", "radiance --help outputs YAML schema reference", t1_f9_help),
        TestCase("T1-F9-02", 1, "F9", "radiance --check validates kv-cache-dtype: i8 & gpu-headroom-mib", t1_f9_kv_i8_and_headroom),
        TestCase("T1-F9-03", 1, "F9", "radiance --check validates LoRA adapter/rank/target-modules YAML", t1_f9_lora_config),
        TestCase("T1-F9-04", 1, "F9", "radiance --check validates defaults, x-anchor, cards [0,1], tp 2, api-key-env", t1_f9_defaults_anchors_tp2_apikey),
        TestCase("T1-F9-05", 1, "F9", "radiance --check validates kv-cache-dtype bf16/fp8 & http-threads", t1_f9_kv_bf16_fp8_threads),
    ]
