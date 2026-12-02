"""Tier 3 Cross-Feature Pairwise Combination E2E tests (>= 16 tests across F1..F14)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

from harness import (
    E2EContext,
    SkipTest,
    TestCase,
    assert_avx_check_passed,
    assert_ops_doc_check_passed,
    assert_r4d_emu_passed,
    assert_rad_kbench_passed,
    assert_rad_test_passed,
    assert_rc,
    create_mini_hy4_checkpoint,
    write_calib_site_safetensors,
    write_cvec_gguf,
    write_npy_f32,
    write_text,
)
from tier1_cli_r3 import _ensure_shared_mini_rad, _write_basic_yaml


def t3_01_convert_w5_plus_rad_info(ctx: E2EContext) -> str:
    """F5 x F1: rad-convert w5nl64 + --quant override inspected via rad-info."""
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    cdir = ctx.case_dir("T3-01")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=31)
    out = cdir / "w5_override.rad"
    res = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out),
            "--recipe",
            str(ctx.recipe("hy4-flash-w5nl64-rtn.recipe")),
            "--quant",
            "output.weight=rtn:codes=i8,group=128,scale=bf16,clamp=sym,rule=search",
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(res, 0, "T3-01 rad-convert")
    r_planes = ctx.run([str(rad_info), "--planes", "output.weight", str(out)])
    assert_rc(r_planes, 0, "T3-01 rad-info --planes")
    assert "output.weight" in r_planes.stdout, r_planes.stdout
    r_rec = ctx.run([str(rad_info), "--recipe", str(out)])
    assert_rc(r_rec, 0, "T3-01 rad-info --recipe")
    assert "output.weight" in r_rec.stdout and ("w5nl" in r_rec.stdout.lower() or "i8" in r_rec.stdout), r_rec.stdout
    return "F5 x F1: w5nl64 + --quant override verified via rad-info --planes & --recipe"


def t3_02_convert_max_spec_0_vision_preserved(ctx: E2EContext) -> str:
    """F5 x F8: rad-convert --max-spec 0 omits dfly.* while preserving v.* vision tower."""
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    cdir = ctx.case_dir("T3-02")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=32)
    out = cdir / "nodraft_vis.rad"
    r_conv = ctx.run(
        [str(rad_convert), str(ckpt), "-o", str(out), "--max-spec", "0", "--max-ctx", "64", "--max-tok", "16"],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(r_conv, 0, "T3-02 rad-convert --max-spec 0")
    assert "wrote " in (r_conv.stdout + r_conv.stderr), r_conv.stdout + r_conv.stderr
    r_info = ctx.run([str(rad_info), "-v", str(out)])
    assert_rc(r_info, 0, "T3-02 rad-info -v")
    assert "v.patch.weight" in r_info.stdout, r_info.stdout
    assert "dfly.blk.0" not in r_info.stdout, "dfly tensors should be omitted when --max-spec 0"
    return "F5 x F8: --max-spec 0 dropped drafter while preserving vision tower"


def t3_03_convert_template_plus_chatparse_request(ctx: E2EContext) -> str:
    """F5 x F4: rad-convert bakes chat_template.jinja, rad-chatparse --request uses container vocab."""
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    chatparse = ctx.require_file(ctx.bin("rad-chatparse"), "rad-chatparse")
    tmpl = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "hy4flash" / "chat_template.jinja",
        "hy4flash/chat_template.jinja",
    )
    cdir = ctx.case_dir("T3-03")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=33)
    out = cdir / "chat_baked.rad"
    r_conv = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out),
            "--chat-template",
            str(tmpl),
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(r_conv, 0, "T3-03 rad-convert --chat-template")
    assert "wrote " in (r_conv.stdout + r_conv.stderr), r_conv.stdout + r_conv.stderr
    r_voc = ctx.run([str(rad_info), "--vocab", str(out)])
    assert_rc(r_voc, 0, "T3-03 rad-info --vocab")
    req = write_text(
        cdir / "req.json",
        json.dumps(
            {
                "messages": [{"role": "user", "content": "Hello Hy4"}],
                "max_tokens": 16,
            }
        ),
    )
    reply = write_text(cdir / "reply.txt", "Hi there.")
    r_cp = ctx.run(
        [
            str(chatparse),
            "--request",
            str(req),
            "--rad",
            str(out),
            "--home",
            str(ctx.radiance_home),
            "--reply",
            str(reply),
        ]
    )
    assert_rc(r_cp, 0, "T3-03 rad-chatparse --request")
    parsed = json.loads(r_cp.stdout)
    assert "prompt" in parsed or "messages" in parsed or "replies" in parsed, parsed
    return "F5 x F4: baked chat_template.jinja parsed cleanly via rad-chatparse --request"


def t3_04_calib_st2gram_into_rad_convert_gptq(ctx: E2EContext) -> str:
    """F6 x F5: calib_st2gram.py writes RADGRAM2 consumed by rad-convert gptq calib=DIR."""
    st2gram = ctx.require_file(ctx.repo_root / "tools" / "calib_st2gram.py", "calib_st2gram.py")
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    cdir = ctx.case_dir("T3-04")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=34)
    gram_dir = cdir / "grams"
    # attn_q_a has K=128 in create_mini_hy4_checkpoint
    write_calib_site_safetensors(
        gram_dir / "site0.safetensors",
        k=128,
        rows=256,
        domain=0,
        linears=("blk.0.attn_q_a",),
    )
    assert_rc(ctx.run([sys.executable, str(st2gram), str(gram_dir)]), 0, "T3-04 calib_st2gram")
    out = cdir / "gptq.rad"
    res = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out),
            "--quant",
            f"blk.0.attn_q_a.weight=gptq:codes=i8,group=128,scale=bf16,transform=fwht128,damp=0.01,calib={gram_dir}",
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(res, 0, "T3-04 rad-convert gptq calib=")
    assert "wrote " in (res.stdout + res.stderr), res.stdout + res.stderr
    r_info = ctx.run([str(rad_info), "-v", str(out)])
    assert_rc(r_info, 0, "T3-04 rad-info")
    assert "blk.0.attn_q_a.weight" in r_info.stdout
    return "F6 x F5: calib_st2gram RADGRAM2 fed rad-convert gptq calibration"


def t3_05_cvec_add_plus_radiance_kv_i8(ctx: E2EContext) -> str:
    """F7 x F9: additive control vector GGUF + radiance YAML with kv-cache-dtype: i8."""
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cvec_test = ctx.require_file(ctx.test_bin("cvec_test"), "cvec_test")
    cdir = ctx.case_dir("T3-05")
    vec_home = cdir / "home"
    write_cvec_gguf(
        vec_home / "vectors" / "hyv4flash-control-vector.gguf",
        n_embd=128,
        layers=3,
        rank=4,
        per_stream=True,
        json_sidecar=json.dumps({"mode": "add", "scale": -0.25, "layer_range": [1, 3]}),
    )
    y = _write_basic_yaml(
        cdir / "cvec_kv.yaml",
        server_extra=f"  radiance-home: {vec_home}\n",
        memory_extra="  gpu-headroom-mib: 128\n",
        model_extra=(
            "    kv-cache-dtype: i8\n"
            "    control-vector: on\n"
            "    control-vector-variant: additive\n"
        ),
    )
    r_cfg = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(r_cfg, 0, "T3-05 radiance --check")
    assert "model hy4 =" in (r_cfg.stdout + r_cfg.stderr) and "tp 1" in (r_cfg.stdout + r_cfg.stderr)
    r_cvec = ctx.run(
        [str(cvec_test), "additive_mode_preserves_raw_values_negative_scales_and_distinct_salt"],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rad_test_passed(r_cvec, "T3-05 cvec_test")
    return "F7 x F9: additive cvec + kv-cache-dtype: i8 validated"


def t3_06_vision_plus_kv_i8_plus_lora_yaml(ctx: E2EContext) -> str:
    """F8 x F9: multimodal patches/tower + kv-cache-dtype i8 + LoRA config."""
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cdir = ctx.case_dir("T3-06")
    ad = cdir / "lora_ad"
    ad.mkdir(exist_ok=True)
    y = _write_basic_yaml(
        cdir / "mm_lora_i8.yaml",
        model_extra=(
            "    kv-cache-dtype: i8\n"
            "    mm-max-patches: 8192\n"
            "    vision-tower-placement: ram\n"
            "    image-min-pixels: 512\n"
            "    image-max-pixels: 65536\n"
            "    video-fps: 4.0\n"
            f"    lora:\n      - mm_ad={ad}\n"
            "    max-loras: 2\n"
            "    max-lora-rank: 16\n"
        ),
    )
    r_cfg = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(r_cfg, 0, "T3-06 radiance --check")
    assert "model hy4 =" in (r_cfg.stdout + r_cfg.stderr) and "tp 1" in (r_cfg.stdout + r_cfg.stderr)
    return "F8 x F9: vision + kv-i8 + LoRA YAML validated together"


def t3_07_gbnf_plus_chatparse_plus_yaml(ctx: E2EContext) -> str:
    """F4 x F9: rad-gbnf-check with JSON schema + rad-chatparse --render-raw + radiance --check."""
    gbnf = ctx.require_file(ctx.bin("rad-gbnf-check"), "rad-gbnf-check")
    chatparse = ctx.require_file(ctx.bin("rad-chatparse"), "rad-chatparse")
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    tok_json = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "nemotron35" / "tokenizer-subset.json",
        "tokenizer-subset.json",
    )
    tmpl_hy4 = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "hy4flash" / "chat_template.jinja",
        "hy4flash chat_template.jinja",
    )
    cdir = ctx.case_dir("T3-07")
    schema = write_text(
        cdir / "schema.json",
        json.dumps(
            {
                "type": "object",
                "properties": {"answer": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["answer", "count"],
            }
        ),
    )
    r_gbnf = ctx.run(
        [
            str(gbnf),
            "--tokenizer",
            str(tok_json),
            "--template",
            str(tmpl_hy4),
            "--schema",
            str(schema),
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
    assert_rc(r_gbnf, 0, "T3-07 rad-gbnf-check --schema")
    assert "== all grammars" in r_gbnf.stdout and "0 mismatches" in r_gbnf.stdout, r_gbnf.stdout
    ctx_json = write_text(
        cdir / "ctx.json",
        json.dumps(
            {
                "bos_token": "",
                "eos_token": "",
                "add_generation_prompt": True,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "ping",
                            "description": "Ping",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                "messages": [{"role": "user", "content": "Call ping."}],
            }
        ),
    )
    r_raw = ctx.run([str(chatparse), "--render-raw", str(tmpl_hy4), "--context", str(ctx_json)])
    assert_rc(r_raw, 0, "T3-07 rad-chatparse --render-raw tools")
    parsed_raw = json.loads(r_raw.stdout)
    assert "prompt" in parsed_raw and "ping" in parsed_raw["prompt"].lower(), parsed_raw
    y = _write_basic_yaml(cdir / "chat_srv.yaml", model_extra="    kv-cache-dtype: i8\n")
    r_cfg = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(r_cfg, 0, "T3-07 radiance --check")
    assert "model hy4 =" in (r_cfg.stdout + r_cfg.stderr) and "tp 1" in (r_cfg.stdout + r_cfg.stderr)
    return "F4 x F9: GBNF schema + chat tool render + radiance YAML check passed"


def t3_08_schemas_plus_avx_check(ctx: E2EContext) -> str:
    """F2 x F3: rad-schemas agreement + rad-avx-check numeric parity on silu_mul."""
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    r_sch = ctx.run([str(rad_schemas), str(libref), str(libavx)])
    assert_rc(r_sch, 0, "T3-08 rad-schemas")
    assert "0 disagree." in r_sch.stdout
    r_avx = ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(libavx), "--op", "silu_mul", "--threads", "2"])
    assert_avx_check_passed(r_avx, "T3-08 rad-avx-check silu_mul")
    return "F2 x F3: schema parity + silu_mul AVX parity passed"


def t3_09_info_plugins_plus_ops_doc_check(ctx: E2EContext) -> str:
    """F1 x F2: rad-info --plugins inventory verified against docs/OPS.md via ops_doc_check.sh."""
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    script = ctx.require_file(ctx.repo_root / "tools" / "ops_doc_check.sh", "ops_doc_check.sh")
    doc = ctx.require_file(ctx.repo_root / "docs" / "OPS.md", "docs/OPS.md")
    r_pl = ctx.run([str(rad_info), "--plugins", "--home", str(ctx.radiance_home)])
    assert_rc(r_pl, 0, "T3-09 rad-info --plugins")
    assert "libref" in r_pl.stdout and "libavx" in r_pl.stdout
    plugins = [ctx.kernel_so("libref.so"), ctx.kernel_so("libavx.so"), ctx.kernel_so("spechub.so")]
    if ctx.kernel_so("libr4d_hy4flash.so").exists():
        plugins.append(ctx.kernel_so("libr4d_hy4flash.so"))
    r_doc = ctx.run(["bash", str(script), str(doc), str(rad_schemas)] + [str(p) for p in plugins])
    assert_ops_doc_check_passed(r_doc, "T3-09 ops_doc_check.sh")
    return "F1 x F2: rad-info --plugins & ops_doc_check.sh aligned"


def t3_10_kld_tool_plus_calib_and_kld_ctest(ctx: E2EContext) -> str:
    """F6 x F13: hf_logits_to_kld.py paired with hyv4flash_calib_test & hf_logits_to_kld_test.py."""
    calib_test = ctx.require_file(ctx.test_bin("hyv4flash_calib_test"), "hyv4flash_calib_test")
    kld_test = ctx.require_file(ctx.repo_root / "tests" / "hf_logits_to_kld_test.py", "hf_logits_to_kld_test.py")
    kld_py = ctx.require_file(ctx.repo_root / "tools" / "hf_logits_to_kld.py", "hf_logits_to_kld.py")

    r_cal = ctx.run([str(calib_test)], env=ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"}))
    assert_rad_test_passed(r_cal, "T3-10 hyv4flash_calib_test")

    r_kld_t = ctx.run([sys.executable, str(kld_test)])
    if r_kld_t.returncode == 77:
        raise SkipTest("numpy not installed for hf_logits_to_kld_test.py")
    assert_rc(r_kld_t, 0, "T3-10 hf_logits_to_kld_test.py")
    assert "hf_logits_to_kld_test: ok" in r_kld_t.stdout, r_kld_t.stdout

    cdir = ctx.case_dir("T3-10")
    write_npy_f32(cdir / "doc0.npy", [[float(c) for c in range(12)] for _ in range(4)])
    docs = write_text(cdir / "docs.jsonl", json.dumps({"ids": [1, 2, 3, 4], "source": "s"}) + "\n")
    assert_rc(
        ctx.run([sys.executable, str(kld_py), str(cdir / "out"), "--docs", str(docs), "--logits-dir", str(cdir), "--top", "4"]),
        0,
        "T3-10 hf_logits_to_kld.py",
    )
    return "F6 x F13: hyv4flash_calib_test + hf_logits_to_kld_test.py + CLI passed"


def t3_11_selftest_plus_kbench_gpu0(ctx: E2EContext) -> str:
    """F10 x F11 (GPU 0): selftest + rad-kbench rmsnorm_ihc_junction on GPU 0."""
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    env = ctx.build_env(hip_visible="0")
    r_st = ctx.run([str(st), str(so), "--case", "rmsnorm_ihc_junction_bf16"], env=env, gpu=True, timeout=180)
    assert_rc(r_st, 0, "T3-11 selftest GPU 0")
    assert "  ok    " in r_st.stdout, r_st.stdout
    r_kb = ctx.run(
        [
            str(kb),
            "--home",
            str(ctx.radiance_home),
            "--fixture",
            str(rkb),
            "--kernels",
            "libr4d_hy4flash:libref",
            "--no-ref",
            "--op",
            "rmsnorm_ihc_junction",
            "--max-cases",
            "1",
        ],
        env=env,
        gpu=True,
        timeout=180,
    )
    assert_rad_kbench_passed(r_kb, "T3-11 kbench GPU 0")
    return "F10 x F11: GPU 0 selftest + kbench rmsnorm_ihc_junction passed"


def t3_12_selftest_plus_kbench_gpu1(ctx: E2EContext) -> str:
    """F10 x F11 (GPU 1): selftest + rad-kbench gemm on GPU 1."""
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    env = ctx.build_env(hip_visible="1")
    r_st = ctx.run([str(st), str(so), "--case", "gemm_bf16_nt_m16"], env=env, gpu=True, timeout=180)
    assert_rc(r_st, 0, "T3-12 selftest GPU 1")
    assert "  ok    " in r_st.stdout, r_st.stdout
    r_kb = ctx.run(
        [
            str(kb),
            "--home",
            str(ctx.radiance_home),
            "--fixture",
            str(rkb),
            "--kernels",
            "libr4d_hy4flash:libref",
            "--no-ref",
            "--op",
            "gemm_nt",
            "--max-cases",
            "1",
        ],
        env=env,
        gpu=True,
        timeout=180,
    )
    assert_rad_kbench_passed(r_kb, "T3-12 kbench GPU 1")
    return "F10 x F11: GPU 1 selftest + kbench gemm_nt passed"


def t3_13_selftest_plus_kbench_dual_gpu(ctx: E2EContext) -> str:
    """F10 x F11 (Dual-GPU 0,1): 2-rank collective selftest + 2-device kbench."""
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    env = ctx.build_env(hip_visible="0,1")
    r_st = ctx.run([str(st), str(so), "--case", "ar_oneshot_2rank_exact"], env=env, gpu=True, timeout=180)
    assert_rc(r_st, 0, "T3-13 selftest dual GPU")
    assert "  ok    " in r_st.stdout, r_st.stdout
    r_kb = ctx.run(
        [
            str(kb),
            "--home",
            str(ctx.radiance_home),
            "--fixture",
            str(rkb),
            "--kernels",
            "libr4d_hy4flash:libref",
            "--no-ref",
            "--op",
            "ihc_",
            "--max-cases",
            "1",
        ],
        env=env,
        gpu=True,
        timeout=180,
    )
    assert_rad_kbench_passed(r_kb, "T3-13 kbench dual GPU")
    assert "2 device(s)" in r_kb.stdout + r_kb.stderr, r_kb.stdout + r_kb.stderr
    return "F10 x F11: dual-GPU (0,1) collective selftest + 2-device kbench passed"


def t3_14_schemas_plus_kbench_live_ref(ctx: E2EContext) -> str:
    """F2 x F11: rad-schemas libr4d_hy4flash vs libref + live ref replay in rad-kbench."""
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    r4d = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    r_sch = ctx.run([str(rad_schemas), str(libref), str(r4d)])
    assert_rc(r_sch, 0, "T3-14 rad-schemas")
    assert "0 disagree." in r_sch.stdout, r_sch.stdout
    r_kb = ctx.run(
        [
            str(kb),
            "--home",
            str(ctx.radiance_home),
            "--fixture",
            str(rkb),
            "--kernels",
            "libr4d_hy4flash:libref",
            "--op",
            "cast",
            "--max-cases",
            "1",
        ],
        env=ctx.build_env(hip_visible="0"),
        gpu=True,
        timeout=180,
    )
    assert_rad_kbench_passed(r_kb, "T3-14 rad-kbench live ref")
    return "F2 x F11: rad-schemas + live libref kbench replay on GPU 0 passed"


def t3_15_emu_plus_avx_parity(ctx: E2EContext) -> str:
    """F12 x F3: r4d_emu_hy4 (via libref) paired with rad-avx-check rmsnorm."""
    emu_hy4 = ctx.require_file(ctx.emu_bin("r4d_emu_hy4"), "r4d_emu_hy4")
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    assert_r4d_emu_passed("r4d_emu_hy4", ctx.run([str(emu_hy4)], env=ctx.build_env(), timeout=180))
    assert_avx_check_passed(
        ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(libavx), "--op", "rmsnorm"]),
        "T3-15 rad-avx-check",
    )
    return "F12 x F3: r4d_emu_hy4 + rad-avx-check libref parity passed"


def t3_16_tcq_dual_gpu_plus_selftest_ar_quant(ctx: E2EContext) -> str:
    """F13 x F10: quant_tcq_gpu_test 2-card split paired with ar_rmsnorm_quant_i8 selftest."""
    tcq = ctx.require_file(ctx.test_bin("quant_tcq_gpu_test"), "quant_tcq_gpu_test")
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    env = ctx.build_env(hip_visible="0,1", extra={"RAD_TEST_STRICT": "1"})
    assert_rad_test_passed(ctx.run([str(tcq), "-perf_"], env=env, gpu=True, timeout=900), "T3-16 quant_tcq_gpu_test")
    r_st = ctx.run([str(st), str(so), "--case", "ar_rmsnorm_quant_i8"], env=env, gpu=True, timeout=180)
    assert_rc(r_st, 0, "T3-16 selftest ar_rmsnorm_quant_i8")
    assert "  ok    " in r_st.stdout, r_st.stdout
    return "F13 x F10: dual-GPU TCQ split + ar_rmsnorm_quant_i8 selftest passed"


def t3_17_radisa_check_plus_schemas(ctx: E2EContext) -> str:
    """F14 x F2: radisa check on r4d_dfly.hip paired with rad-schemas libr4d_hy4flash.so."""
    suite = ctx.require_isa_suite()
    cc = ctx.require_file(ctx.build_dir / "compile_commands.json", "compile_commands.json")
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    r4d = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    r_sch = ctx.run([str(rad_schemas), str(libref), str(r4d)])
    assert_rc(r_sch, 0, "T3-17 rad-schemas")
    assert "0 disagree." in r_sch.stdout, r_sch.stdout
    cache_dir = ctx.scratch_dir / "radisa_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = ctx.build_env(extra={"PYTHONPATH": str(suite)})
    res = ctx.run(
        [
            sys.executable,
            "-m",
            "radisa",
            "check",
            str(ctx.repo_root / "libr4d_hy4flash" / "r4d_dfly.hip"),
            "--compile-commands",
            str(cc),
            "--cache-dir",
            str(cache_dir),
            "--timeout",
            "180",
        ],
        env=env,
        cwd=suite,
        timeout=240,
    )
    assert_rc(res, 0, "T3-17 radisa check r4d_dfly.hip")
    return "F14 x F2: radisa check r4d_dfly.hip + rad-schemas passed"


def t3_18_hwprobe_plus_selftest_both_gpus(ctx: E2EContext) -> str:
    """F14 x F10: hwprobe (10 iters) + selftest prefetch on GPU 0 and GPU 1."""
    suite = ctx.require_isa_suite()
    probe = ctx.require_file(suite / "hwprobe" / "run_probes.sh", "hwprobe/run_probes.sh")
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    cdir = ctx.case_dir("T3-18")
    for card in ("0", "1"):
        out_dir = cdir / f"hwprobe_gpu{card}"
        env = ctx.build_env(
            hip_visible=card,
            extra={"ROCM_PATH": "/opt/rocm", "HWPROBE_ITERATIONS": "10"},
        )
        assert_rc(ctx.run(["bash", str(probe), str(out_dir)], env=env, gpu=True, timeout=240), 0, f"T3-18 hwprobe GPU {card}")
        r_st = ctx.run([str(st), str(so), "--case", "prefetch"], env=env, gpu=True, timeout=180)
        assert_rc(r_st, 0, f"T3-18 selftest GPU {card}")
        assert "  ok    " in r_st.stdout, r_st.stdout
    return "F14 x F10: hwprobe + selftest prefetch passed on GPU 0 and GPU 1"


def get_cases() -> List[TestCase]:
    return [
        TestCase("T3-01", 3, "F5,F1", "rad-convert w5nl64 + --quant override verified by rad-info", t3_01_convert_w5_plus_rad_info),
        TestCase("T3-02", 3, "F5,F8", "rad-convert --max-spec 0 drops drafter & keeps vision tower", t3_02_convert_max_spec_0_vision_preserved),
        TestCase("T3-03", 3, "F5,F4", "rad-convert --chat-template verified by rad-chatparse --request", t3_03_convert_template_plus_chatparse_request),
        TestCase("T3-04", 3, "F6,F5", "calib_st2gram.py RADGRAM2 consumed by rad-convert gptq calib=", t3_04_calib_st2gram_into_rad_convert_gptq),
        TestCase("T3-05", 3, "F7,F9", "Additive cvec GGUF + radiance kv-cache-dtype i8 YAML check", t3_05_cvec_add_plus_radiance_kv_i8),
        TestCase("T3-06", 3, "F8,F9", "Vision bounds + kv-cache-dtype i8 + LoRA YAML validation", t3_06_vision_plus_kv_i8_plus_lora_yaml),
        TestCase("T3-07", 3, "F4,F9", "GBNF schema check + chat tool render + radiance YAML check", t3_07_gbnf_plus_chatparse_plus_yaml),
        TestCase("T3-08", 3, "F2,F3", "rad-schemas parity + rad-avx-check silu_mul numeric parity", t3_08_schemas_plus_avx_check),
        TestCase("T3-09", 3, "F1,F2", "rad-info --plugins inventory + ops_doc_check.sh validation", t3_09_info_plugins_plus_ops_doc_check),
        TestCase("T3-10", 3, "F6,F13", "hf_logits_to_kld.py + hyv4flash_calib_test + hf_logits_to_kld_test", t3_10_kld_tool_plus_calib_and_kld_ctest),
        TestCase("T3-11", 3, "F10,F11", "GPU 0 single-card selftest + rad-kbench rmsnorm_ihc_junction", t3_11_selftest_plus_kbench_gpu0),
        TestCase("T3-12", 3, "F10,F11", "GPU 1 single-card selftest + rad-kbench gemm_nt", t3_12_selftest_plus_kbench_gpu1),
        TestCase("T3-13", 3, "F10,F11", "Dual-GPU (0,1) collective selftest + 2-device rad-kbench", t3_13_selftest_plus_kbench_dual_gpu),
        TestCase("T3-14", 3, "F2,F11", "rad-schemas libr4d_hy4flash vs libref + live ref kbench replay", t3_14_schemas_plus_kbench_live_ref),
        TestCase("T3-15", 3, "F12,F3", "r4d_emu_hy4 + rad-avx-check libref parity", t3_15_emu_plus_avx_parity),
        TestCase("T3-16", 3, "F13,F10", "quant_tcq_gpu_test 2-card split + ar_rmsnorm_quant_i8 selftest", t3_16_tcq_dual_gpu_plus_selftest_ar_quant),
        TestCase("T3-17", 3, "F14,F2", "radisa check r4d_dfly.hip + rad-schemas libr4d_hy4flash", t3_17_radisa_check_plus_schemas),
        TestCase("T3-18", 3, "F14,F10", "hwprobe + selftest prefetch across GPU 0 and GPU 1", t3_18_hwprobe_plus_selftest_both_gpus),
    ]
