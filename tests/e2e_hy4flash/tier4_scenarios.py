"""Tier 4 Real-World End-to-End Application Workflows (8 scenarios S1..S8)."""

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
    assert_ctest_passed,
    assert_ops_doc_check_passed,
    assert_r4d_emu_passed,
    assert_rad_kbench_passed,
    assert_rad_test_passed,
    assert_radisa_collect_and_audit_ok,
    assert_rc,
    create_mini_hy4_checkpoint,
    write_byte_bpe_tokenizer,
    write_calib_site_safetensors,
    write_cvec_gguf,
    write_engram_add_safetensors,
    write_npy_f32,
    write_text,
)
from tier1_cli_r3 import _write_basic_yaml


def s1_quant_convert_inspect_config(ctx: E2EContext) -> str:
    """S1 (F1,F5,F6,F9): calib_st2gram -> rad-convert -> rad-info -> radiance --check."""
    st2gram = ctx.require_file(ctx.repo_root / "tools" / "calib_st2gram.py", "calib_st2gram.py")
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    rad_info = ctx.require_file(ctx.bin("rad-info"), "rad-info")
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")

    cdir = ctx.case_dir("S1")
    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=101, dfly_cfg=True)
    add_st = write_engram_add_safetensors(cdir / "engram.safetensors")

    gram_dir = cdir / "grams"
    write_calib_site_safetensors(
        gram_dir / "site0.safetensors",
        k=128,
        rows=256,
        domain=0,
        linears=("blk.0.attn_q_a", "blk.0.ffn_gate_up"),
    )
    assert_rc(ctx.run([sys.executable, str(st2gram), str(gram_dir)]), 0, "S1 calib_st2gram")
    weights_txt = write_text(cdir / "weights.txt", "blk.0.attn_q_a\nblk.0.ffn_gate_up\n")
    assert_rc(
        ctx.run([sys.executable, str(st2gram), str(gram_dir), "--check", "--weights", str(weights_txt)]),
        0,
        "S1 calib_st2gram --check",
    )

    out_rad = cdir / "hy4_s1.rad"
    r_conv = ctx.run(
        [
            str(rad_convert),
            str(ckpt),
            "-o",
            str(out_rad),
            "--add",
            str(add_st),
            "--recipe",
            str(ctx.recipe("hy4-flash-w4nl64-rtn.recipe")),
            "--quant",
            f"blk.0.attn_q_a.weight=gptq:codes=i8,group=128,scale=bf16,transform=fwht128,damp=0.01,calib={gram_dir}",
            "--max-ctx",
            "64",
            "--max-tok",
            "16",
        ],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(r_conv, 0, "S1 rad-convert")
    assert "wrote " in (r_conv.stdout + r_conv.stderr), r_conv.stdout + r_conv.stderr
    r_i = ctx.run([str(rad_info), str(out_rad)])
    assert_rc(r_i, 0, "S1 rad-info")
    assert "hyv4flash" in r_i.stdout, r_i.stdout
    r_m = ctx.run([str(rad_info), "--meta", str(out_rad)])
    assert_rc(r_m, 0, "S1 rad-info --meta")
    assert len(r_m.stdout.strip()) > 0
    r_rec = ctx.run([str(rad_info), "--recipe", str(out_rad)])
    assert_rc(r_rec, 0, "S1 rad-info --recipe")
    assert "engram_table" in r_rec.stdout or "recipe" in r_rec.stdout.lower(), r_rec.stdout
    r_pl = ctx.run([str(rad_info), "--planes", "blk.0.*", str(out_rad)])
    assert_rc(r_pl, 0, "S1 rad-info --planes")
    assert "blk.0.attn_q_a.weight" in r_pl.stdout

    yaml_cfg = _write_basic_yaml(
        cdir / "serve.yaml",
        model_path=str(out_rad),
        model_extra="    kv-cache-dtype: i8\n",
        memory_extra="  gpu-headroom-mib: 96\n",
    )
    r_cfg = ctx.run([str(radiance), "--config", str(yaml_cfg), "--check"])
    assert_rc(r_cfg, 0, "S1 radiance --check")
    assert "model hy4 =" in (r_cfg.stdout + r_cfg.stderr) and "tp 1" in (r_cfg.stdout + r_cfg.stderr)
    return "S1 completed: calib_st2gram -> rad-convert -> rad-info -> radiance --check"


def s2_multimodal_cvec_kvi8_dual_card_workflow(ctx: E2EContext) -> str:
    """S2 (F7,F8,F9,F13): Vision + ControlVector + KV-i8 dual-card config + component tests."""
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
    cvec_test = ctx.require_file(ctx.test_bin("cvec_test"), "cvec_test")
    mm_test = ctx.require_file(ctx.test_bin("mm_test"), "mm_test")
    arch_test = ctx.require_file(ctx.test_bin("hyv4flash_arch_test"), "hyv4flash_arch_test")

    cdir = ctx.case_dir("S2")
    vec_home = cdir / "home"
    write_cvec_gguf(
        vec_home / "vectors" / "hyv4flash-control-vector.gguf",
        n_embd=64,
        layers=4,
        rank=4,
        per_stream=True,
        json_sidecar=json.dumps({"mode": "project", "scale": 1.0, "layer_range": [1, 4]}),
    )
    write_cvec_gguf(
        cdir / "cvec_cast.gguf",
        n_embd=64,
        layers=4,
        rank=4,
        per_stream=True,
        cast_routes=2,
        json_sidecar=json.dumps(
            {
                "mode": "cast",
                "scale": 1.0,
                "layer_range": [1, 4],
                "cast": {
                    "router_layer": 1,
                    "n_routes": 2,
                    "n_experts": 1,
                    "router_bias": [0.0, 0.2],
                    "route_map": [[0, 0, 0], [1, 1, 1]],
                },
            }
        ),
    )
    ad = cdir / "lora_s2"
    ad.mkdir(exist_ok=True)
    y = write_text(
        cdir / "dual_card_mm.yaml",
        (
            "server:\n"
            "  host: 127.0.0.1\n"
            "  port: 18020\n"
            f"  radiance-home: {vec_home}\n"
            "cards: [0, 1]\n"
            "memory:\n"
            "  gpu-headroom-mib: 96\n"
            "models:\n"
            "  hy4:\n"
            "    model: /nonexistent/hy4.rad\n"
            "    tp: 2\n"
            "    kv-cache-dtype: i8\n"
            "    mm-max-patches: auto\n"
            "    vision-tower-placement: ram\n"
            "    image-min-pixels: 512\n"
            "    image-max-pixels: 65536\n"
            "    control-vector: on\n"
            "    control-vector-variant: uncensored\n"
            f"    lora:\n      - style={ad}\n"
            "    max-loras: 2\n"
            "    max-lora-rank: 16\n"
        ),
    )
    r_cfg = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(r_cfg, 0, "S2 radiance --check")
    assert "model hy4 =" in (r_cfg.stdout + r_cfg.stderr) and "tp 2" in (r_cfg.stdout + r_cfg.stderr)
    env = ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"})
    assert_rad_test_passed(ctx.run([str(cvec_test)], env=env, timeout=180), "S2 cvec_test")
    assert_rad_test_passed(ctx.run([str(mm_test)], env=env, timeout=180), "S2 mm_test")
    assert_rad_test_passed(ctx.run([str(arch_test)], env=env, timeout=180), "S2 hyv4flash_arch_test")
    return "S2 completed: dual-card MM+cvec+kv-i8 YAML + cvec_test + mm_test + hyv4flash_arch_test"


def s3_tokenizer_gbnf_chat_compliance_pipeline(ctx: E2EContext) -> str:
    """S3 (F4,F9): rad-tokcheck -> rad-gbnf-check -> rad-chatparse -> radiance --check."""
    tokcheck = ctx.require_file(ctx.bin("rad-tokcheck"), "rad-tokcheck")
    gbnf = ctx.require_file(ctx.bin("rad-gbnf-check"), "rad-gbnf-check")
    chatparse = ctx.require_file(ctx.bin("rad-chatparse"), "rad-chatparse")
    rad_convert = ctx.require_file(ctx.bin("rad-convert"), "rad-convert")
    radiance = ctx.require_file(ctx.bin("radiance"), "radiance")

    tok_subset = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "nemotron35" / "tokenizer-subset.json",
        "tokenizer-subset.json",
    )
    tmpl_hy4 = ctx.require_file(
        ctx.repo_root / "tests" / "data" / "chat" / "hy4flash" / "chat_template.jinja",
        "hy4flash/chat_template.jinja",
    )

    cdir = ctx.case_dir("S3")
    corpus = write_text(cdir / "corpus.txt", "Calculate 6 * 7 and emit JSON.\n")
    r_tok = ctx.run([str(tokcheck), "--turns", "4", "--repeat", "1", str(tok_subset), str(corpus)])
    assert_rc(r_tok, 0, "S3 rad-tokcheck")
    assert "reference  identical" in r_tok.stdout and "0 difference(s)" in r_tok.stdout, r_tok.stdout

    schema = write_text(
        cdir / "schema.json",
        json.dumps(
            {
                "type": "object",
                "properties": {"result": {"type": "integer"}},
                "required": ["result"],
            }
        ),
    )
    r_gbnf = ctx.run(
        [
            str(gbnf),
            "--tokenizer",
            str(tok_subset),
            "--template",
            str(tmpl_hy4),
            "--schema",
            str(schema),
            "--walks",
            "2",
            "--walk-steps",
            "20",
            "--passes",
            "1",
            "--oracle",
            "cold",
        ]
    )
    assert_rc(r_gbnf, 0, "S3 rad-gbnf-check")
    assert "== all grammars" in r_gbnf.stdout and "0 mismatches" in r_gbnf.stdout, r_gbnf.stdout

    for effort in ("no_think", "high"):
        ctx_p = write_text(
            cdir / f"ctx_{effort}.json",
            json.dumps(
                {
                    "bos_token": "<｜hy_start:opensource｜>",
                    "eos_token": "<｜hy_end:opensource｜>",
                    "reasoning_effort": effort,
                    "add_generation_prompt": True,
                    "messages": [{"role": "user", "content": "Solve 6*7"}],
                }
            ),
        )
        r_raw = ctx.run([str(chatparse), "--render-raw", str(tmpl_hy4), "--context", str(ctx_p)])
        assert_rc(r_raw, 0, f"S3 render-raw {effort}")
        assert "Solve 6*7" in json.loads(r_raw.stdout)["prompt"]

    ckpt = create_mini_hy4_checkpoint(cdir / "ckpt", seed=103)
    rad_out = cdir / "chat_s3.rad"
    r_conv = ctx.run(
        [str(rad_convert), str(ckpt), "-o", str(rad_out), "--chat-template", str(tmpl_hy4), "--max-ctx", "64", "--max-tok", "16"],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(r_conv, 0, "S3 rad-convert")
    assert "wrote " in (r_conv.stdout + r_conv.stderr), r_conv.stdout + r_conv.stderr
    req_json = write_text(cdir / "req.json", json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8}))
    reply_txt = write_text(cdir / "reply.txt", "42")
    r_req = ctx.run([str(chatparse), "--request", str(req_json), "--rad", str(rad_out), "--home", str(ctx.radiance_home), "--reply", str(reply_txt)])
    assert_rc(r_req, 0, "S3 rad-chatparse --request")
    parsed_req = json.loads(r_req.stdout)
    assert "prompt" in parsed_req or "messages" in parsed_req or "replies" in parsed_req, parsed_req
    y = _write_basic_yaml(cdir / "s3.yaml", model_path=str(rad_out))
    r_cfg = ctx.run([str(radiance), "--config", str(y), "--check"])
    assert_rc(r_cfg, 0, "S3 radiance --check")
    assert "model hy4 =" in (r_cfg.stdout + r_cfg.stderr) and "tp 1" in (r_cfg.stdout + r_cfg.stderr)
    return "S3 completed: rad-tokcheck -> rad-gbnf-check -> rad-chatparse -> radiance --check"


def s4_dual_r9700_kernel_qualification(ctx: E2EContext) -> str:
    """S4 (F10,F11): Single-card (0, 1) & Dual-GPU (0,1) selftest + kbench qualification."""
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")

    cdir = ctx.case_dir("S4")
    for card in ("0", "1"):
        env = ctx.build_env(hip_visible=card)
        r_st = ctx.run([str(st), str(so), "--case", "gemm_bf16_nt_m16"], env=env, gpu=True, timeout=180)
        assert_rc(r_st, 0, f"S4 selftest GPU {card}")
        assert "  ok    " in r_st.stdout, r_st.stdout
        r_kb = ctx.run(
            [str(kb), "--home", str(ctx.radiance_home), "--fixture", str(rkb), "--kernels", "libr4d_hy4flash:libref", "--no-ref", "--op", "rmsnorm", "--max-cases", "1"],
            env=env,
            gpu=True,
            timeout=180,
        )
        assert_rad_kbench_passed(r_kb, f"S4 kbench GPU {card}")

    env_dual = ctx.build_env(hip_visible="0,1")
    r_full = ctx.run([str(st), str(so), "--jobs", "4"], env=env_dual, gpu=True, timeout=600)
    assert_rc(r_full, 0, "S4 selftest full dual GPU")
    assert "r4d_selftest" in r_full.stdout and "0 failure(s)" in r_full.stdout, r_full.stdout
    rep = cdir / "s4_kbench.md"
    r_kb_dual = ctx.run(
        [
            str(kb),
            "--home",
            str(ctx.radiance_home),
            "--fixture",
            str(rkb),
            "--kernels",
            "libr4d_hy4flash:libref",
            "--no-ref",
            "--strict",
            "--max-cases",
            "1",
            "--report",
            str(rep),
        ],
        env=env_dual,
        gpu=True,
        timeout=600,
    )
    assert_rad_kbench_passed(r_kb_dual, "S4 kbench full dual GPU")
    assert rep.is_file() and rep.stat().st_size > 0
    return "S4 completed: GPU 0, GPU 1, and dual-GPU (0,1) selftest + strict kbench qualified"


def s5_full_rdna4_isa_and_schema_diagnosis(ctx: E2EContext) -> str:
    """S5 (F14,F2): radisa unit + hwprobe (0 & 1) + check/check-all + collect+audit + schemas."""
    suite = ctx.require_isa_suite()
    cc = ctx.require_file(ctx.build_dir / "compile_commands.json", "compile_commands.json")
    probe = ctx.require_file(suite / "hwprobe" / "run_probes.sh", "hwprobe/run_probes.sh")
    r4d = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    spechub = ctx.require_file(ctx.kernel_so("spechub.so"), "spechub.so")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")

    cdir = ctx.case_dir("S5")
    # 1. radisa unit tests
    env_unit = ctx.build_env(extra={"PYTHONPATH": str(suite), "RAD_ISA_REQUIRE_LLVM": "1", "RAD_ISA_REQUIRE_CXX": "1"})
    assert_rc(
        ctx.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], env=env_unit, cwd=suite, timeout=300, sighup_dfl=True),
        0,
        "S5 radisa unit suite",
    )

    # 2. hwprobe GPU 0 & 1
    iters = "200" if ctx.isa_mode == "full" else "25"
    for card in ("0", "1"):
        out_p = cdir / f"hwprobe_{card}"
        env_p = ctx.build_env(hip_visible=card, extra={"ROCM_PATH": "/opt/rocm", "HWPROBE_ITERATIONS": iters})
        assert_rc(ctx.run(["bash", str(probe), str(out_p)], env=env_p, gpu=True, timeout=300), 0, f"S5 hwprobe GPU {card}")
        data = json.loads((out_p / "results.json").read_text(encoding="utf-8"))
        assert data.get("fixed_variants_ok") is True, data

    # 3. radisa check (fast) or check-all (full)
    cache_dir = ctx.scratch_dir / "radisa_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env_isa = ctx.build_env(extra={"PYTHONPATH": str(suite)})
    if ctx.isa_mode == "full":
        out_json = cdir / "check_all.json"
        assert_rc(
            ctx.run(
                [
                    sys.executable,
                    "-m",
                    "radisa",
                    "check-all",
                    "--compile-commands",
                    str(cc),
                    "--jobs",
                    "8",
                    "--timeout-per-file",
                    "2400",
                    "--exclude",
                    r"isa/launchreg_lib\.hip$",
                    "--cache-dir",
                    str(cache_dir),
                    "--format",
                    "json",
                    "--out",
                    str(out_json),
                ],
                env=env_isa,
                cwd=suite,
                timeout=3600,
            ),
            0,
            "S5 radisa check-all",
        )
    else:
        for rel in ("libr4d_hy4flash/r4d_dfly.hip", "libr4d_hy4flash/r4d_moe_iqr.hip", "plugin/spechub/spechub.hip"):
            tu = ctx.require_file(ctx.repo_root / rel, rel)
            assert_rc(
                ctx.run(
                    [sys.executable, "-m", "radisa", "check", str(tu), "--compile-commands", str(cc), "--cache-dir", str(cache_dir), "--timeout", "300"],
                    env=env_isa,
                    cwd=suite,
                    timeout=360,
                ),
                0,
                f"S5 radisa check {rel}",
            )

    # 4. radisa collect + audit (fresh non-existent output dirs)
    ev_dir = cdir / "evidence"
    an_dir = cdir / "analysis"
    artifacts = [str(spechub)]
    if ctx.isa_mode == "full":
        radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
        artifacts = [str(r4d), str(spechub), str(radiance)]
    assert_radisa_collect_and_audit_ok(ctx, suite, artifacts, ev_dir, an_dir, "S5")

    # 5. rad-schemas cross-check
    r_sch = ctx.run([str(rad_schemas), str(libref), str(r4d), str(spechub)])
    assert_rc(r_sch, 0, "S5 rad-schemas")
    assert "0 disagree." in r_sch.stdout, r_sch.stdout
    return f"S5 completed: ISA diagnosis ({ctx.isa_mode}) + collect/audit + rad-schemas passed"


def s6_simt_emu_and_host_avx_quant_equivalence(ctx: E2EContext) -> str:
    """S6 (F3,F12,F13): rad-avx-check + all 14 r4d_emu entries + quant_tcq_gpu_test."""
    avx_check = ctx.require_file(ctx.kernel_so("rad-avx-check"), "rad-avx-check")
    libref = ctx.require_file(ctx.kernel_so("libref.so"), "libref.so")
    libavx = ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so")
    tcq = ctx.require_file(ctx.test_bin("quant_tcq_gpu_test"), "quant_tcq_gpu_test")

    assert_avx_check_passed(ctx.run([str(avx_check), "--ref", str(libref), "--avx", str(libavx)], timeout=180), "S6 rad-avx-check")

    emu_names = (
        "r4d_emu_qsa",
        "r4d_emu_moefuse",
        "r4d_emu_kvres",
        "r4d_emu_dsa",
        "r4d_emu_attn_kv_sink",
        "r4d_emu_hy4",
        "r4d_emu_mla_sink",
        "r4d_emu_mla_kv",
        "r4d_emu_idxpool",
        "r4d_emu_qsafront",
        "r4d_emu_row",
        "r4d_emu_topk",
        "r4d_emu_sample",
    )
    env_cpu = ctx.build_env()
    for name in emu_names:
        b = ctx.require_file(ctx.emu_bin(name), name)
        tmo = 600 if name == "r4d_emu_mla_sink" else 180
        assert_r4d_emu_passed(name, ctx.run([str(b)], env=env_cpu, timeout=tmo))

    qsa = ctx.require_file(ctx.emu_bin("r4d_emu_qsa"), "r4d_emu_qsa")
    assert_r4d_emu_passed("r4d_emu_qsa", ctx.run([str(qsa), "sweep", "100"], env=env_cpu, timeout=900), sweep=True)

    assert_rad_test_passed(
        ctx.run([str(tcq), "-perf_"], env=ctx.build_env(hip_visible="0,1", extra={"RAD_TEST_STRICT": "1"}), gpu=True, timeout=900),
        "S6 quant_tcq_gpu_test",
    )
    return "S6 completed: rad-avx-check + all 14 r4d_emu entries + dual-GPU quant_tcq_gpu_test passed"


def s7_schema_doc_sync_and_ctest_gate(ctx: E2EContext) -> str:
    """S7 (F2,F13): rad-schemas + ops_doc_check.sh + ctest fast & gpu suites."""
    rad_schemas = ctx.require_file(ctx.bin("rad-schemas"), "rad-schemas")
    script = ctx.require_file(ctx.repo_root / "tools" / "ops_doc_check.sh", "ops_doc_check.sh")
    doc = ctx.require_file(ctx.repo_root / "docs" / "OPS.md", "docs/OPS.md")
    ctx.require_file(ctx.build_dir / "CTestTestfile.cmake", "CTestTestfile.cmake")

    plugins = [
        ctx.require_file(ctx.kernel_so("libref.so"), "libref.so"),
        ctx.require_file(ctx.kernel_so("libavx.so"), "libavx.so"),
        ctx.require_file(ctx.kernel_so("spechub.so"), "spechub.so"),
    ]
    r4d = ctx.kernel_so("libr4d_hy4flash.so")
    if r4d.exists():
        plugins.append(r4d)
    r_sch = ctx.run([str(rad_schemas)] + [str(p) for p in plugins])
    assert_rc(r_sch, 0, "S7 rad-schemas")
    assert "0 disagree." in r_sch.stdout, r_sch.stdout
    r_doc = ctx.run(["bash", str(script), str(doc), str(rad_schemas)] + [str(p) for p in plugins])
    assert_ops_doc_check_passed(r_doc, "S7 ops_doc_check")

    r_fast = ctx.run(
        ["ctest", "--test-dir", str(ctx.build_dir), "-L", "fast", "--no-tests=error", "--output-on-failure", "-j8"],
        env=ctx.build_env(),
        gpu=True,
        timeout=900,
    )
    assert_ctest_passed(r_fast, "S7 ctest -L fast")
    r_gpu = ctx.run(
        [
            "ctest",
            "--test-dir",
            str(ctx.build_dir),
            "-L",
            "gpu",
            "-E",
            "r4d_hy4flash_selftest|kbench",
            "--no-tests=error",
            "--output-on-failure",
        ],
        env=ctx.build_env(hip_visible="0,1"),
        gpu=True,
        timeout=1200,
    )
    assert_ctest_passed(r_gpu, "S7 ctest -L gpu")
    return "S7 completed: schemas, OPS.md sync, ctest -L fast, and ctest -L gpu passed"


def s8_calibration_and_kld_scoring_workflow(ctx: E2EContext) -> str:
    """S8 (F6,F13): calib_st2gram + hf_logits_to_kld + hyv4flash_calib_test + hyv4flash_convert_test."""
    st2gram = ctx.require_file(ctx.repo_root / "tools" / "calib_st2gram.py", "calib_st2gram.py")
    kld_py = ctx.require_file(ctx.repo_root / "tools" / "hf_logits_to_kld.py", "hf_logits_to_kld.py")
    calib_test = ctx.require_file(ctx.test_bin("hyv4flash_calib_test"), "hyv4flash_calib_test")
    conv_test = ctx.require_file(ctx.test_bin("hyv4flash_convert_test"), "hyv4flash_convert_test")
    kld_test = ctx.require_file(ctx.repo_root / "tests" / "hf_logits_to_kld_test.py", "hf_logits_to_kld_test.py")

    cdir = ctx.case_dir("S8")
    gram_in = cdir / "sites"
    write_calib_site_safetensors(gram_in / "s0.safetensors", k=16, rows=64, linears=("blk.0.attn_q_a", "blk.0.attn_gate"))
    assert_rc(ctx.run([sys.executable, str(st2gram), str(gram_in)]), 0, "S8 calib_st2gram")
    wfile = write_text(cdir / "w.txt", "blk.0.attn_q_a\nblk.0.attn_gate\n")
    assert_rc(ctx.run([sys.executable, str(st2gram), str(gram_in), "--check", "--weights", str(wfile)]), 0, "S8 calib_st2gram --check")

    env_cpu = ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"})
    assert_rad_test_passed(ctx.run([str(calib_test)], env=env_cpu, timeout=180), "S8 hyv4flash_calib_test")
    assert_rad_test_passed(ctx.run([str(conv_test)], env=env_cpu, timeout=180), "S8 hyv4flash_convert_test")

    r_kld_t = ctx.run([sys.executable, str(kld_test)])
    if r_kld_t.returncode == 77:
        raise SkipTest("numpy not installed for hf_logits_to_kld_test.py")
    assert_rc(r_kld_t, 0, "S8 hf_logits_to_kld_test.py")
    assert "hf_logits_to_kld_test: ok" in r_kld_t.stdout, r_kld_t.stdout

    V = 24
    lines = []
    for i, ids in enumerate(([1, 2, 3, 4, 5], [2, 4, 6, 8])):
        write_npy_f32(cdir / f"doc{i}.npy", [[0.1 * ((r + c) % 7) for c in range(V)] for r in range(len(ids))])
        lines.append(json.dumps({"ids": ids, "source": f"doc{i}"}))
    docs_jsonl = write_text(cdir / "corpus.jsonl", "\n".join(lines) + "\n")
    assert_rc(
        ctx.run([sys.executable, str(kld_py), str(cdir / "kld_full"), "--docs", str(docs_jsonl), "--logits-dir", str(cdir), "--top", "0"]),
        0,
        "S8 hf_logits_to_kld --top 0",
    )
    assert_rc(
        ctx.run([sys.executable, str(kld_py), str(cdir / "kld_top8"), "--docs", str(docs_jsonl), "--logits-dir", str(cdir), "--top", "8"]),
        0,
        "S8 hf_logits_to_kld --top 8",
    )
    return "S8 completed: calibration + KLD reference + C++ calib/convert tests passed"


def get_cases() -> List[TestCase]:
    return [
        TestCase("T4-S1", 4, "F1,F5,F6,F9", "S1: End-to-End Quantisation, Conversion & Container Inspection Pipeline", s1_quant_convert_inspect_config),
        TestCase("T4-S2", 4, "F7,F8,F9,F13", "S2: Multimodal Vision + Control Vector + KV-i8 Dual-Card Workflow", s2_multimodal_cvec_kvi8_dual_card_workflow),
        TestCase("T4-S3", 4, "F4,F9", "S3: Tokenizer, GBNF Grammar & Chat Template Compliance Pipeline", s3_tokenizer_gbnf_chat_compliance_pipeline),
        TestCase("T4-S4", 4, "F10,F11", "S4: Dual-R9700 Single-Card & TP2 Kernel Qualification", s4_dual_r9700_kernel_qualification),
        TestCase("T4-S5", 4, "F14,F2", "S5: Full RDNA4 ISA Static & Hardware Diagnosis Workflow", s5_full_rdna4_isa_and_schema_diagnosis),
        TestCase("T4-S6", 4, "F3,F12,F13", "S6: SIMT Fiber Emulator & Host AVX/Quant Equivalence Workflow", s6_simt_emu_and_host_avx_quant_equivalence),
        TestCase("T4-S7", 4, "F2,F13", "S7: Schema Consistency, Documentation Sync & CTest Gate", s7_schema_doc_sync_and_ctest_gate),
        TestCase("T4-S8", 4, "F6,F13", "S8: Calibration & KLD Scoring End-to-End Workflow", s8_calibration_and_kld_scoring_workflow),
    ]
