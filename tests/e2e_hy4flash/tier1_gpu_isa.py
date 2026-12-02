"""Tier 1 Happy-Path E2E tests for Features F10..F14 (>= 5 tests per feature = 25 tests)."""

from __future__ import annotations

import json
import sys
from typing import List

from harness import (
    E2EContext,
    SkipTest,
    TestCase,
    assert_ctest_passed,
    assert_r4d_emu_passed,
    assert_rad_kbench_passed,
    assert_rad_test_passed,
    assert_radisa_collect_and_audit_ok,
    assert_rc,
)


# ---------------------------------------------------------------------------
# F10: r4d_hy4flash_selftest (GPU 0, GPU 1, Dual-GPU 0,1)
# ---------------------------------------------------------------------------

def t1_f10_help(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    res = ctx.run([str(st), "--help"])
    assert_rc(res, 0, "r4d_hy4flash_selftest --help")
    assert "usage" in (res.stdout + res.stderr).lower(), res.stdout + res.stderr
    return "r4d_hy4flash_selftest --help printed usage"


def t1_f10_gpu0_smoke(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    env = ctx.build_env(hip_visible="0")
    for case in ("prefetch", "gemm_bf16_nt_m16"):
        res = ctx.run([str(st), str(so), "--case", case], env=env, gpu=True, timeout=180)
        assert_rc(res, 0, f"selftest GPU 0 --case {case}")
        assert "  ok    " in res.stdout, res.stdout
    return "r4d_hy4flash_selftest GPU 0 smoke cases passed"


def t1_f10_gpu1_smoke(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    env = ctx.build_env(hip_visible="1")
    for case in ("rmsnorm_ihc_junction_bf16", "mla_project_kv_bf16"):
        res = ctx.run([str(st), str(so), "--case", case], env=env, gpu=True, timeout=180)
        assert_rc(res, 0, f"selftest GPU 1 --case {case}")
        assert "  ok    " in res.stdout, res.stdout
    return "r4d_hy4flash_selftest GPU 1 smoke cases passed"


def t1_f10_dual_gpu_collectives(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    env = ctx.build_env(hip_visible="0,1")
    for case in ("ar_oneshot_2rank_exact", "ar_gather_2rank", "ar_rmsnorm_ihc_junction"):
        res = ctx.run([str(st), str(so), "--case", case], env=env, gpu=True, timeout=180)
        assert_rc(res, 0, f"selftest dual GPU --case {case}")
        assert "  ok    " in res.stdout, res.stdout
    return "r4d_hy4flash_selftest dual-GPU (0,1) 2-rank collectives passed"


def t1_f10_full_isolated_dual_gpu(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    env = ctx.build_env(hip_visible="0,1")
    res = ctx.run([str(st), str(so), "--jobs", "4"], env=env, gpu=True, timeout=900)
    assert_rc(res, 0, "selftest full dual GPU")
    assert "r4d_selftest" in res.stdout and "0 failure(s)" in res.stdout, res.stdout
    return "r4d_hy4flash_selftest full isolated suite passed on dual GPU (0,1)"


# ---------------------------------------------------------------------------
# F11: rad-kbench (kernels_hy4.rkb, GPU 0, GPU 1, Dual-GPU 0,1)
# ---------------------------------------------------------------------------

def t1_f11_help(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    res = ctx.run([str(kb), "--help"])
    assert_rc(res, 0, "rad-kbench --help")
    assert "--fixture" in res.stdout and "--kernels" in res.stdout, res.stdout
    return "rad-kbench --help printed usage"


def t1_f11_gpu0_scoped(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    res = ctx.run(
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
            "rmsnorm",
            "--max-cases",
            "1",
        ],
        env=ctx.build_env(hip_visible="0"),
        gpu=True,
        timeout=180,
    )
    assert_rad_kbench_passed(res, "rad-kbench GPU 0 rmsnorm")
    return "rad-kbench GPU 0 rmsnorm replay passed"


def t1_f11_gpu1_scoped(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    res = ctx.run(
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
            "mla_project_kv",
            "--max-cases",
            "1",
        ],
        env=ctx.build_env(hip_visible="1"),
        gpu=True,
        timeout=180,
    )
    assert_rad_kbench_passed(res, "rad-kbench GPU 1 mla_project_kv")
    return "rad-kbench GPU 1 mla_project_kv replay passed"


def t1_f11_dual_gpu_scoped(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    res = ctx.run(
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
        env=ctx.build_env(hip_visible="0,1"),
        gpu=True,
        timeout=180,
    )
    assert_rad_kbench_passed(res, "rad-kbench dual GPU ihc_")
    assert "2 device(s)" in res.stdout + res.stderr, res.stdout + res.stderr
    return "rad-kbench dual-GPU (0,1) ihc_ replay saw 2 devices and passed"


def t1_f11_strict_and_report(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    cdir = ctx.case_dir("T1-F11-05")
    rep = cdir / "kbench_report.md"
    res = ctx.run(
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
            "--op",
            "add",
            "--max-cases",
            "1",
            "--report",
            str(rep),
        ],
        env=ctx.build_env(hip_visible="0"),
        gpu=True,
        timeout=180,
    )
    assert_rad_kbench_passed(res, "rad-kbench --strict --report")
    assert rep.is_file() and rep.stat().st_size > 0
    return "rad-kbench --strict --report generated non-empty report"


# ---------------------------------------------------------------------------
# F12: r4d_emu SIMT Fiber Emulator Suite (all 13+1 entries)
# ---------------------------------------------------------------------------

def t1_f12_core_emu_group1(ctx: E2EContext) -> str:
    names = ("r4d_emu_qsa", "r4d_emu_moefuse", "r4d_emu_kvres", "r4d_emu_dsa", "r4d_emu_attn_kv_sink")
    env = ctx.build_env()
    for name in names:
        b = ctx.require_file(ctx.emu_bin(name), name)
        assert_r4d_emu_passed(name, ctx.run([str(b)], env=env, timeout=180))
    return f"Passed 5 core r4d_emu binaries: {', '.join(names)}"


def t1_f12_libref_dependent_emu_group2(ctx: E2EContext) -> str:
    names = ("r4d_emu_hy4", "r4d_emu_mla_kv", "r4d_emu_idxpool")
    env = ctx.build_env()
    for name in names:
        b = ctx.require_file(ctx.emu_bin(name), name)
        assert_r4d_emu_passed(name, ctx.run([str(b)], env=env, timeout=180))
    return f"Passed RADIANCE_HOME r4d_emu binaries: {', '.join(names)}"


def t1_f12_remaining_emu_group3(ctx: E2EContext) -> str:
    names = ("r4d_emu_qsafront", "r4d_emu_row", "r4d_emu_topk", "r4d_emu_sample")
    env = ctx.build_env()
    for name in names:
        b = ctx.require_file(ctx.emu_bin(name), name)
        assert_r4d_emu_passed(name, ctx.run([str(b)], env=env, timeout=180))
    return f"Passed r4d_emu binaries: {', '.join(names)}"


def t1_f12_mla_sink_and_quick_flags(ctx: E2EContext) -> str:
    mla_sink = ctx.require_file(ctx.emu_bin("r4d_emu_mla_sink"), "r4d_emu_mla_sink")
    topk = ctx.require_file(ctx.emu_bin("r4d_emu_topk"), "r4d_emu_topk")
    env = ctx.build_env()
    assert_r4d_emu_passed("r4d_emu_mla_sink", ctx.run([str(mla_sink), "quick"], env=env, timeout=300))
    assert_r4d_emu_passed("r4d_emu_topk", ctx.run([str(topk), "--quick"], env=env, timeout=180))
    return "r4d_emu_mla_sink quick and r4d_emu_topk --quick passed"


def t1_f12_qsa_sweep_100(ctx: E2EContext) -> str:
    qsa = ctx.require_file(ctx.emu_bin("r4d_emu_qsa"), "r4d_emu_qsa")
    assert_r4d_emu_passed("r4d_emu_qsa", ctx.run([str(qsa), "sweep", "100"], env=ctx.build_env(), timeout=900), sweep=True)
    return "r4d_emu_qsa sweep 100 passed"


# ---------------------------------------------------------------------------
# F13: CTest Suite & R3 Compiled Tests
# ---------------------------------------------------------------------------

def t1_f13_ctest_fast(ctx: E2EContext) -> str:
    ctx.require_file(ctx.build_dir / "CTestTestfile.cmake", "CTestTestfile.cmake")
    res = ctx.run(
        ["ctest", "--test-dir", str(ctx.build_dir), "-L", "fast", "--no-tests=error", "--output-on-failure", "-j8"],
        env=ctx.build_env(),
        gpu=True,
        timeout=900,
    )
    assert_ctest_passed(res, "ctest -L fast")
    return "ctest -L fast passed 100%"


def t1_f13_ctest_gpu_cards(ctx: E2EContext) -> str:
    ctx.require_file(ctx.build_dir / "CTestTestfile.cmake", "CTestTestfile.cmake")
    res = ctx.run(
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
    assert_ctest_passed(res, "ctest -L gpu")
    return "ctest -L gpu card suite passed"


def t1_f13_r3_cpu_arch_binaries(ctx: E2EContext) -> str:
    bins = ("cvec_test", "mm_test", "hyv4flash_arch_test", "abi_layout_test", "plugin_test")
    env = ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"})
    for name in bins:
        b = ctx.require_file(ctx.test_bin(name), name)
        assert_rad_test_passed(ctx.run([str(b)], env=env, timeout=180), name)
    return f"Passed R3/ABI/plugin CPU test binaries: {', '.join(bins)}"


def t1_f13_r3_calib_convert_kld(ctx: E2EContext) -> str:
    env = ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"})
    for name in ("hyv4flash_calib_test", "hyv4flash_convert_test"):
        b = ctx.require_file(ctx.test_bin(name), name)
        assert_rad_test_passed(ctx.run([str(b)], env=env, timeout=180), name)
    kld_py = ctx.require_file(ctx.repo_root / "tests" / "hf_logits_to_kld_test.py", "hf_logits_to_kld_test.py")
    r_kld = ctx.run([sys.executable, str(kld_py)])
    if r_kld.returncode == 77:
        raise SkipTest("numpy not installed; hf_logits_to_kld_test.py returned 77")
    assert_rc(r_kld, 0, "hf_logits_to_kld_test.py")
    assert "hf_logits_to_kld_test: ok" in r_kld.stdout, r_kld.stdout
    return "hyv4flash_calib_test, hyv4flash_convert_test, and hf_logits_to_kld_test.py passed"


def t1_f13_quant_tcq_dual_gpu(ctx: E2EContext) -> str:
    tcq = ctx.require_file(ctx.test_bin("quant_tcq_gpu_test"), "quant_tcq_gpu_test")
    res = ctx.run(
        [str(tcq), "-perf_"],
        env=ctx.build_env(hip_visible="0,1", extra={"RAD_TEST_STRICT": "1"}),
        gpu=True,
        timeout=900,
    )
    assert_rad_test_passed(res, "quant_tcq_gpu_test dual GPU")
    return "quant_tcq_gpu_test passed on dual GPU (0,1)"


# ---------------------------------------------------------------------------
# F14: radiance-rdna4-isa-suite
# ---------------------------------------------------------------------------

def t1_f14_radisa_unit_suite(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    env = ctx.build_env(
        extra={
            "PYTHONPATH": str(suite),
            "RAD_ISA_REQUIRE_LLVM": "1",
            "RAD_ISA_REQUIRE_CXX": "1",
        }
    )
    res = ctx.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        env=env,
        cwd=suite,
        timeout=300,
        sighup_dfl=True,
    )
    assert_rc(res, 0, "radisa unit suite")
    return "radisa unit suite passed with SIGHUP=SIG_DFL"


def t1_f14_hwprobe_gpu0(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    probe = ctx.require_file(suite / "hwprobe" / "run_probes.sh", "hwprobe/run_probes.sh")
    cdir = ctx.case_dir("T1-F14-02")
    out_dir = cdir / "hwprobe_gpu0"
    iters = "200" if ctx.isa_mode == "full" else "25"
    res = ctx.run(
        ["bash", str(probe), str(out_dir)],
        env=ctx.build_env(hip_visible="0", extra={"ROCM_PATH": "/opt/rocm", "HWPROBE_ITERATIONS": iters}),
        gpu=True,
        timeout=300,
    )
    assert_rc(res, 0, "hwprobe GPU 0")
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert data.get("fixed_variants_ok") is True, data
    return f"hwprobe GPU 0 passed ({iters} iterations)"


def t1_f14_hwprobe_gpu1(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    probe = ctx.require_file(suite / "hwprobe" / "run_probes.sh", "hwprobe/run_probes.sh")
    cdir = ctx.case_dir("T1-F14-03")
    out_dir = cdir / "hwprobe_gpu1"
    iters = "200" if ctx.isa_mode == "full" else "25"
    res = ctx.run(
        ["bash", str(probe), str(out_dir)],
        env=ctx.build_env(hip_visible="1", extra={"ROCM_PATH": "/opt/rocm", "HWPROBE_ITERATIONS": iters}),
        gpu=True,
        timeout=300,
    )
    assert_rc(res, 0, "hwprobe GPU 1")
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert data.get("fixed_variants_ok") is True, data
    return f"hwprobe GPU 1 passed ({iters} iterations)"


def t1_f14_radisa_check_or_check_all(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    cc = ctx.require_file(ctx.build_dir / "compile_commands.json", "compile_commands.json")
    cache_dir = ctx.scratch_dir / "radisa_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = ctx.build_env(extra={"PYTHONPATH": str(suite)})
    if ctx.isa_mode == "full":
        cdir = ctx.case_dir("T1-F14-04")
        out_json = cdir / "check_all.json"
        res = ctx.run(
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
            env=env,
            cwd=suite,
            timeout=3600,
        )
        assert_rc(res, 0, "radisa check-all")
        return "radisa check-all passed across compile_commands.json"

    for rel in ("libr4d_hy4flash/r4d_dfly.hip", "libr4d_hy4flash/r4d_moe_iqr.hip", "plugin/spechub/spechub.hip"):
        tu = ctx.require_file(ctx.repo_root / rel, rel)
        res = ctx.run(
            [
                sys.executable,
                "-m",
                "radisa",
                "check",
                str(tu),
                "--compile-commands",
                str(cc),
                "--cache-dir",
                str(cache_dir),
                "--timeout",
                "240",
            ],
            env=env,
            cwd=suite,
            timeout=300,
        )
        assert_rc(res, 0, f"radisa check {rel}")
    return "radisa check (fast mode) passed on r4d_dfly.hip, r4d_moe_iqr.hip, spechub.hip"


def t1_f14_radisa_collect_and_audit(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    spechub = ctx.require_file(ctx.kernel_so("spechub.so"), "spechub.so")
    artifacts = [str(spechub)]
    if ctx.isa_mode == "full":
        r4d = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
        radiance = ctx.require_file(ctx.bin("radiance"), "radiance")
        artifacts = [str(r4d), str(spechub), str(radiance)]
    cdir = ctx.case_dir("T1-F14-05")
    ev_dir = cdir / "evidence"
    an_dir = cdir / "analysis"
    assert_radisa_collect_and_audit_ok(ctx, suite, artifacts, ev_dir, an_dir, "T1-F14-05")
    return f"radisa collect + audit passed ({ctx.isa_mode} mode)"


def get_cases() -> List[TestCase]:
    return [
        # F10
        TestCase("T1-F10-01", 1, "F10", "r4d_hy4flash_selftest --help prints usage and exits 0", t1_f10_help),
        TestCase("T1-F10-02", 1, "F10", "r4d_hy4flash_selftest GPU 0 single-card smoke passes", t1_f10_gpu0_smoke),
        TestCase("T1-F10-03", 1, "F10", "r4d_hy4flash_selftest GPU 1 single-card smoke passes", t1_f10_gpu1_smoke),
        TestCase("T1-F10-04", 1, "F10", "r4d_hy4flash_selftest dual-GPU (0,1) 2-rank collectives pass", t1_f10_dual_gpu_collectives),
        TestCase("T1-F10-05", 1, "F10", "r4d_hy4flash_selftest full isolated suite passes on dual GPU", t1_f10_full_isolated_dual_gpu),
        # F11
        TestCase("T1-F11-01", 1, "F11", "rad-kbench --help prints usage and exits 0", t1_f11_help),
        TestCase("T1-F11-02", 1, "F11", "rad-kbench GPU 0 scoped rmsnorm replay passes", t1_f11_gpu0_scoped),
        TestCase("T1-F11-03", 1, "F11", "rad-kbench GPU 1 scoped mla_project_kv replay passes", t1_f11_gpu1_scoped),
        TestCase("T1-F11-04", 1, "F11", "rad-kbench dual-GPU (0,1) sees 2 devices and passes ihc_", t1_f11_dual_gpu_scoped),
        TestCase("T1-F11-05", 1, "F11", "rad-kbench --strict --report writes non-empty report", t1_f11_strict_and_report),
        # F12
        TestCase("T1-F12-01", 1, "F12", "r4d_emu core binaries (qsa/moefuse/kvres/dsa/attn_kv_sink) pass", t1_f12_core_emu_group1),
        TestCase("T1-F12-02", 1, "F12", "r4d_emu RADIANCE_HOME binaries (hy4/mla_kv/idxpool) pass", t1_f12_libref_dependent_emu_group2),
        TestCase("T1-F12-03", 1, "F12", "r4d_emu qsafront/row/topk/sample binaries pass", t1_f12_remaining_emu_group3),
        TestCase("T1-F12-04", 1, "F12", "r4d_emu_mla_sink quick and r4d_emu_topk --quick pass", t1_f12_mla_sink_and_quick_flags),
        TestCase("T1-F12-05", 1, "F12", "r4d_emu_qsa sweep 100 passes", t1_f12_qsa_sweep_100),
        # F13
        TestCase("T1-F13-01", 1, "F13", "ctest -L fast passes 100%", t1_f13_ctest_fast),
        TestCase("T1-F13-02", 1, "F13", "ctest -L gpu card suite passes", t1_f13_ctest_gpu_cards),
        TestCase("T1-F13-03", 1, "F13", "R3 & ABI CPU compiled binaries pass with RAD_TEST_STRICT=1", t1_f13_r3_cpu_arch_binaries),
        TestCase("T1-F13-04", 1, "F13", "R3 calib, convert, and KLD tests pass", t1_f13_r3_calib_convert_kld),
        TestCase("T1-F13-05", 1, "F13", "quant_tcq_gpu_test passes on dual GPU (0,1)", t1_f13_quant_tcq_dual_gpu),
        # F14
        TestCase("T1-F14-01", 1, "F14", "radisa unit suite passes with SIGHUP=SIG_DFL", t1_f14_radisa_unit_suite),
        TestCase("T1-F14-02", 1, "F14", "hwprobe passes on GPU 0 (gfx1201)", t1_f14_hwprobe_gpu0),
        TestCase("T1-F14-03", 1, "F14", "hwprobe passes on GPU 1 (gfx1201)", t1_f14_hwprobe_gpu1),
        TestCase("T1-F14-04", 1, "F14", "radisa check / check-all passes on Hy4 HIP units", t1_f14_radisa_check_or_check_all),
        TestCase("T1-F14-05", 1, "F14", "radisa collect + audit passes with 0 error findings", t1_f14_radisa_collect_and_audit),
    ]
