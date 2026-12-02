"""Tier 2 Boundary, Corner & Negative Graceful-Error E2E tests for Features F10..F14
(>= 5 tests per feature = 25 tests).
"""

from __future__ import annotations

import sys
from typing import List

from harness import (
    E2EContext,
    TestCase,
    assert_r4d_emu_passed,
    assert_rad_kbench_passed,
    assert_rad_test_passed,
    assert_rc,
)


# ---------------------------------------------------------------------------
# F10: r4d_hy4flash_selftest negative & boundary
# ---------------------------------------------------------------------------

def t2_f10_unknown_case_skips(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    res = ctx.run([str(st), str(so), "--case", "nonexistent_row_xyz"], env=ctx.build_env(hip_visible="0"), gpu=True)
    assert_rc(res, 2, "selftest unknown --case")
    return "r4d_hy4flash_selftest unknown --case returned CH_SKIP (2) cleanly"


def t2_f10_missing_plugin(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    res = ctx.run([str(st), str(ctx.scratch_dir / "missing_libr4d.so")], env=ctx.build_env(rocr_visible="99"))
    assert_rc(res, 1, "selftest missing plugin")
    return "r4d_hy4flash_selftest missing plugin exited 1"


def t2_f10_bad_jobs_and_extra_positional(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    r_jobs = ctx.run([str(st), str(so), "--jobs", "-1"], env=ctx.build_env(rocr_visible="99"))
    assert_rc(r_jobs, 2, "selftest --jobs -1")
    r_extra = ctx.run([str(st), str(so), str(so)], env=ctx.build_env(rocr_visible="99"))
    assert_rc(r_extra, 2, "selftest extra positional")
    return "r4d_hy4flash_selftest rejected --jobs -1 and extra positional with exit 2"


def t2_f10_unsupported_list_flag(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    res = ctx.run([str(st), str(so), "--list"], env=ctx.build_env(rocr_visible="99"))
    assert_rc(res, 2, "selftest unsupported --list")
    return "r4d_hy4flash_selftest rejected unsupported --list with exit 2"


def t2_f10_rank_mismatch_skips(ctx: E2EContext) -> str:
    st = ctx.require_file(ctx.bin("r4d_hy4flash_selftest"), "r4d_hy4flash_selftest")
    so = ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    r_2on1 = ctx.run(
        [str(st), str(so), "--case", "ar_oneshot_2rank_exact"],
        env=ctx.build_env(hip_visible="0"),
        gpu=True,
        timeout=120,
    )
    assert_rc(r_2on1, 2, "selftest 2rank on 1 card")
    r_4on2 = ctx.run(
        [str(st), str(so), "--case", "ar_oneshot_4rank_exact"],
        env=ctx.build_env(hip_visible="0,1"),
        gpu=True,
        timeout=120,
    )
    assert_rc(r_4on2, 2, "selftest 4rank on 2 cards")
    return "r4d_hy4flash_selftest skipped 2-rank on 1 card & 4-rank on 2 cards (CH_SKIP=2)"


# ---------------------------------------------------------------------------
# F11: rad-kbench negative & boundary
# ---------------------------------------------------------------------------

def t2_f11_missing_fixture(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    res = ctx.run(
        [str(kb), "--home", str(ctx.radiance_home), "--fixture", str(ctx.scratch_dir / "missing.rkb")],
        env=ctx.build_env(rocr_visible="99"),
    )
    assert_rc(res, 1, "rad-kbench missing fixture")
    return "rad-kbench on missing fixture exited 1"


def t2_f11_invalid_kv_cache_dtype(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    res = ctx.run([str(kb), "--kv-cache-dtype", "fp4"], env=ctx.build_env(rocr_visible="99"))
    assert_rc(res, 2, "rad-kbench --kv-cache-dtype fp4")
    return "rad-kbench rejected --kv-cache-dtype fp4 with exit 2"


def t2_f11_conflicting_flags(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    cdir = ctx.case_dir("T2-F11-03")
    for args in (
        ["-m", "foo.rad", "--fixture", "bar.rkb"],
        ["--timing-only", "--record", str(cdir / "out.rkb"), "-m", "foo.rad"],
        ["--record", str(cdir / "out.rkb")],
    ):
        res = ctx.run([str(kb)] + args, env=ctx.build_env(rocr_visible="99"))
        assert_rc(res, 2, f"rad-kbench conflict {args}")
    return "rad-kbench rejected conflicting -m/--fixture/--timing-only/--record flags with exit 2"


def t2_f11_tiny_max_bytes_boundary(ctx: E2EContext) -> str:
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
            "--max-bytes",
            "1",
        ],
        env=ctx.build_env(hip_visible="0"),
        gpu=True,
        timeout=120,
    )
    assert_rad_kbench_passed(res, "rad-kbench --max-bytes 1", require_checked=False)
    return "rad-kbench --max-bytes 1 skipped oversized cases without OOM/crash"


def t2_f11_unknown_op_and_unknown_kernel(ctx: E2EContext) -> str:
    kb = ctx.require_file(ctx.bin("rad-kbench"), "rad-kbench")
    ctx.require_file(ctx.kernel_so("libr4d_hy4flash.so"), "libr4d_hy4flash.so")
    rkb = ctx.require_file(ctx.radiance_home / "kernels_hy4.rkb", "kernels_hy4.rkb")
    r_op = ctx.run(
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
            "nonexistent_op_xyz",
        ],
        env=ctx.build_env(hip_visible="0"),
        gpu=True,
        timeout=120,
    )
    assert_rad_kbench_passed(r_op, "rad-kbench unknown --op", require_checked=False)
    r_kern = ctx.run(
        [
            str(kb),
            "--home",
            str(ctx.radiance_home),
            "--fixture",
            str(rkb),
            "--kernels",
            "nonexistent_kernel_plugin",
            "--op",
            "add",
        ],
        env=ctx.build_env(hip_visible="0"),
        gpu=True,
        timeout=120,
    )
    assert_rc(r_kern, 1, "rad-kbench unknown --kernels")
    return "rad-kbench handled unknown --op (0) and unknown --kernels (1) cleanly"


# ---------------------------------------------------------------------------
# F12: r4d_emu negative & boundary
# ---------------------------------------------------------------------------

def t2_f12_hy4_bad_radiance_home(ctx: E2EContext) -> str:
    hy4 = ctx.require_file(ctx.emu_bin("r4d_emu_hy4"), "r4d_emu_hy4")
    res = ctx.run([str(hy4)], env=ctx.build_env(radiance_home=str(ctx.scratch_dir / "no_home")))
    assert_rc(res, 1, "r4d_emu_hy4 bad RADIANCE_HOME")
    return "r4d_emu_hy4 failed gracefully (exit 1) when RADIANCE_HOME is invalid"


def t2_f12_mla_kv_bad_radiance_home(ctx: E2EContext) -> str:
    mla_kv = ctx.require_file(ctx.emu_bin("r4d_emu_mla_kv"), "r4d_emu_mla_kv")
    res = ctx.run([str(mla_kv)], env=ctx.build_env(radiance_home=str(ctx.scratch_dir / "no_home")))
    assert_rc(res, 1, "r4d_emu_mla_kv bad RADIANCE_HOME")
    return "r4d_emu_mla_kv failed gracefully (exit 1) when RADIANCE_HOME is invalid"


def t2_f12_idxpool_oob_case_idx(ctx: E2EContext) -> str:
    idxpool = ctx.require_file(ctx.emu_bin("r4d_emu_idxpool"), "r4d_emu_idxpool")
    res = ctx.run([str(idxpool), "999999"], env=ctx.build_env())
    assert_r4d_emu_passed("r4d_emu_idxpool", res, require_nonzero=False)
    return "r4d_emu_idxpool 999999 handled out-of-range index without crash"


def t2_f12_qsafront_oob_case_idx(ctx: E2EContext) -> str:
    qsafront = ctx.require_file(ctx.emu_bin("r4d_emu_qsafront"), "r4d_emu_qsafront")
    res = ctx.run([str(qsafront), "999999"], env=ctx.build_env())
    assert_r4d_emu_passed("r4d_emu_qsafront", res, require_nonzero=False)
    return "r4d_emu_qsafront 999999 handled out-of-range index without crash"


def t2_f12_qsa_sweep_boundary(ctx: E2EContext) -> str:
    qsa = ctx.require_file(ctx.emu_bin("r4d_emu_qsa"), "r4d_emu_qsa")
    env = ctx.build_env()
    assert_r4d_emu_passed("r4d_emu_qsa", ctx.run([str(qsa), "sweep", "1"], env=env, timeout=120), require_nonzero=True, sweep=True)
    assert_r4d_emu_passed("r4d_emu_qsa", ctx.run([str(qsa), "sweep", "0"], env=env, timeout=120), require_nonzero=False, sweep=True)
    return "r4d_emu_qsa sweep 1 and sweep 0 boundaries exited 0 cleanly"


# ---------------------------------------------------------------------------
# F13: CTest / rad_test.h negative & boundary
# ---------------------------------------------------------------------------

def t2_f13_rad_test_list(ctx: E2EContext) -> str:
    cvec_test = ctx.require_file(ctx.test_bin("cvec_test"), "cvec_test")
    res = ctx.run([str(cvec_test), "--list"], env=ctx.build_env(rocr_visible="99"))
    assert_rc(res, 0, "cvec_test --list")
    assert "the_published_shape_loads_and_is_normalised" in res.stdout, res.stdout
    return "cvec_test --list enumerated cases without executing"


def t2_f13_rad_test_sharding_and_bad_flags(ctx: E2EContext) -> str:
    cvec_test = ctx.require_file(ctx.test_bin("cvec_test"), "cvec_test")
    env = ctx.build_env(rocr_visible="99")
    assert_rad_test_passed(ctx.run([str(cvec_test), "--shard", "0/2"], env=env), "cvec_test --shard 0/2")
    assert_rad_test_passed(ctx.run([str(cvec_test), "--shard", "1/2"], env=env), "cvec_test --shard 1/2")
    assert_rc(ctx.run([str(cvec_test), "--shard", "2/2"], env=env), 2, "cvec_test --shard 2/2")
    assert_rc(ctx.run([str(cvec_test), "--unknown-flag"], env=env), 2, "cvec_test --unknown-flag")
    return "cvec_test sharding (0/2, 1/2 -> 0) and invalid args (2/2, --unknown -> 2) verified"


def t2_f13_quant_tcq_no_card_refusal_and_skip(ctx: E2EContext) -> str:
    tcq = ctx.require_file(ctx.test_bin("quant_tcq_gpu_test"), "quant_tcq_gpu_test")
    env = ctx.build_env(rocr_visible="99", extra={"RAD_TEST_STRICT": "1"})
    assert_rad_test_passed(ctx.run([str(tcq), "a_missing_card_is_refused"], env=env), "quant_tcq missing card refusal")
    r_skip = ctx.run([str(tcq), "the_card_writes_the_hosts_bytes"], env=env)
    assert_rc(r_skip, (0, 77), "quant_tcq card case skipped with ROCR_VISIBLE_DEVICES=99")
    assert "SKIP" in r_skip.stderr, r_skip.stderr
    return "quant_tcq_gpu_test verified card refusal (0) and ROCR_VISIBLE_DEVICES=99 SKIP"


def t2_f13_cpu_budget_enforcement(ctx: E2EContext) -> str:
    conv_test = ctx.require_file(ctx.test_bin("hyv4flash_convert_test"), "hyv4flash_convert_test")
    env = ctx.build_env(rocr_visible="99", extra={"RAD_TEST_CPU_BUDGET": "0.0001"})
    res = ctx.run([str(conv_test)], env=env, timeout=120)
    assert_rc(res, 1, "RAD_TEST_CPU_BUDGET=0.0001")
    assert "RAD_TEST_CPU_BUDGET" in res.stderr, res.stderr
    return "RAD_TEST_CPU_BUDGET tripwire triggered exit 1 cleanly"


def t2_f13_strict_vs_non_strict_missing_home(ctx: E2EContext) -> str:
    plugin_test = ctx.require_file(ctx.test_bin("plugin_test"), "plugin_test")
    bad_home = str(ctx.scratch_dir / "nonexistent_home")
    r_load = ctx.run(
        [str(plugin_test), "loading_reads_identity_and_calls_open"],
        env=ctx.build_env(rocr_visible="99", radiance_home=bad_home, extra={"RAD_TEST_STRICT": "1"}),
    )
    assert_rc(r_load, 1, "plugin_test missing testkernels exits 1")
    has_r4d = ctx.kernel_so("libr4d_hy4flash.so").exists()
    r_strict = ctx.run(
        [str(plugin_test), "libr4d_resolves_the_all_reduce_by_message_size"],
        env=ctx.build_env(rocr_visible="99", radiance_home=bad_home, extra={"RAD_TEST_STRICT": "1"}),
    )
    assert_rc(r_strict, 1 if has_r4d else (1, 77), "plugin_test libr4d RAD_TEST_STRICT=1")
    r_nonstrict = ctx.run(
        [str(plugin_test), "libr4d_resolves_the_all_reduce_by_message_size"],
        env=ctx.build_env(rocr_visible="99", radiance_home=bad_home, extra={"RAD_TEST_STRICT": "0"}),
    )
    assert_rc(r_nonstrict, (0, 77), "plugin_test libr4d RAD_TEST_STRICT=0")
    return "plugin_test missing-home strict vs non-strict handling verified without crash"


# ---------------------------------------------------------------------------
# F14: radiance-rdna4-isa-suite negative & boundary
# ---------------------------------------------------------------------------

def t2_f14_collect_rejects_build_dir_symlink(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    ctx.require_file(ctx.build_dir / "rad_include" / "arch", "rad_include/arch symlink")
    cdir = ctx.case_dir("T2-F14-01")
    ev = cdir / "bad_ev"
    res = ctx.run(
        [sys.executable, "-m", "radisa", "collect", str(ctx.build_dir), "--out", str(ev)],
        env=ctx.build_env(extra={"PYTHONPATH": str(suite)}),
        cwd=suite,
        timeout=60,
    )
    assert_rc(res, 2, "radisa collect symlink hazard")
    assert "symlink" in (res.stdout + res.stderr).lower(), res.stdout + res.stderr
    return "radisa collect rejected build-dir symlink cleanly with exit 2"


def t2_f14_check_detects_known_alu_wait_hazard(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    hazard_hip = ctx.require_file(suite / "hwprobe" / "cases" / "alu_wait_carry.hip", "alu_wait_carry.hip")
    res = ctx.run(
        [sys.executable, "-m", "radisa", "check", str(hazard_hip)],
        env=ctx.build_env(extra={"PYTHONPATH": str(suite)}),
        cwd=suite,
        timeout=120,
    )
    assert_rc(res, 1, "radisa check alu_wait_carry.hip")
    assert "MISSING_ALU_WAIT" in (res.stdout + res.stderr), res.stdout + res.stderr
    return "radisa check caught synthetic MISSING_ALU_WAIT hazard with exit 1"


def t2_f14_check_no_kernels_tu(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    cc = ctx.require_file(ctx.build_dir / "compile_commands.json", "compile_commands.json")
    tu = ctx.require_file(ctx.repo_root / "libr4d_hy4flash" / "r4d_keyed.hip", "r4d_keyed.hip")
    cache_dir = ctx.scratch_dir / "radisa_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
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
            "120",
        ],
        env=ctx.build_env(extra={"PYTHONPATH": str(suite)}),
        cwd=suite,
        timeout=180,
    )
    assert_rc(res, 0, "radisa check r4d_keyed.hip (NO_KERNELS)")
    return "radisa check on r4d_keyed.hip (NO_KERNELS) exited 0"


def t2_f14_hwprobe_non_matching_case(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    probe = ctx.require_file(suite / "hwprobe" / "run_probes.sh", "hwprobe/run_probes.sh")
    cdir = ctx.case_dir("T2-F14-04")
    res = ctx.run(
        ["bash", str(probe), str(cdir / "out")],
        env=ctx.build_env(
            hip_visible="0",
            extra={"ROCM_PATH": "/opt/rocm", "HWPROBE_CASE": "nonexistent_probe_xyz"},
        ),
        gpu=True,
        timeout=120,
    )
    assert_rc(res, 2, "hwprobe non-matching HWPROBE_CASE")
    return "hwprobe with non-matching HWPROBE_CASE exited 2 cleanly"


def t2_f14_check_timeout_incomplete(ctx: E2EContext) -> str:
    suite = ctx.require_isa_suite()
    cc = ctx.require_file(ctx.build_dir / "compile_commands.json", "compile_commands.json")
    tu = ctx.require_file(ctx.repo_root / "libr4d_hy4flash" / "r4d_moe_iqr.hip", "r4d_moe_iqr.hip")
    res = ctx.run(
        [
            sys.executable,
            "-m",
            "radisa",
            "check",
            str(tu),
            "--compile-commands",
            str(cc),
            "--no-incremental",
            "--timeout",
            "1",
        ],
        env=ctx.build_env(extra={"PYTHONPATH": str(suite)}),
        cwd=suite,
        timeout=120,
    )
    assert_rc(res, 3, "radisa check --timeout 1 INCOMPLETE")
    return "radisa check --timeout 1 on r4d_moe_iqr.hip returned INCOMPLETE (3) cleanly"


def get_cases() -> List[TestCase]:
    return [
        # F10
        TestCase("T2-F10-01", 2, "F10", "r4d_hy4flash_selftest unknown --case returns CH_SKIP (2)", t2_f10_unknown_case_skips),
        TestCase("T2-F10-02", 2, "F10", "r4d_hy4flash_selftest missing plugin exits 1", t2_f10_missing_plugin),
        TestCase("T2-F10-03", 2, "F10", "r4d_hy4flash_selftest rejects --jobs -1 and extra positional", t2_f10_bad_jobs_and_extra_positional),
        TestCase("T2-F10-04", 2, "F10", "r4d_hy4flash_selftest rejects unsupported --list flag", t2_f10_unsupported_list_flag),
        TestCase("T2-F10-05", 2, "F10", "r4d_hy4flash_selftest skips 2-rank on 1 GPU & 4-rank on 2 GPUs", t2_f10_rank_mismatch_skips),
        # F11
        TestCase("T2-F11-01", 2, "F11", "rad-kbench on missing fixture exits 1", t2_f11_missing_fixture),
        TestCase("T2-F11-02", 2, "F11", "rad-kbench rejects invalid --kv-cache-dtype fp4 with exit 2", t2_f11_invalid_kv_cache_dtype),
        TestCase("T2-F11-03", 2, "F11", "rad-kbench rejects conflicting flags with exit 2", t2_f11_conflicting_flags),
        TestCase("T2-F11-04", 2, "F11", "rad-kbench --max-bytes 1 boundary avoids OOM/crash", t2_f11_tiny_max_bytes_boundary),
        TestCase("T2-F11-05", 2, "F11", "rad-kbench handles unknown --op (0) & unknown --kernels (1)", t2_f11_unknown_op_and_unknown_kernel),
        # F12
        TestCase("T2-F12-01", 2, "F12", "r4d_emu_hy4 exits 1 cleanly on invalid RADIANCE_HOME", t2_f12_hy4_bad_radiance_home),
        TestCase("T2-F12-02", 2, "F12", "r4d_emu_mla_kv exits 1 cleanly on invalid RADIANCE_HOME", t2_f12_mla_kv_bad_radiance_home),
        TestCase("T2-F12-03", 2, "F12", "r4d_emu_idxpool 999999 handles out-of-range index cleanly", t2_f12_idxpool_oob_case_idx),
        TestCase("T2-F12-04", 2, "F12", "r4d_emu_qsafront 999999 handles out-of-range index cleanly", t2_f12_qsafront_oob_case_idx),
        TestCase("T2-F12-05", 2, "F12", "r4d_emu_qsa sweep 1 & sweep 0 boundaries pass", t2_f12_qsa_sweep_boundary),
        # F13
        TestCase("T2-F13-01", 2, "F13", "cvec_test --list lists test cases cleanly", t2_f13_rad_test_list),
        TestCase("T2-F13-02", 2, "F13", "cvec_test sharding (0/2,1/2) and invalid args (2/2,--unknown)", t2_f13_rad_test_sharding_and_bad_flags),
        TestCase("T2-F13-03", 2, "F13", "quant_tcq_gpu_test card refusal & ROCR_VISIBLE_DEVICES=99 skip (77)", t2_f13_quant_tcq_no_card_refusal_and_skip),
        TestCase("T2-F13-04", 2, "F13", "RAD_TEST_CPU_BUDGET=0.0001 triggers exit 1 cleanly", t2_f13_cpu_budget_enforcement),
        TestCase("T2-F13-05", 2, "F13", "plugin_test RAD_TEST_STRICT=1 (1) vs RAD_TEST_STRICT=0", t2_f13_strict_vs_non_strict_missing_home),
        # F14
        TestCase("T2-F14-01", 2, "F14", "radisa collect rejects build-dir symlink cleanly with exit 2", t2_f14_collect_rejects_build_dir_symlink),
        TestCase("T2-F14-02", 2, "F14", "radisa check detects MISSING_ALU_WAIT on alu_wait_carry.hip", t2_f14_check_detects_known_alu_wait_hazard),
        TestCase("T2-F14-03", 2, "F14", "radisa check on NO_KERNELS TU r4d_keyed.hip exits 0", t2_f14_check_no_kernels_tu),
        TestCase("T2-F14-04", 2, "F14", "hwprobe with non-matching HWPROBE_CASE exits 2 cleanly", t2_f14_hwprobe_non_matching_case),
        TestCase("T2-F14-05", 2, "F14", "radisa check --timeout 1 on r4d_moe_iqr.hip returns INCOMPLETE (3)", t2_f14_check_timeout_incomplete),
    ]
