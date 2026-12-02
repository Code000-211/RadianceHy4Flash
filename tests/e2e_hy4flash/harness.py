"""Shared harness, ROCm/sg-render subprocess runner, and deterministic fixtures
for the RadianceHy4Flash opaque-box 4-tier E2E test suite.
"""

from __future__ import annotations

import grp
import json
import math
import os
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCRATCH_BASE = Path("/root/.gemini/antigravity-cli/scratch/teamwork_tmp/e2e")
DEFAULT_ISA_CANDIDATES = [
    Path("/root/.gemini/antigravity-cli/scratch/teamwork_tmp/survey_1/radiance-rdna4-isa-suite"),
    Path("/root/.gemini/antigravity-cli/scratch/teamwork_tmp/survey_2/radiance-rdna4-isa-suite"),
]
SIGNAL_EXIT_CODES = {132, 133, 134, 135, 136, 137, 139, 143}  # 128 + SIGILL/SIGTRAP/SIGABRT/SIGBUS/SIGFPE/SIGKILL/SIGSEGV/SIGTERM
SHELL_WRAPPERS = {"sh", "bash", "sg"}


class SkipTest(Exception):
    """Raised only for explicitly permitted skips (e.g. optional numpy absent)."""


@dataclass(frozen=True)
class TestCase:
    id: str
    tier: int
    feature: str
    description: str
    fn: Callable[["E2EContext"], str]
    tags: Tuple[str, ...] = ()


@dataclass
class TestResult:
    id: str
    tier: int
    feature: str
    status: str  # PASS | FAIL | SKIP | DRY_RUN
    duration_s: float
    command: str
    returncode: Optional[int]
    detail: str


@dataclass
class CmdResult:
    argv: List[str]
    command_str: str
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False


class E2EContext:
    def __init__(
        self,
        build_dir: Path,
        scratch_dir: Path,
        isa_suite: Optional[Path] = None,
        isa_mode: str = "fast",
        dry_run: bool = False,
    ) -> None:
        self.repo_root = REPO_ROOT
        self.build_dir = build_dir.resolve()
        self.scratch_dir = scratch_dir.resolve()
        self.isa_suite = isa_suite.resolve() if isa_suite else discover_isa_suite()
        self.isa_mode = isa_mode
        self.dry_run = dry_run
        self.last_cmd: str = ""
        self.last_rc: Optional[int] = None
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        (self.scratch_dir / "rad_tmp").mkdir(parents=True, exist_ok=True)

    @property
    def radiance_home(self) -> Path:
        return self.build_dir / "radiance_home"

    def bin(self, name: str) -> Path:
        return self.build_dir / "bin" / name

    def test_bin(self, name: str) -> Path:
        return self.build_dir / "tests" / name

    def emu_bin(self, name: str) -> Path:
        p = self.build_dir / "tests" / name
        if p.exists():
            return p
        alt = self.build_dir / "bin" / name
        if alt.exists():
            return alt
        return p

    def kernel_so(self, name: str) -> Path:
        return self.radiance_home / "kernels" / name

    def arch_so(self, name: str) -> Path:
        return self.radiance_home / "architectures" / name

    def quant_so(self, name: str) -> Path:
        return self.radiance_home / "quantizers" / name

    def recipe(self, name: str) -> Path:
        return self.repo_root / "data" / "recipes" / name

    def codebook(self, name: str) -> Path:
        return self.repo_root / "data" / "codebooks" / name

    def case_dir(self, case_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in case_id)
        d = self.scratch_dir / "cases" / safe
        d.mkdir(parents=True, exist_ok=True)
        return d

    def require_file(self, path: Path, label: Optional[str] = None) -> Path:
        if not path.exists():
            desc = f"{label} ({path})" if label else str(path)
            raise AssertionError(f"Missing required artifact: {desc}")
        return path

    def require_isa_suite(self) -> Path:
        if self.isa_suite is None or not self.isa_suite.is_dir():
            raise AssertionError(
                "radiance-rdna4-isa-suite directory not found; pass --isa-suite or set RAD_ISA_SUITE"
            )
        return self.isa_suite

    def build_env(
        self,
        *,
        hip_visible: Optional[str] = None,
        rocr_visible: Optional[str] = None,
        radiance_home: Optional[str] = None,
        extra: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        env = os.environ.copy()
        if radiance_home is None:
            env["RADIANCE_HOME"] = str(self.radiance_home)
        elif radiance_home == "":
            env.pop("RADIANCE_HOME", None)
        else:
            env["RADIANCE_HOME"] = radiance_home

        env["RAD_TEST_TMPDIR"] = str(self.scratch_dir / "rad_tmp")
        env.setdefault("OMP_WAIT_POLICY", "passive")
        env.setdefault("OMP_NUM_THREADS", "4")

        rocm_lib = Path("/opt/rocm/lib")
        if rocm_lib.is_dir():
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            parts = [p for p in cur_ld.split(":") if p]
            if str(rocm_lib) not in parts:
                env["LD_LIBRARY_PATH"] = ":".join([str(rocm_lib)] + parts)

        path_prefix = [p for p in ("/opt/rocm/bin", "/opt/rocm/llvm/bin") if Path(p).is_dir()]
        if path_prefix:
            cur_path = [p for p in env.get("PATH", "").split(":") if p]
            merged = path_prefix + [p for p in cur_path if p not in path_prefix]
            env["PATH"] = ":".join(merged)

        if hip_visible is not None:
            env["HIP_VISIBLE_DEVICES"] = hip_visible
            env["CUDA_VISIBLE_DEVICES"] = hip_visible
        if rocr_visible is not None:
            env["ROCR_VISIBLE_DEVICES"] = rocr_visible

        if extra:
            for k, v in extra.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return env

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[Path] = None,
        timeout: int = 120,
        gpu: bool = False,
        sighup_dfl: bool = False,
        allow_signal: bool = False,
        stdin_text: Optional[str] = None,
    ) -> CmdResult:
        cmd_list = [str(a) for a in argv]
        use_env = env if env is not None else self.build_env()
        preexec = _sighup_dfl_preexec if sighup_dfl else None

        if gpu and not has_render_group():
            # Preserve critical ROCm/test env vars across sg subshell cleanly.
            export_keys = (
                "LD_LIBRARY_PATH",
                "PATH",
                "RADIANCE_HOME",
                "RAD_TEST_TMPDIR",
                "HIP_VISIBLE_DEVICES",
                "CUDA_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "RAD_TEST_STRICT",
                "RAD_TEST_LEVEL",
                "RAD_TEST_CPU_BUDGET",
                "RAD_TEST_CPU_BUDGET_SCALE",
                "HSA_USE_SVM",
                "GPU_MAX_HW_QUEUES",
                "ROCM_PATH",
                "HWPROBE_ITERATIONS",
                "HWPROBE_GRID",
                "HWPROBE_CASE",
                "OMP_WAIT_POLICY",
                "OMP_NUM_THREADS",
            )
            exports = [
                f"{k}={shlex.quote(use_env[k])}"
                for k in export_keys
                if k in use_env
            ]
            inner_cmd = shlex.join(cmd_list)
            if cwd is not None:
                inner_cmd = f"cd {shlex.quote(str(cwd))} && {inner_cmd}"
            if exports:
                inner_cmd = "env " + " ".join(exports) + " " + inner_cmd
            actual_argv = ["sg", "render", "-c", inner_cmd]
            actual_cwd = None
        else:
            actual_argv = cmd_list
            actual_cwd = str(cwd) if cwd is not None else None

        cmd_str = shlex.join(actual_argv)
        self.last_cmd = cmd_str
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                actual_argv,
                env=use_env,
                cwd=actual_cwd,
                input=stdin_text,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                preexec_fn=preexec,
            )
            rc = proc.returncode
            out = proc.stdout
            err = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -9
            out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        dur = time.monotonic() - t0
        self.last_rc = rc
        res = CmdResult(
            argv=actual_argv,
            command_str=cmd_str,
            returncode=rc,
            stdout=out,
            stderr=err,
            duration_s=dur,
            timed_out=timed_out,
        )
        if timed_out:
            raise AssertionError(f"Command timed out after {timeout}s: {cmd_str}")
        if not allow_signal:
            shell_wrapped = (gpu and not has_render_group()) or (
                bool(actual_argv) and Path(actual_argv[0]).name in SHELL_WRAPPERS
            )
            assert_no_crash(res, via_shell=shell_wrapped)
        return res


def _sighup_dfl_preexec() -> None:
    signal.signal(signal.SIGHUP, signal.SIG_DFL)


def has_render_group() -> bool:
    groups = set(os.getgroups())
    if 993 in groups:
        return True
    for gid in groups:
        try:
            if grp.getgrgid(gid).gr_name == "render":
                return True
        except KeyError:
            continue
    return False


def discover_isa_suite() -> Optional[Path]:
    env_path = os.environ.get("RAD_ISA_SUITE", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_dir():
            return p
    for cand in DEFAULT_ISA_CANDIDATES:
        if cand.is_dir():
            return cand
    return None


def assert_no_crash(res: CmdResult, *, via_shell: bool = False) -> None:
    if res.returncode < 0:
        raise AssertionError(
            f"Process terminated by signal {-res.returncode} (crash): {res.command_str}\n"
            f"stderr: {res.stderr[-800:]}"
        )
    shell_cmd = via_shell or (bool(res.argv) and Path(res.argv[0]).name in SHELL_WRAPPERS)
    if shell_cmd and res.returncode in SIGNAL_EXIT_CODES:
        raise AssertionError(
            f"Shell-wrapped process exited {res.returncode} (signal {res.returncode - 128} crash): "
            f"{res.command_str}\nstderr: {res.stderr[-800:]}"
        )


def assert_rc(res: CmdResult, expected: int | Iterable[int], label: str = "") -> None:
    allowed = (expected,) if isinstance(expected, int) else tuple(expected)
    if res.returncode not in allowed:
        ctx_msg = f"[{label}] " if label else ""
        raise AssertionError(
            f"{ctx_msg}Expected returncode in {allowed}, got {res.returncode} for: {res.command_str}\n"
            f"--- stdout ---\n{res.stdout[-1200:]}\n--- stderr ---\n{res.stderr[-1200:]}"
        )


def assert_ctest_passed(res: CmdResult, label: str = "") -> None:
    assert_rc(res, 0, label)
    combined = res.stdout + res.stderr
    assert "No tests were found" not in combined, (
        f"[{label}] CTest matched zero tests:\n{combined[-1200:]}"
    )
    m = re.search(r"100%\s+tests\s+passed,\s+0\s+tests\s+failed\s+out\s+of\s+(\d+)", res.stdout)
    assert m and int(m.group(1)) > 0, (
        f"[{label}] CTest did not report non-zero passed tests:\n{combined[-1200:]}"
    )


def assert_ops_doc_check_passed(res: CmdResult, label: str = "") -> None:
    assert_rc(res, 0, label)
    m = re.search(
        r"(\d+)\s+rows,\s+\d+\s+exempt,\s+(\d+)\s+unchecked,\s+(\d+)\s+disagree",
        res.stdout,
    )
    assert m, f"[{label}] ops_doc_check summary missing:\n{(res.stdout + res.stderr)[-1200:]}"
    rows, unchecked, disagree = int(m.group(1)), int(m.group(2)), int(m.group(3))
    assert rows > 0 and disagree == 0 and unchecked < rows, (
        f"[{label}] ops_doc_check checked 0 ops or disagreed "
        f"(rows={rows}, unchecked={unchecked}, disagree={disagree}):\n{res.stdout[-1200:]}"
    )


def assert_rad_test_passed(res: CmdResult, label: str = "") -> None:
    assert_rc(res, 0, label)
    combined = res.stdout + res.stderr
    m = re.search(r"(\d+)\s+check\(s\)\s+over\s+(\d+)\s+case\(s\)", combined)
    assert m and int(m.group(1)) > 0 and int(m.group(2)) > 0, (
        f"[{label}] rad_test did not report >0 checks/cases:\n{combined[-1200:]}"
    )
    assert "ok  " in combined, f"[{label}] rad_test missing 'ok  ' case line:\n{combined[-1200:]}"


def assert_rad_kbench_passed(
    res: CmdResult,
    label: str = "",
    *,
    require_checked: bool = True,
) -> None:
    assert_rc(res, 0, label)
    combined = res.stdout + res.stderr
    m = re.search(r"(\d+)\s+checked,\s+(\d+)\s+passed,\s+(\d+)\s+failed", combined)
    assert m, f"[{label}] rad-kbench summary line missing:\n{combined[-1200:]}"
    checked, passed, failed = int(m.group(1)), int(m.group(2)), int(m.group(3))
    assert failed == 0, f"[{label}] rad-kbench reported {failed} failed:\n{combined[-1200:]}"
    if require_checked:
        assert checked > 0 and passed > 0, (
            f"[{label}] rad-kbench checked/passed must be > 0 (got {checked}/{passed}):\n"
            f"{combined[-1200:]}"
        )


def assert_avx_check_passed(
    res: CmdResult,
    label: str = "",
    *,
    require_checked: bool = True,
) -> None:
    assert_rc(res, 0, label)
    combined = res.stdout + res.stderr
    assert re.search(r"(?m)^PASS\s*$", res.stdout), (
        f"[{label}] rad-avx-check missing PASS line:\n{combined[-1200:]}"
    )
    matches = re.findall(r"(\d+)\s+checked,\s+(\d+)\s+passed,\s+(\d+)\s+failed", res.stdout)
    assert matches, f"[{label}] rad-avx-check summary missing:\n{combined[-1200:]}"
    assert all(int(f) == 0 for _, _, f in matches), (
        f"[{label}] rad-avx-check reported failures:\n{combined[-1200:]}"
    )
    if require_checked:
        assert any(int(c) > 0 and int(p) > 0 for c, p, _ in matches), (
            f"[{label}] rad-avx-check checked/passed 0 cases:\n{combined[-1200:]}"
        )


def assert_r4d_emu_passed(
    name: str,
    res: CmdResult,
    *,
    require_nonzero: bool = True,
    sweep: bool = False,
) -> None:
    assert_rc(res, 0, f"{name} sweep" if sweep else name)
    out = res.stdout
    if name == "r4d_emu_qsa":
        prefix = r"qsa_select\s+sweep:" if sweep else r"qsa_select:"
        m = re.search(
            prefix + r"\s+(\d+)\s+fixtures,\s+(\d+)\s+launches,\s+(\d+)\s+failure\(s\)",
            out,
        )
        assert m and int(m.group(3)) == 0, f"[{name}] missing/failing qsa summary:\n{out[-1200:]}"
        if require_nonzero:
            assert int(m.group(1)) > 0 and int(m.group(2)) > 0, (
                f"[{name}] expected >0 fixtures/launches:\n{out[-1200:]}"
            )
    elif name in ("r4d_emu_moefuse", "r4d_emu_hy4", "r4d_emu_mla_kv"):
        m = re.search(r"(\d+)\s+case\(s\),\s+(\d+)\s+failure\(s\)", out)
        assert m and int(m.group(2)) == 0, f"[{name}] missing/failing summary:\n{out[-1200:]}"
        if require_nonzero:
            assert int(m.group(1)) > 0, f"[{name}] expected >0 cases:\n{out[-1200:]}"
    elif name == "r4d_emu_kvres":
        m = re.search(r"(\d+)\s+of\s+(\d+)\s+fixtures\s+match\s+libref", out)
        assert m and m.group(1) == m.group(2), f"[{name}] mismatch in kvres summary:\n{out[-1200:]}"
        if require_nonzero:
            assert int(m.group(2)) > 0, f"[{name}] expected >0 fixtures:\n{out[-1200:]}"
    elif name == "r4d_emu_dsa":
        m = re.search(r"dsa\s+split:\s+(\d+)\s+fixture\(s\),\s+(\d+)\s+failure\(s\)", out)
        assert m and int(m.group(2)) == 0, f"[{name}] missing/failing dsa summary:\n{out[-1200:]}"
        if require_nonzero:
            assert int(m.group(1)) > 0, f"[{name}] expected >0 fixtures:\n{out[-1200:]}"
    elif name == "r4d_emu_attn_kv_sink":
        assert "PASS (0 failed)" in out, f"[{name}] missing 'PASS (0 failed)':\n{out[-1200:]}"
    elif name == "r4d_emu_mla_sink":
        assert re.search(r"(?m)^all passed\s*$", out), f"[{name}] missing 'all passed':\n{out[-1200:]}"
    elif name in ("r4d_emu_idxpool", "r4d_emu_qsafront"):
        tag = "idxpool" if name == "r4d_emu_idxpool" else "qsafront"
        m = re.search(rf"{tag}:\s+(\d+)\s+cases,\s+(\d+)\s+failed", out)
        assert m and int(m.group(2)) == 0, f"[{name}] missing/failing {tag} summary:\n{out[-1200:]}"
        if require_nonzero:
            assert int(m.group(1)) > 0, f"[{name}] expected >0 cases:\n{out[-1200:]}"
    elif name == "r4d_emu_row":
        assert "row front: 0 failure(s)" in out, f"[{name}] missing 'row front: 0 failure(s)':\n{out[-1200:]}"
    elif name == "r4d_emu_topk":
        m = re.search(r"topk:\s+(\d+)\s+case\(s\),\s+(\d+)\s+failure\(s\)", out)
        assert m and int(m.group(2)) == 0, f"[{name}] missing/failing topk summary:\n{out[-1200:]}"
        if require_nonzero:
            assert int(m.group(1)) > 0, f"[{name}] expected >0 cases:\n{out[-1200:]}"
    elif name == "r4d_emu_sample":
        m = re.search(r"sample:\s+(\d+)\s+check\(s\),\s+(\d+)\s+failure\(s\)", out)
        assert m and int(m.group(2)) == 0, f"[{name}] missing/failing sample summary:\n{out[-1200:]}"
        if require_nonzero:
            assert int(m.group(1)) > 0, f"[{name}] expected >0 checks:\n{out[-1200:]}"
    else:
        raise AssertionError(f"Unknown r4d_emu binary name: {name}")


def validate_radisa_collect_manifest(ev_dir: Path, rc: int, label: str = "") -> dict:
    manifest_path = ev_dir / "manifest.json"
    assert manifest_path.is_file(), f"[{label}] Missing manifest.json at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_kernels = int(manifest.get("expected_kernels", 0))
    assert expected_kernels > 0, f"[{label}] radisa collect enumerated 0 kernels: {manifest}"
    objects = manifest.get("objects", [])
    assert len(objects) > 0, f"[{label}] radisa collect found 0 objects"
    for obj in objects:
        assert not obj.get("issues"), f"[{label}] object issues: {obj.get('issues')}"
        for kern in obj.get("kernels", []):
            assert not kern.get("issues"), f"[{label}] kernel issues: {kern.get('issues')}"
    errors = manifest.get("errors", [])
    if rc == 0:
        assert manifest.get("collection_complete") is True and not errors, (
            f"[{label}] radisa collect rc=0 with incomplete/errors: {manifest}"
        )
    elif rc == 2:
        assert errors, f"[{label}] radisa collect exited 2 with empty manifest errors"
        for err in errors:
            assert (
                isinstance(err, str)
                and "gfx12-generic" in err
                and "fallback" in err
                and "ships gfx1201" in err
            ), f"[{label}] Disallowed radisa collect error: {err!r}"
    else:
        raise AssertionError(f"[{label}] Unexpected radisa collect rc={rc}")
    return manifest


def validate_radisa_audit_report(
    an_dir: Path,
    rc: int,
    expected_kernels: int,
    *,
    collect_rc: int,
    label: str = "",
) -> dict:
    report_path = an_dir / "report.json"
    assert report_path.is_file(), f"[{label}] Missing report.json at {report_path}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    fc = report.get("finding_counts", {})
    cov = report.get("coverage", {})
    assert fc.get("error") == 0, f"[{label}] radisa audit reported error findings: {fc}"
    fully_decoded = int(cov.get("fully_decoded_kernels", 0))
    assert fully_decoded > 0 and fully_decoded == expected_kernels, (
        f"[{label}] radisa audit incomplete decode: fully_decoded={fully_decoded} expected={expected_kernels}"
    )
    if collect_rc == 0:
        assert rc == 0, f"[{label}] collect exited 0 but audit exited {rc}: {fc}"
    all_findings = list(report.get("global_findings", []))
    for k in report.get("kernels", []):
        all_findings.extend(k.get("findings", []))
    if rc == 0:
        assert report.get("status") == "STATIC_CHECKS_PASS" and fc.get("incomplete") == 0, (
            f"[{label}] Unexpected audit rc=0 report status/counts: {report.get('status')} {fc}"
        )
    elif rc == 2:
        assert report.get("status") == "INCOMPLETE", report.get("status")
        incomplete = [f for f in all_findings if f.get("severity") == "incomplete"]
        assert incomplete, f"[{label}] radisa audit exited 2 without incomplete findings"
        for f in incomplete:
            assert (
                f.get("rule") == "COLLECTION"
                and "gfx12-generic" in f.get("message", "")
                and "fallback" in f.get("message", "")
            ), f"[{label}] Disallowed incomplete finding: {f}"
    else:
        raise AssertionError(f"[{label}] Unexpected radisa audit rc={rc}")
    return report


def assert_radisa_collect_and_audit_ok(
    ctx: E2EContext,
    suite: Path,
    artifacts: Sequence[str],
    ev_dir: Path,
    an_dir: Path,
    label: str = "",
) -> None:
    env = ctx.build_env(extra={"PYTHONPATH": str(suite)})
    r_col = ctx.run(
        [sys.executable, "-m", "radisa", "collect", *artifacts, "--out", str(ev_dir)],
        env=env,
        cwd=suite,
        timeout=300,
    )
    assert_rc(r_col, (0, 2), f"{label} radisa collect")
    manifest = validate_radisa_collect_manifest(ev_dir, r_col.returncode, label=label)
    r_aud = ctx.run(
        [
            sys.executable,
            "-m",
            "radisa",
            "audit",
            str(ev_dir / "manifest.json"),
            "--out",
            str(an_dir),
            "--allow-review",
            "--timeout",
            "300",
        ],
        env=env,
        cwd=suite,
        timeout=2400 if ctx.isa_mode == "full" else 900,
    )
    assert_rc(r_aud, (0, 2), f"{label} radisa audit")
    validate_radisa_audit_report(
        an_dir,
        r_aud.returncode,
        int(manifest["expected_kernels"]),
        collect_rc=r_col.returncode,
        label=label,
    )


# ---------------------------------------------------------------------------
# Deterministic binary / text fixture builders (pure Python stdlib)
# ---------------------------------------------------------------------------

def _f32_to_bf16_u16(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    # Round-to-nearest-even to match IEEE754 -> BF16 truncation/rounding cleanly
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def _splitmix64(state: int) -> Tuple[int, float]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    u = (z >> 11) * (2.0 / 9007199254740992.0) - 1.0
    return state, u


def write_safetensors(
    path: Path,
    tensors: Sequence[Tuple[str, str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    header: Dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    off = 0
    for name, dtype, shape, raw in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [off, off + len(raw)],
        }
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in tensors:
            f.write(raw)
    return path


def _byte_bpe_alphabet(b: int) -> str:
    printable = (0x21 <= b <= 0x7E) or (0xA1 <= b <= 0xAC) or (0xAE <= b <= 0xFF)
    if printable:
        return chr(b)
    k = sum(
        1
        for c in range(b)
        if not ((0x21 <= c <= 0x7E) or (0xA1 <= c <= 0xAC) or (0xAE <= c <= 0xFF))
    )
    return chr(0x100 + k)


def write_byte_bpe_tokenizer(path: Path, extra_specials: Sequence[str] = ()) -> Path:
    vocab: Dict[str, int] = {_byte_bpe_alphabet(b): b for b in range(256)}
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] + list(extra_specials)
    added = []
    for idx, tok in enumerate(specials):
        tid = 256 + idx
        vocab[tok] = tid
        added.append(
            {
                "id": tid,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    doc = {
        "version": "1.0",
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def create_mini_hy4_checkpoint(
    ckpt_dir: Path,
    *,
    seed: int = 4,
    dfly_cfg: bool = False,
) -> Path:
    """Create a schema-authentic tiny Hy4-Flash HuggingFace checkpoint in `ckpt_dir`.
    Dimensions are chosen so every K in trunk/expert/shared linears is a multiple of 128
    (supporting bf16, i8 fwht128, w4nl64, w5nl64, and w6nl64 recipes).
    """
    H, V, HC, QL, KVL, NOPE, ROPE, VD = 128, 320, 2, 128, 32, 24, 8, 32
    HEADS, SWA_HEADS, FF, NE, FE, LAT = 4, 4, 256, 4, 128, 128
    IXH, IXD, POOL, MAP = 2, 16, 4, 300
    EHEADS, EHD, EROWS = 10, 8, 264
    DFF, VE, VF, VP, VM, VPOS = 128, 32, 64, 4, 2, 17

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    text_cfg: Dict[str, object] = {
        "model_type": "hy_v4_flash",
        "hidden_size": H,
        "num_hidden_layers": 3,
        "vocab_size": V,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "hc_mult": HC,
        "q_lora_rank": QL,
        "kv_lora_rank": KVL,
        "num_attention_heads": HEADS,
        "qk_nope_head_dim": NOPE,
        "qk_rope_head_dim": ROPE,
        "v_head_dim": VD,
        "swa_num_attention_heads": SWA_HEADS,
        "swa_qk_nope_head_dim": NOPE,
        "swa_qk_rope_head_dim": ROPE,
        "swa_v_head_dim": VD,
        "sliding_window": 8,
        "layer_types": ["deepseek_sparse_attention", "sliding_attention", "deepseek_sparse_attention"],
        "mlp_layer_types": ["dense", "sparse", "sparse"],
        "intermediate_size": FF,
        "n_routed_experts": NE,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": FE,
        "routed_expert_hidden_size": LAT,
        "index_n_heads": IXH,
        "index_head_dim": IXD,
        "compressed_indexer_compress_ratio": POOL,
        "compressed_indexer_group_topk": 4,
        "routed_scaling_factor": 3.998,
        "swiglu_limit": 10.0,
        "norm_topk_prob": True,
        "hc_eps": 1e-6,
        "hc_magnitude": 2.0,
        "engram_pad_id": 2,
        "engram_lookup_table_size": MAP,
        "engram_fp8_embedding": True,
        "use_mla": True,
        "gated_mla": True,
        "learnable_sink": True,
        "sandwich_norm": True,
        "enable_ihc": True,
        "use_dsa": True,
        "use_compressed_indexer": True,
        "attention_bias": False,
        "moe_router_use_sigmoid": True,
        "moe_router_enable_expert_bias": True,
        "engram_layer_ids": [2],
        "engram_max_ngram_size": 3,
        "engram_n_head_per_ngram": 5,
        "engram_n_embed_per_ngram": 40,
        "engram_layer_head_vocab_sizes": {"2": [[11, 13, 17, 19, 23], [29, 31, 37, 41, 43]]},
    }
    config: Dict[str, object] = {
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "text_config": text_cfg,
        "dfly_num_hidden_layers": 1,
        "vision_config": {
            "hidden_size": VE,
            "num_hidden_layers": 1,
            "intermediate_size": VF,
            "patch_size": VP,
            "num_channels": 3,
            "spatial_merge_size": VM,
            "max_vit_seq_len": VPOS - 1,
        },
    }
    if dfly_cfg:
        config["dfly_target_kv_layers"] = [2]
        config["dfly_target_index_layer"] = [2]
        config["dfly_mask_token_id"] = V - 1
        config["dfly_target_index_topk"] = 16
        config["dfly_context_local_window"] = None
        config["dfly_mtp_fusion"] = "slot0"

    rng = seed
    tensors: List[Tuple[str, str, Sequence[int], bytes]] = []

    def noise_tensor(name: str, shape: Sequence[int], amp: float, center: float = 0.0, dtype: str = "BF16") -> None:
        nonlocal rng
        n = 1
        for d in shape:
            n *= d
        if dtype == "F32":
            vals = []
            for _ in range(n):
                rng, u = _splitmix64(rng)
                vals.append(center + amp * u)
            raw = struct.pack(f"<{n}f", *vals)
        else:
            vals_u16 = []
            for _ in range(n):
                rng, u = _splitmix64(rng)
                vals_u16.append(_f32_to_bf16_u16(center + amp * u))
            raw = struct.pack(f"<{n}H", *vals_u16)
        tensors.append((name, dtype, list(shape), raw))

    def mat(name: str, shape: Sequence[int], dtype: str = "BF16") -> None:
        noise_tensor(name, shape, 0.2, 0.0, dtype)

    def gain(name: str, k: int, dtype: str = "BF16") -> None:
        noise_tensor(name, [k], 0.1, 1.0, dtype)

    def attn(p: str, heads: int, sink_dt: str) -> None:
        mat(p + "q_a_proj.weight", [QL, H])
        gain(p + "q_a_layernorm.weight", QL)
        mat(p + "q_b_proj.weight", [heads * (NOPE + ROPE), QL])
        mat(p + "kv_a_proj_with_mqa.weight", [KVL + ROPE, H])
        gain(p + "kv_a_layernorm.weight", KVL)
        mat(p + "kv_b_proj.weight", [heads * (NOPE + VD), KVL])
        mat(p + "linear_gate.weight", [heads * VD, H])
        mat(p + "o_proj.weight", [H, heads * VD])
        gain(p + "post_proj_norm.weight", H)
        mat(p + "learnable_sink_param", [heads], sink_dt)

    def mlp(p: str, ff: int) -> None:
        mat(p + "gate_proj.weight", [ff, H])
        mat(p + "up_proj.weight", [ff, H])
        mat(p + "down_proj.weight", [H, ff])

    mat("model.embed_tokens.weight", [V, H])
    mat("lm_head.weight", [V, H])
    gain("model.norm.weight", H)
    mat("model.hc_head.hc_head_fn", [HC, HC * H], "F32")
    mat("model.hc_head.hc_head_base", [HC], "F32")
    mat("model.hc_head.hc_head_scale", [1], "F32")

    for l in range(3):
        p = f"model.layers.{l}."
        sliding = (l == 1)
        for hc in ("hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre."):
            mat(p + hc + "hc_fn", [2 * HC, HC * H], "F32")
            mat(p + hc + "hc_base", [2 * HC], "F32")
            mat(p + hc + "hc_scale", [2], "F32")
        gain(p + "input_layernorm.weight", H)
        gain(p + "post_attention_layernorm.weight", H)
        attn(p + "self_attn.", SWA_HEADS if sliding else HEADS, "F32")
        if not sliding:
            ix = p + "self_attn.compressed_indexer."
            mat(ix + "query_projection.weight", [IXH * IXD, QL])
            mat(ix + "head_weight_projection.weight", [IXH, H])
            mat(ix + "token_key_projection.weight", [IXD, H])
            gain(ix + "token_key_norm.weight", IXD)
            mat(ix + "key_value_projection.weight", [IXD, IXD], "F32")
            mat(ix + "key_gate_projection.weight", [IXD, IXD], "F32")
            gain(ix + "key_norm.weight", IXD, "F32")
            mat(ix + "intra_group_ape", [POOL, IXD], "F32")
        if l == 0:
            mlp(p + "mlp.", FF)
            gain(p + "mlp.post_fc2_norm.weight", H)
        else:
            mat(p + "mlp.gate.weight", [NE, H])
            mat(p + "mlp.gate.e_score_correction_bias", [NE], "F32")
            mat(p + "mlp.routed_expert_down_proj.weight", [LAT, H])
            mat(p + "mlp.routed_expert_up_proj.weight", [H, LAT])
            mat(p + "mlp.experts.gate_up_proj", [NE, 2 * FE, LAT])
            mat(p + "mlp.experts.down_proj", [NE, LAT, FE])
            mlp(p + "mlp.shared_experts.", FE)
            gain(p + "mlp.combine_output_norm.weight", H)
        if l == 1:
            e = p + "engram_layer."
            mat(e + "multi_head_embedding.embedding.weight", [EROWS, EHD])
            raw_map = struct.pack(f"<{MAP}i", *(i // 2 for i in range(MAP)))
            tensors.append((e + "lookup_table", "I32", [MAP], raw_map))
            for h in range(EHEADS):
                gain(f"{e}lookup_per_head_norms.{h}.weight", EHD)
            for c in range(HC):
                mat(f"{e}key_projs.{c}.weight", [H, EHEADS * EHD])
                mat(f"{e}key_projs.{c}.bias", [H])
                gain(f"{e}norm_key.{c}.weight", H)
                gain(f"{e}norm_query.{c}.weight", H)
                mat(f"{e}unified_per_hc_scales.{c}", [H])
            mat(e + "value_proj.weight", [H, EHEADS * EHD])
            mat(e + "value_proj.bias", [H])
            gain(e + "unified_pre_gamma", H)

    # Drafter
    dp = "model.dfly_layers."
    gain(dp + "0.input_layernorm.weight", H)
    gain(dp + "0.post_attention_layernorm.weight", H)
    attn(dp + "0.self_attn.", HEADS, "BF16")
    mlp(dp + "0.mlp.", DFF)
    mat(dp + "mtp_fusion.eh_proj.weight", [H, 2 * H])
    gain(dp + "mtp_fusion.enorm.weight", H)
    gain(dp + "mtp_fusion.hnorm.weight", H)
    mat(dp + "mtp_fusion.gate", [H])
    gain(dp + "hidden_correction.embed_norm.weight", H)
    gain(dp + "hidden_correction.hidden_norm.weight", H)
    mat(dp + "hidden_correction.gate_proj.weight", [H, 2 * H])
    mat(dp + "hidden_correction.up_proj.weight", [H, 2 * H])
    mat(dp + "hidden_correction.down_proj.weight", [H, H])
    gain(dp + "final_norm.weight", H)
    mat(dp + "confidence_head.proj.weight", [1, H])
    mat(dp + "confidence_head.proj.bias", [1])

    # Vision tower
    mat("vit.embeddings.patch_embedding.weight", [VE, 3, VP, VP])
    mat("vit.embeddings.patch_embedding.bias", [VE])
    mat("vit.embeddings.position_embedding.weight", [VPOS, VE])
    vp = "vit.layers.0."
    for n in ("input_layernorm", "post_attention_layernorm"):
        gain(vp + n + ".weight", VE)
        mat(vp + n + ".bias", [VE])
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        mat(vp + "self_attn." + n + ".weight", [VE, VE])
        mat(vp + "self_attn." + n + ".bias", [VE])
    mat(vp + "mlp.dense_h_to_4h.weight", [VF, VE])
    mat(vp + "mlp.dense_h_to_4h.bias", [VF])
    mat(vp + "mlp.dense_4h_to_h.weight", [VE, VF])
    mat(vp + "mlp.dense_4h_to_h.bias", [VE])
    gain("vit.perceive.norm.weight", VE)
    mat("vit.perceive.proj.0.weight", [VE * VM * VM, VE, VM, VM])
    mat("vit.perceive.proj.0.bias", [VE * VM * VM])
    mat("vit.perceive.proj.2.weight", [H, VE * VM * VM, 1, 1])
    mat("vit.perceive.proj.2.bias", [H])
    mat("vit.perceive.image_newline", [H])

    (ckpt_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_safetensors(ckpt_dir / "model.safetensors", tensors)
    write_byte_bpe_tokenizer(ckpt_dir / "tokenizer.json")
    return ckpt_dir


def write_engram_add_safetensors(path: Path) -> Path:
    sizes = [11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
    offsets = []
    acc = 0
    for s in sizes:
        offsets.append(acc)
        acc += s
    mults = [7, 0x4000000000001, 5]
    tensors = [
        ("engram.1.hash_multipliers", "I64", [len(mults)], struct.pack(f"<{len(mults)}q", *mults)),
        ("engram.1.head_vocab_sizes", "I64", [len(sizes)], struct.pack(f"<{len(sizes)}q", *sizes)),
        ("engram.1.head_offsets", "I64", [len(offsets)], struct.pack(f"<{len(offsets)}q", *offsets)),
    ]
    return write_safetensors(path, tensors)


def write_calib_site_safetensors(
    path: Path,
    *,
    k: int = 32,
    rows: int = 64,
    domain: int = 0,
    linears: Sequence[str] = ("blk.0.attn_q_a", "blk.0.ffn_gate_up"),
    override_tri_len: Optional[int] = None,
) -> Path:
    n_tri = override_tri_len if override_tri_len is not None else (k * (k + 1) // 2)
    vals = []
    idx = 0
    for i in range(k):
        for j in range(i, k):
            if idx >= n_tri:
                break
            vals.append(float(k + 1) if i == j else 0.05 * ((i + j) % 5))
            idx += 1
    while len(vals) < n_tri:
        vals.append(1.0)
    raw = struct.pack(f"<{n_tri}f", *vals[:n_tri])
    meta = {
        "k": str(k),
        "rows": str(rows),
        "domain": str(domain),
        "linears": ",".join(linears),
    }
    return write_safetensors(
        path,
        [("hessian_upper", "F32", [n_tri], raw)],
        metadata=meta,
    )


def write_npy_f32(path: Path, rows: Sequence[Sequence[float]]) -> Path:
    """Write a 2D little-endian float32 .npy file using pure stdlib."""
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows else 0
    hdr_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n_rows}, {n_cols}), }}"
    hdr_bytes = hdr_dict.encode("latin1") + b"\n"
    preamble_len = 10 + len(hdr_bytes)
    pad = (-preamble_len) % 64
    if pad:
        hdr_bytes = hdr_bytes[:-1] + (b" " * pad) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        f.write(struct.pack("<H", len(hdr_bytes)))
        f.write(hdr_bytes)
        for row in rows:
            f.write(struct.pack(f"<{n_cols}f", *(float(x) for x in row)))
    return path


def write_cvec_gguf(
    gguf_path: Path,
    *,
    n_embd: int = 64,
    layers: int = 4,
    arch: str = "controlvector",
    model_hint: str = "hyv4flash",
    rank: int = 1,
    per_stream: bool = False,
    json_sidecar: Optional[str] = None,
    cast_routes: int = 0,
    drop_layers: Sequence[int] = (),
) -> Path:
    """Write a genuine GGUF v3 control vector file (with optional sidecar .json)."""
    strs = [
        ("general.architecture", arch),
        ("controlvector.model_hint", model_hint),
    ]
    ints = [("controlvector.layer_count", layers)]
    if per_stream:
        ints.append(("controlvector.per_stream", 1))

    tensors: List[Tuple[str, Sequence[int], List[float]]] = []
    if cast_routes > 0:
        mu = [0.01 * ((i % 7) - 3) for i in range(4 * n_embd)]
        w = [0.02 * (((i + 3) % 11) - 5) for i in range(4 * cast_routes * n_embd)]
        tensors.append(("router.mu", (n_embd, 4), mu))
        tensors.append(("router.w", (n_embd, 4 * cast_routes), w))

    for l in range(1, layers + 1):
        if l in drop_layers:
            continue
        data: List[float] = []
        for j in range(rank):
            row = [0.0] * n_embd
            row[(l + j) % n_embd] = 1.0
            row[(l + j + 1) % n_embd] = 0.5
            norm = math.sqrt(sum(x * x for x in row))
            row = [x / norm for x in row]
            data.extend(row)
        dims = (n_embd,) if rank == 1 else (n_embd, rank)
        tensors.append((f"direction.{l}", dims, data))

    alignment = 32
    def _str_bytes(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(strs) + len(ints) + 1)
    for k, v in strs:
        buf += _str_bytes(k) + struct.pack("<I", 8) + _str_bytes(v)
    for k, v in ints:
        buf += _str_bytes(k) + struct.pack("<I", 5) + struct.pack("<i", int(v))
    buf += _str_bytes("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", alignment)

    off = 0
    tdir = bytearray()
    for name, dims, data in tensors:
        tdir += _str_bytes(name)
        tdir += struct.pack("<I", len(dims))
        for d in dims:
            tdir += struct.pack("<Q", d)
        tdir += struct.pack("<I", 0)  # F32
        tdir += struct.pack("<Q", off)
        nbytes = len(data) * 4
        off += ((nbytes + alignment - 1) // alignment) * alignment
    buf += tdir
    while len(buf) % alignment:
        buf.append(0)
    for _, _, data in tensors:
        buf += struct.pack(f"<{len(data)}f", *data)
        while len(buf) % alignment:
            buf.append(0)

    gguf_path.parent.mkdir(parents=True, exist_ok=True)
    gguf_path.write_bytes(bytes(buf))
    if json_sidecar is not None:
        side = gguf_path.with_suffix(".json")
        side.write_text(json_sidecar, encoding="utf-8")
    return gguf_path


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
