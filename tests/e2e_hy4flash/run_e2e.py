#!/usr/bin/env python3
"""Opaque-box, requirement-driven 4-Tier E2E test suite runner for RadianceHy4Flash."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import harness
import tier1_cli_r3
import tier1_gpu_isa
import tier2_cli_r3
import tier2_gpu_isa
import tier3_pairwise
import tier4_scenarios
from harness import (
    DEFAULT_SCRATCH_BASE,
    CmdResult,
    E2EContext,
    SkipTest,
    TestCase,
    TestResult,
    assert_no_crash,
    write_calib_site_safetensors,
    write_cvec_gguf,
    write_npy_f32,
)

ALL_FEATURES = tuple(f"F{i}" for i in range(1, 15))


def collect_all_cases() -> List[TestCase]:
    cases: List[TestCase] = []
    cases.extend(tier1_cli_r3.get_cases())
    cases.extend(tier1_gpu_isa.get_cases())
    cases.extend(tier2_cli_r3.get_cases())
    cases.extend(tier2_gpu_isa.get_cases())
    cases.extend(tier3_pairwise.get_cases())
    cases.extend(tier4_scenarios.get_cases())
    return cases


def _parse_features(raw_list: Optional[List[str]]) -> Optional[set[str]]:
    if not raw_list:
        return None
    selected: set[str] = set()
    for item in raw_list:
        for tok in item.split(","):
            t = tok.strip().upper()
            if not t:
                continue
            if t not in ALL_FEATURES:
                raise ValueError(f"Unknown feature {t!r}; expected one of {', '.join(ALL_FEATURES)}")
            selected.add(t)
    return selected or None


def _parse_cases(raw_list: Optional[List[str]]) -> Optional[set[str]]:
    if not raw_list:
        return None
    selected: set[str] = set()
    for item in raw_list:
        for tok in item.split(","):
            t = tok.strip()
            if t:
                selected.add(t)
    return selected or None


def filter_cases(
    cases: Sequence[TestCase],
    *,
    tier: str,
    features: Optional[set[str]],
    case_ids: Optional[set[str]],
) -> List[TestCase]:
    tier_set = {1, 2, 3, 4} if tier == "all" else {int(tier)}
    out: List[TestCase] = []
    for c in cases:
        if c.tier not in tier_set:
            continue
        if features is not None:
            case_feats = {f.strip().upper() for f in c.feature.split(",")}
            if not (case_feats & features):
                continue
        if case_ids is not None and c.id not in case_ids:
            continue
        out.append(c)
    return out


def run_self_test() -> int:
    cases = collect_all_cases()
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        dups = [k for k, v in Counter(ids).items() if v > 1]
        print(f"SELF-TEST FAIL: duplicate test IDs: {dups}", file=sys.stderr)
        return 1

    t1_counts: Dict[str, int] = {f: 0 for f in ALL_FEATURES}
    t2_counts: Dict[str, int] = {f: 0 for f in ALL_FEATURES}
    t3_count = 0
    t4_count = 0
    t3_feats: set[str] = set()
    t4_feats: set[str] = set()

    for c in cases:
        feats = [f.strip().upper() for f in c.feature.split(",")]
        if c.tier == 1:
            for f in feats:
                t1_counts[f] += 1
        elif c.tier == 2:
            for f in feats:
                t2_counts[f] += 1
        elif c.tier == 3:
            t3_count += 1
            t3_feats.update(feats)
        elif c.tier == 4:
            t4_count += 1
            t4_feats.update(feats)

    errors: List[str] = []
    for f in ALL_FEATURES:
        if t1_counts[f] < 5:
            errors.append(f"Tier 1 coverage for {f} is {t1_counts[f]} < 5")
        if t2_counts[f] < 5:
            errors.append(f"Tier 2 coverage for {f} is {t2_counts[f]} < 5")
    if t3_count < 16:
        errors.append(f"Tier 3 count is {t3_count} < 16")
    if t4_count < 8:
        errors.append(f"Tier 4 count is {t4_count} < 8")
    missing_t3 = set(ALL_FEATURES) - t3_feats
    if missing_t3:
        errors.append(f"Tier 3 missing features: {sorted(missing_t3)}")

    # Verify synthetic fixture builders and crash detector in scratch dir
    tmp_dir = DEFAULT_SCRATCH_BASE / f"selftest_{os.getpid()}"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        st_path = write_calib_site_safetensors(tmp_dir / "site.safetensors", k=4, rows=8, linears=("blk.0.a",))
        raw = st_path.read_bytes()
        hlen = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
        assert hdr["__metadata__"]["k"] == "4"
        assert hdr["hessian_upper"]["shape"] == [10]

        gguf_path = write_cvec_gguf(tmp_dir / "vec.gguf", n_embd=16, layers=2, rank=4, per_stream=True, json_sidecar='{"mode":"project"}')
        assert gguf_path.read_bytes()[:4] == b"GGUF"
        assert gguf_path.with_suffix(".json").is_file()

        npy_path = write_npy_f32(tmp_dir / "m.npy", [[1.0, 2.0], [3.0, 4.0]])
        assert npy_path.read_bytes()[:6] == b"\x93NUMPY"

        # Verify signal crash detector catches negative returncode and shell 132/133/139/143
        for argv, bad_rc, shell in (
            (["x"], -11, False),
            (["x"], 139, True),
            (["bash", "x"], 132, False),
            (["sh", "x"], 133, False),
            (["sg", "render", "-c", "x"], 143, False),
        ):
            caught = False
            try:
                assert_no_crash(CmdResult(argv, " ".join(argv), bad_rc, "", "", 0.0), via_shell=shell)
            except AssertionError:
                caught = True
            if not caught:
                errors.append(f"Crash detector failed to catch argv={argv} rc={bad_rc} (shell={shell})")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if errors:
        for e in errors:
            print(f"SELF-TEST FAIL: {e}", file=sys.stderr)
        return 1

    print(
        f"SELF-TEST PASS: {len(cases)} total cases "
        f"(T1={sum(t1_counts.values())}, T2={sum(t2_counts.values())}, T3={t3_count}, T4={t4_count}); "
        f"all 14 features F1..F14 >=5 in T1 & T2; fixture & crash checks OK."
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="RadianceHy4Flash opaque-box 4-Tier E2E test suite runner",
    )
    ap.add_argument("--build-dir", type=Path, help="Path to CMake build directory")
    ap.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "all"),
        default="all",
        help="Test tier to execute (1, 2, 3, 4, or all; default: all)",
    )
    ap.add_argument("--feature", action="append", help="Filter by feature ID(s), e.g. F1,F5")
    ap.add_argument("--case", action="append", help="Filter by exact case ID(s), e.g. T1-F1-01")
    ap.add_argument("--isa-suite", type=Path, help="Path to radiance-rdna4-isa-suite")
    ap.add_argument(
        "--isa-mode",
        choices=("fast", "full"),
        default="fast",
        help="F14 ISA check mode: fast (targeted check+collect) or full (check-all)",
    )
    ap.add_argument("--scratch-dir", type=Path, help="Scratch working directory (never /tmp)")
    ap.add_argument("--json-report", type=Path, help="Write JSON execution report to PATH")
    ap.add_argument("--list", action="store_true", help="List matching test cases and exit 0")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan without executing tests")
    ap.add_argument("--self-test", action="store_true", help="Run suite structural & fixture self-test")
    ap.add_argument("--keep-scratch", action="store_true", help="Keep scratch directory after run")

    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        return run_self_test()

    try:
        features = _parse_features(args.feature)
        case_ids = _parse_cases(args.case)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    all_cases = collect_all_cases()
    selected = filter_cases(all_cases, tier=args.tier, features=features, case_ids=case_ids)

    if args.list:
        for c in selected:
            print(f"{c.id:12s} | T{c.tier} | {c.feature:14s} | {c.description}")
        print(f"\nTotal listed: {len(selected)}")
        return 0

    if not args.build_dir:
        print("error: --build-dir is required unless --self-test or --list is used", file=sys.stderr)
        return 2
    if not args.build_dir.is_dir():
        print(f"error: --build-dir does not exist or is not a directory: {args.build_dir}", file=sys.stderr)
        return 2
    if not selected:
        print("error: no test cases matched the requested filters", file=sys.stderr)
        return 2

    auto_scratch = args.scratch_dir is None
    scratch_dir = args.scratch_dir if args.scratch_dir else (DEFAULT_SCRATCH_BASE / f"run_{os.getpid()}")

    if args.dry_run:
        isa_suite = args.isa_suite.resolve() if args.isa_suite else harness.discover_isa_suite()
        print(
            f"DRY-RUN: build_dir={args.build_dir.resolve()} tier={args.tier} "
            f"isa_mode={args.isa_mode} isa_suite={isa_suite} cases={len(selected)}"
        )
        for c in selected:
            print(f"  [DRY-RUN] {c.id} (T{c.tier} {c.feature}): {c.description}")
        return 0

    ctx = E2EContext(
        build_dir=args.build_dir,
        scratch_dir=scratch_dir,
        isa_suite=args.isa_suite,
        isa_mode=args.isa_mode,
        dry_run=False,
    )

    results: List[TestResult] = []
    t_suite_start = time.monotonic()

    try:
        for c in selected:
            ctx.last_cmd = ""
            ctx.last_rc = None
            t0 = time.monotonic()
            try:
                detail = c.fn(ctx)
                status = "PASS"
            except SkipTest as exc:
                status = "SKIP"
                detail = str(exc)
            except Exception as exc:  # noqa: BLE001
                status = "FAIL"
                detail = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, AssertionError):
                    detail += "\n" + traceback.format_exc(limit=4)
            dur = time.monotonic() - t0
            res = TestResult(
                id=c.id,
                tier=c.tier,
                feature=c.feature,
                status=status,
                duration_s=round(dur, 4),
                command=ctx.last_cmd,
                returncode=ctx.last_rc,
                detail=detail,
            )
            results.append(res)
            tag = f"[{status:4s}]"
            print(f"{tag} {c.id:12s} (T{c.tier} {c.feature}) {dur:6.2f}s -- {detail.splitlines()[0]}")
            sys.stdout.flush()
    finally:
        total_dur = round(time.monotonic() - t_suite_start, 3)
        counts = Counter(r.status for r in results)
        if args.json_report:
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "build_dir": str(ctx.build_dir),
                "tier": args.tier,
                "isa_mode": ctx.isa_mode,
                "isa_suite": str(ctx.isa_suite) if ctx.isa_suite else None,
                "duration_s": total_dur,
                "summary": {
                    "total": len(results),
                    "pass": counts.get("PASS", 0),
                    "fail": counts.get("FAIL", 0),
                    "skip": counts.get("SKIP", 0),
                },
                "results": [
                    {
                        "id": r.id,
                        "tier": r.tier,
                        "feature": r.feature,
                        "status": r.status,
                        "duration_s": r.duration_s,
                        "returncode": r.returncode,
                        "command": r.command,
                        "detail": r.detail,
                    }
                    for r in results
                ],
            }
            args.json_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

        if not args.keep_scratch and auto_scratch and counts.get("FAIL", 0) == 0:
            shutil.rmtree(ctx.scratch_dir, ignore_errors=True)

    print(
        f"\nSUMMARY: total={len(results)} PASS={counts.get('PASS', 0)} "
        f"FAIL={counts.get('FAIL', 0)} SKIP={counts.get('SKIP', 0)} in {total_dur:.2f}s"
    )
    return 1 if counts.get("FAIL", 0) > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
