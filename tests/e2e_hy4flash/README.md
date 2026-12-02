# RadianceHy4Flash Opaque-Box 4-Tier E2E Test Suite

Deterministic, requirement-driven, opaque-box E2E test suite for `RadianceHy4Flash` (`hy4flash-only`).

## Quick Start

```bash
# Structural & fixture self-test
python3 tests/e2e_hy4flash/run_e2e.py --self-test

# List all 166 test cases
python3 tests/e2e_hy4flash/run_e2e.py --list

# Dry run against a build directory
python3 tests/e2e_hy4flash/run_e2e.py --build-dir /path/to/build --tier all --dry-run

# Run full suite (fast ISA mode) with JSON report
python3 tests/e2e_hy4flash/run_e2e.py --build-dir /path/to/build --tier all --json-report report.json

# Run specific tier or feature(s)
python3 tests/e2e_hy4flash/run_e2e.py --build-dir /path/to/build --tier 1 --feature F1,F5,F9
python3 tests/e2e_hy4flash/run_e2e.py --build-dir /path/to/build --case T1-F14-01 --case T1-F14-02
```

## CLI Options

| Flag | Description |
|---|---|
| `--build-dir <DIR>` | CMake build directory containing `bin/`, `tests/`, and `radiance_home/`. Required except for `--self-test` / `--list`. |
| `--tier {1,2,3,4,all}` | Tier to run (`1` happy-path, `2` boundary/negative, `3` pairwise, `4` E2E scenarios, `all`). |
| `--feature F1,F2,...` | Filter to specific feature IDs (`F1`..`F14`). |
| `--case <ID>` | Filter to specific test case ID(s). |
| `--isa-suite <DIR>` | Path to `radiance-rdna4-isa-suite` (auto-discovers `$RAD_ISA_SUITE` or `survey_{1,2}/radiance-rdna4-isa-suite`). |
| `--isa-mode {fast,full}` | `fast` (default): targeted `radisa check` + `spechub.so` `collect`/`audit` + `hwprobe` + unit suite; `full`: full `radisa check-all` + `libr4d_hy4flash.so` audit. |
| `--scratch-dir <DIR>` | Scratch directory for generated fixtures (default `/root/.gemini/antigravity-cli/scratch/teamwork_tmp/e2e/run_<pid>`). |
| `--json-report <PATH>` | Write machine-readable JSON results report. |
| `--list` | Print matching test cases and exit `0`. |
| `--dry-run` | Validate arguments and print execution plan without running subprocesses. |
| `--self-test` | Verify suite coverage thresholds, unique IDs, synthetic fixture builders, and signal crash detector. |
| `--keep-scratch` | Retain auto-created scratch directory after a passing run. |

## Exit Codes

- `0`: All executed tests passed (or explicitly permitted `SKIP`, e.g. missing optional `numpy` for `hf_logits_to_kld_test.py`).
- `1`: One or more tests failed, a required build artifact/plugin was missing, or a child process terminated on a signal (`SIGSEGV`/`SIGABRT`/`SIGBUS`).
- `2`: Invalid CLI invocation or empty test filter.

## 4-Tier Architecture & Feature Matrix

- **Tier 1 (`tier1_cli_r3.py`, `tier1_gpu_isa.py`)**: 70 happy-path tests (5 per feature across `F1`..`F14`).
- **Tier 2 (`tier2_cli_r3.py`, `tier2_gpu_isa.py`)**: 70 boundary, corner, and negative graceful-error tests (5 per feature across `F1`..`F14`, verifying non-crash termination).
- **Tier 3 (`tier3_pairwise.py`)**: 18 cross-feature pairwise combination tests covering `F1`..`F14`.
- **Tier 4 (`tier4_scenarios.py`)**: 8 real-world end-to-end application workflows (`S1`..`S8`).

| Feature | Scope |
|---|---|
| `F1` | `rad-info` (`--plugins`, `--meta`, `--vocab`, `--recipe`, `--planes`, `--unreferenced`, `--profile`) |
| `F2` | `rad-schemas` & `tools/ops_doc_check.sh` |
| `F3` | `rad-avx-check` & `rad-avx-bench` host SIMD verification |
| `F4` | Text / Grammar / Chat (`rad-tokcheck`, `rad-gbnf-check`, `rad-chatparse`) |
| `F5` | `rad-convert`, recipes (`data/recipes/*`), and codebooks (`data/codebooks/*`) |
| `F6` | Calibration & KLD (`tools/calib_st2gram.py`, `tools/hf_logits_to_kld.py`, `calib-*`/`kld-*` YAML) |
| `F7` | Control Vectors (`data/vectors/hyv4flash-control-vector.*`, `project`/`add`/`cast`, `cvec_test`) |
| `F8` | Vision & Multimodal (`mm-max-patches`, media bounds, `mm_test`, `hyv4flash_arch_test`) |
| `F9` | `radiance` CLI / YAML config validation, `kv-cache-dtype: i8`, `lora`, `gpu-headroom-mib` |
| `F10` | `r4d_hy4flash_selftest` on GPU `0`, GPU `1`, and Dual-GPU `0,1` |
| `F11` | `rad-kbench` (`kernels_hy4.rkb` on GPU `0`, GPU `1`, and Dual-GPU `0,1`) |
| `F12` | `r4d_emu` SIMT fiber emulator suite (all 13 binaries + `r4d_emu_qsa sweep 100`) |
| `F13` | CTest (`fast`, `gpu`/`card` suites) & R3 compiled test binaries |
| `F14` | `radiance-rdna4-isa-suite` (`radisa` unit suite, `hwprobe` GPU `0` & `1`, `check`/`check-all`, `collect`+`audit`) |

## ROCm & Dual-R9700 (`gfx1201`) Environment Notes

- GPU tests automatically detect `render` group membership (gid `993`) and wrap commands in `sg render -c ...` when needed.
- `harness.py` prepends `/opt/rocm/lib` to `LD_LIBRARY_PATH`, `/opt/rocm/bin:/opt/rocm/llvm/bin` to `PATH`, and sets `RADIANCE_HOME=<build_dir>/radiance_home`.
- `radisa` unit tests run with `SIGHUP=SIG_DFL` so `[SIGHUP]` cleanup tests pass under non-interactive shells.
