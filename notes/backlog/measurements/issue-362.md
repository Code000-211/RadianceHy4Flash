# #362: a chained form of the quantising MoE gather (`moe_gather_inv_i8g`)

Not a backlog item: issue #362. Measured by adamczhang (with Claude Code) on a local machine, 2026-11-30 05:59 to 06:15 CT.

- **Before:** `855f2b6b` (the merge base, `claude/peaceful-wright-hhqnhi`). **After:** `d47d75e1` (the code commit
  measured; this file's commit sits on top of it and changes nothing else).
- **Machine:** 2x AMD Radeon AI PRO R9700 (gfx1201), TP2 on HIP 0 + HIP 2 (both Gen5 x16 cards on x8 root ports),
  power cap 270 W read back on both cards (`hwmon/power1_cap`). Ryzen 9 9950X3D, 121 GiB RAM. Linux 7.0.0-44-generic
  with its in-kernel amdgpu, ROCm 10.1.0 (`/opt/rocm/core-10.1`).
- **Container:** none, a native build. Release, g++-14, HIP clang++ from ROCm 10.1, `RAD_GPU_TARGETS=gfx1201`, ccache.
  Both sides were configured identically.
- **Model and config:** `hy4-flash-iqr-v4-u3.rad`. The yamls are `scripts/backlog/nospec.yaml` with the model path changed
  and `prefix-cache-mib` 16384 → 4096 (the 121 GiB host can't hold the pinned n-gram table, the host pool and a 16 GiB
  prefix tier): `tp: 2`, `placement: expert_tiered`, `host-pool-mib: 39000`, **`ngram-placement: ram`**,
  `max-model-len: 65536`, `max-num-batched-tokens: 2048`, `checkpoint-interval: 1984`, `max-num-seqs: 8`,
  `prefix-resume: nearest`, `busy-prefill-chunk: auto`, `gpu-headroom-mib: 128`, kernels `libr4d,libavx`. DFly2 is the
  same file plus the owner's drafting setup: kernels `+spechub`, `checkpoint-slots: 128`, `num-speculative-tokens: 5`,
  `draft-window: fixed`, `draft-coupling: on`, `draft-verify: traversal`, `draft-depth: adaptive`,
  `draft-depth-load: on`, `draft-depth-load-from: 1`, `draft-suffix: on`.
- **Method:** each run is one server start, then a probe with phases `c1` (1 client, 256 tokens), `c8` (8 clients,
  256 tokens each) and `greedy` (4 fixed prompts, temperature 0), then a server stop. The same prompts are used on both
  sides. The order is A1 B1 B2 A2 A3 B3, nospec first, then DFly2. AQL stamps (`RADIANCE_AQL_STAMP=1`) were on for every
  run, and the stamps were filtered to played (taped) passes, pass id < 2^40, before attribution. `HIP_VISIBLE_DEVICES=0,2`.
  HIP 0 was idle before each run (3 to 6 %, 14 to 20 W).
- **Rows (§2):** (1) greedy sha256 parity; (2) the targeted kernel, the q8 gather (`gather_kernel16_q8` →
  `r4dchain_moe_gather16_q8`): its form, its start-after-frontier (launch-to-start) per pass, and the decode pass wall
  and idle around it; (3) end to end, c1 and c8 tok/s and ms per decode step. `c8 ms_step` is
  (all_decoding_s[1] − all_decoding_s[0]) / decode_steps.

## Summary (medians of 3 a side; the per-run raw lines are below)

| row | before 855f2b6b | after d47d75e1 | Δ |
|---|---|---|---|
| nospec c1 ms_step | 11.987 [11.987, 12.003, 11.974] | 11.710 [11.877, 11.710, 11.700] | −2.31 %, ranges don't overlap |
| nospec c1 tok/s | 82.06 [82.06, 81.93, 82.14] | 83.93 [82.80, 83.93, 84.01] | +2.28 % |
| nospec c8 ms_step | 21.620 [21.694, 21.620, 21.501] | 21.498 [21.342, 21.498, 21.542] | −0.56 %, ranges overlap |
| nospec c8 tok/s | 354.38 [353.42, 354.38, 356.59] | 356.54 [358.97, 356.54, 355.70] | +0.61 % |
| nospec c1 pass wall / idle ms | 11.862 / 0.410 | 11.587 / 0.167 | −0.275 / −0.243 |
| nospec c8 pass wall / idle ms | 21.530 / 0.658 | 21.405 / 0.379 | −0.125 / −0.279 |
| q8 gather form, c1 (dispatches) | plain 10455 | chained 10455 | |
| q8 gather launch-to-start, c1 sum a pass | 0.121 ms (p50 2.92 µs) | 0.000 ms (p50 0.00 µs) | gone |
| DFly2 c1 ms_step | 20.091 [19.978, 20.097, 20.091] | 19.789 [19.789, 19.756, 19.812] | −1.50 %, ranges don't overlap |
| DFly2 c1 tok/s | 160.21 [161.14, 160.19, 160.21] | 162.62 [162.62, 162.82, 162.39] | +1.50 % (3.368 tok/step, 76 steps in all 6 runs) |
| DFly2 c1 main pass wall / idle ms | 15.618 / 0.530 | 15.389 / 0.289 | −0.229 / −0.241 |
| DFly2 c8 tok/s | 448.92 [442.26, 458.15, 448.92] | 441.60 [441.60, 435.32, 457.32] | follows acceptance: tok/step 20.1 to 22.5 on both sides |
| greedy sha256 | 1 set per config | the same set per config | identical in all 6 runs of each config |

DFly2 c8 is reported for completeness. Its step count and tokens per step change from run to run on both sides (the
drafter's acceptance), so its tok/s and ms_step move with acceptance, not with the change. Its main pass idle falls
from 1.378 to 0.982 ms.

## Correctness (no GPU numbers)

- libr4d selftest, all rows, HIP 2: 649 rows, 0 failures, 282 skipped. The chained rows of `moe_gather_inv_i8g` (new in
  this change), verbatim:
  ```
  ok    moe_gather_inv_i8g, group 128, chained at M=1: byte-identical to moe_gather_inv + had_quant_act_i8g
  ok    moe_gather_inv_i8g, group 128, chained at M=1, f32 routing weights: byte-identical to moe_gather_inv + had_quant_act_i8g
  ok    moe_gather_inv_i8g, group 128, chained at M=8: byte-identical to moe_gather_inv + had_quant_act_i8g
  ok    moe_gather_inv_i8g, group 128, chained at M=8, f32 routing weights: byte-identical to moe_gather_inv + had_quant_act_i8g
  ok    moe_gather_inv_i8g, group 128, chained at M=64: byte-identical to moe_gather_inv + had_quant_act_i8g
  ok    moe_gather_inv_i8g, group 128, chained at M=64, f32 routing weights: byte-identical to moe_gather_inv + had_quant_act_i8g
  ok    moe_gather_inv_i8g, group 128, chained at M=65: byte-identical to moe_gather_inv + had_quant_act_i8g
  ok    moe_gather_inv_i8g, group 128, chained at M=65, f32 routing weights: byte-identical to moe_gather_inv + had_quant_act_i8g
  ok    moe_gather_inv_i8g, group 256, chained at M=8, f32 routing weights: byte-identical to moe_gather_inv + had_quant_act_i8g
  ```
- ctest, all 255 tests (card tests on HIP 2): 249 passed, 3 skipped (`host_experts_test`, `nemotron35_device_test` and
  `r4d_bf16_capacity_test` skip themselves), 3 failed: `mem_test_card` (segfault), `place_test_card` (timeout) and
  `table_fill_test_card` (`a_shared_table_is_filled_once_and_pinned_by_the_next_engine`). **All 3 fail the same way on
  the base 855f2b6b** (its binaries, run serially on HIP 2), so they don't come from this change. `chain_scalar_audit`,
  `r4d_emu_moefuse`, `halo_emu_moefuse`, `hyv4flash_arch_test`, `sched_test` and `avx_check` passed.

## What else happened

- **A startup segfault on both sides (pre-existing).** In an earlier session of the same A/B (05:49 to 05:57), 3 of 20
  server starts (counting both sessions) died about 2 s in, after `startup: declare` and before ready. Each was
  `segfault ... error 4` at the first byte past a page, in `rad::aql::bundle_code_object`. 2 were on the base and 1 on
  the head (B2 try 1 on the head; A3 try 1 and A3's refill on the base). None of the 12 starts above crashed. A crashed
  start gives no timing, and its slot was run again.
- **One run marked invalid.** In that earlier session, my own driver-script error left one head-side server running
  after its probe. The next base-side slot (A3's refill) then probed that leftover server instead of its own, so it is
  invalid and not used. Because of this and the crashes, the earlier session was set aside, and a fresh full
  interleaved set (the runs below) was taken. The earlier session's valid runs agree: c1 ms_step base [11.960, 12.279],
  head [11.702, 11.683, 12.303], with the greedy set identical. The two slow runs (12.279 and 12.303) each came right
  after a crashed start.
- AER: 0 corrected / 0 fatal / 0 nonfatal on both cards before and after every run, with links at Gen5 x16.

## Raw lines, per run (in run order)

Each block has the probe's c1 and c8 rows (from its JSON), the greedy sha256 prefixes / generated tokens, and the stamp
rows. For nospec: `gaps` (the dominant decode tape's pass wall, idle and chained / launched-ahead dispatches), `gather`
(the q8 gather's form and its start-after-frontier, and the dispatch after it), and `attr` (the gather's charged
time). For DFly2: `tapes` (the main-model and drafter tapes, with the q8 gather's launch-to-start). Last come the PCIe
AER lines.

### nospec (tp2-nospec-u3.yaml), phases c1, c8, greedy

**A1** (base 855f2b6b, started 05:59:16 AM):
```
probe c1: agg_tps 82.0566086775171 decode_steps 255.0 tok_per_step 1.003921568627451 ms_step 11.986851224712296 all_decoding_s [0.06307506561279297, 3.1197221279144287] gen 256
probe c8: agg_tps 353.41595753907393 decode_steps 255.0 tok_per_step 8.031372549019608 ms_step None all_decoding_s [0.2404325008392334, 5.772306442260742] gen 2048
greedy: d6da4fb33eed29de/256 0699709c4be29115/256 e7a23c5d9a2f3a45/102 d21e722efd0c907f/64
gaps == c1 tape 1052: 255 passes x 1040; queues {'2050': 1040}
gaps wall 11.862 ms  idle 0.409 ms (3.4%)  chained 987/1040  launched-ahead 912/1040
gaps == c8 tape 1136: 253 passes x 1124; queues {'2050': 1124}
gaps wall 21.598 ms  idle 0.661 ms (3.1%)  chained 1071/1124  launched-ahead 968/1124
gather == c1 tape 1052: 255 passes; q8 gathers 41.0/pass {'plain': 10455} chained-bit 0.00 launched-ahead 0.00
gather gather start-after-frontier p10 2.76 p50 2.92 p90 3.08 us mean 2.95 us  sum 0.121 ms/pass;  run p50 2.48 us
gather follower start-after-frontier p10 2.72 p50 2.80 p90 2.96 us mean 2.94 us  sum 0.121 ms/pass
gather == c8 tape 1136: 253 passes; q8 gathers 41.0/pass {'plain': 10373} chained-bit 0.00 launched-ahead 0.00
gather gather start-after-frontier p10 2.88 p50 3.00 p90 3.24 us mean 3.10 us  sum 0.127 ms/pass;  run p50 2.76 us
gather follower start-after-frontier p10 2.80 p50 2.88 p90 3.68 us mean 3.28 us  sum 0.134 ms/pass
attr N13r4d_moegather12_GLOBAL__N_118gather_kerne x   41     0.101 ms    0.9 %  each      2.5 us
attr N13r4d_moegather12_GLOBAL__N_118gather_kerne x   41     0.113 ms    0.5 %  each      2.8 us
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**B1** (head d47d75e1, started 06:00:30 AM):
```
probe c1: agg_tps 82.79707848814121 decode_steps 255.0 tok_per_step 1.003921568627451 ms_step 11.877495634789561 all_decoding_s [0.06305599212646484, 3.0918173789978027] gen 256
probe c8: agg_tps 358.9728064118464 decode_steps 255.0 tok_per_step 8.031372549019608 ms_step None all_decoding_s [0.240553617477417, 5.682875871658325] gen 2048
greedy: d6da4fb33eed29de/256 0699709c4be29115/256 e7a23c5d9a2f3a45/102 d21e722efd0c907f/64
gaps == c1 tape 1052: 255 passes x 1040; queues {'2050': 1040}
gaps wall 11.755 ms  idle 0.168 ms (1.4%)  chained 1028/1040  launched-ahead 994/1040
gaps == c8 tape 1136: 253 passes x 1124; queues {'2050': 1124}
gaps wall 21.262 ms  idle 0.379 ms (1.8%)  chained 1112/1124  launched-ahead 1052/1124
gather == c1 tape 1052: 255 passes; q8 gathers 41.0/pass {'chained': 10455} chained-bit 1.00 launched-ahead 1.00
gather gather start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass;  run p50 5.52 us
gather follower start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass
gather == c8 tape 1136: 253 passes; q8 gathers 41.0/pass {'chained': 10373} chained-bit 1.00 launched-ahead 1.00
gather gather start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass;  run p50 5.64 us
gather follower start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.02 us  sum 0.001 ms/pass
attr N13r4d_moegather12_GLOBAL__N_124moe_gather16 x   41     0.087 ms    0.7 %  each      2.1 us
attr N13r4d_moegather12_GLOBAL__N_124moe_gather16 x   41     0.130 ms    0.6 %  each      3.2 us
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**B2** (head d47d75e1, started 06:01:42 AM):
```
probe c1: agg_tps 83.93061568294677 decode_steps 255.0 tok_per_step 1.003921568627451 ms_step 11.710321201997644 all_decoding_s [0.0638725757598877, 3.050004482269287] gen 256
probe c8: agg_tps 356.5385937081043 decode_steps 255.0 tok_per_step 8.031372549019608 ms_step None all_decoding_s [0.24054408073425293, 5.722610712051392] gen 2048
greedy: d6da4fb33eed29de/256 0699709c4be29115/256 e7a23c5d9a2f3a45/102 d21e722efd0c907f/64
gaps == c1 tape 1052: 255 passes x 1040; queues {'2050': 1040}
gaps wall 11.587 ms  idle 0.167 ms (1.4%)  chained 1028/1040  launched-ahead 994/1040
gaps == c8 tape 1136: 253 passes x 1124; queues {'2050': 1124}
gaps wall 21.405 ms  idle 0.379 ms (1.8%)  chained 1112/1124  launched-ahead 1052/1124
gather == c1 tape 1052: 255 passes; q8 gathers 41.0/pass {'chained': 10455} chained-bit 1.00 launched-ahead 1.00
gather gather start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass;  run p50 5.52 us
gather follower start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass
gather == c8 tape 1136: 253 passes; q8 gathers 41.0/pass {'chained': 10373} chained-bit 1.00 launched-ahead 1.00
gather gather start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass;  run p50 5.68 us
gather follower start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.02 us  sum 0.001 ms/pass
attr N13r4d_moegather12_GLOBAL__N_124moe_gather16 x   41     0.088 ms    0.8 %  each      2.1 us
attr N13r4d_moegather12_GLOBAL__N_124moe_gather16 x   41     0.130 ms    0.6 %  each      3.2 us
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**A2** (base 855f2b6b, started 06:02:56 AM):
```
probe c1: agg_tps 81.93085143723259 decode_steps 255.0 tok_per_step 1.003921568627451 ms_step 12.003306781544405 all_decoding_s [0.06365728378295898, 3.1245005130767822] gen 256
probe c8: agg_tps 354.38189085672497 decode_steps 255.0 tok_per_step 8.031372549019608 ms_step None all_decoding_s [0.2434525489807129, 5.756655693054199] gen 2048
greedy: d6da4fb33eed29de/256 0699709c4be29115/256 e7a23c5d9a2f3a45/102 d21e722efd0c907f/64
gaps == c1 tape 1052: 255 passes x 1040; queues {'2050': 1040}
gaps wall 11.878 ms  idle 0.410 ms (3.5%)  chained 987/1040  launched-ahead 912/1040
gaps == c8 tape 1136: 253 passes x 1124; queues {'2050': 1124}
gaps wall 21.530 ms  idle 0.658 ms (3.1%)  chained 1071/1124  launched-ahead 968/1124
gather == c1 tape 1052: 255 passes; q8 gathers 41.0/pass {'plain': 10455} chained-bit 0.00 launched-ahead 0.00
gather gather start-after-frontier p10 2.76 p50 2.92 p90 3.08 us mean 2.96 us  sum 0.121 ms/pass;  run p50 2.48 us
gather follower start-after-frontier p10 2.72 p50 2.80 p90 3.00 us mean 2.96 us  sum 0.121 ms/pass
gather == c8 tape 1136: 253 passes; q8 gathers 41.0/pass {'plain': 10373} chained-bit 0.00 launched-ahead 0.00
gather gather start-after-frontier p10 2.88 p50 3.00 p90 3.24 us mean 3.13 us  sum 0.128 ms/pass;  run p50 2.76 us
gather follower start-after-frontier p10 2.80 p50 2.92 p90 3.68 us mean 3.30 us  sum 0.135 ms/pass
attr N13r4d_moegather12_GLOBAL__N_118gather_kerne x   41     0.102 ms    0.9 %  each      2.5 us
attr N13r4d_moegather12_GLOBAL__N_118gather_kerne x   41     0.114 ms    0.5 %  each      2.8 us
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**A3** (base 855f2b6b, started 06:04:10 AM):
```
probe c1: agg_tps 82.13773970824452 decode_steps 255.0 tok_per_step 1.003921568627451 ms_step 11.974193535599055 all_decoding_s [0.06320691108703613, 3.116626262664795] gen 256
probe c8: agg_tps 356.58685876508173 decode_steps 255.0 tok_per_step 8.031372549019608 ms_step None all_decoding_s [0.23843884468078613, 5.721094846725464] gen 2048
greedy: d6da4fb33eed29de/256 0699709c4be29115/256 e7a23c5d9a2f3a45/102 d21e722efd0c907f/64
gaps == c1 tape 1052: 255 passes x 1040; queues {'2050': 1040}
gaps wall 11.847 ms  idle 0.410 ms (3.5%)  chained 987/1040  launched-ahead 912/1040
gaps == c8 tape 1136: 253 passes x 1124; queues {'2050': 1124}
gaps wall 21.410 ms  idle 0.654 ms (3.1%)  chained 1071/1124  launched-ahead 969/1124
gather == c1 tape 1052: 255 passes; q8 gathers 41.0/pass {'plain': 10455} chained-bit 0.00 launched-ahead 0.00
gather gather start-after-frontier p10 2.80 p50 2.92 p90 3.12 us mean 2.96 us  sum 0.121 ms/pass;  run p50 2.48 us
gather follower start-after-frontier p10 2.72 p50 2.84 p90 3.04 us mean 2.98 us  sum 0.122 ms/pass
gather == c8 tape 1136: 253 passes; q8 gathers 41.0/pass {'plain': 10373} chained-bit 0.00 launched-ahead 0.00
gather gather start-after-frontier p10 2.88 p50 3.00 p90 3.24 us mean 3.11 us  sum 0.127 ms/pass;  run p50 2.76 us
gather follower start-after-frontier p10 2.80 p50 2.88 p90 3.68 us mean 3.30 us  sum 0.135 ms/pass
attr N13r4d_moegather12_GLOBAL__N_118gather_kerne x   41     0.101 ms    0.9 %  each      2.5 us
attr N13r4d_moegather12_GLOBAL__N_118gather_kerne x   41     0.114 ms    0.5 %  each      2.8 us
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**B3** (head d47d75e1, started 06:05:24 AM):
```
probe c1: agg_tps 84.00857500342687 decode_steps 255.0 tok_per_step 1.003921568627451 ms_step 11.699741026934456 all_decoding_s [0.06379866600036621, 3.0472326278686523] gen 256
probe c8: agg_tps 355.6986943273991 decode_steps 255.0 tok_per_step 8.031372549019608 ms_step None all_decoding_s [0.24186015129089355, 5.735028505325317] gen 2048
greedy: d6da4fb33eed29de/256 0699709c4be29115/256 e7a23c5d9a2f3a45/102 d21e722efd0c907f/64
gaps == c1 tape 1052: 255 passes x 1040; queues {'2050': 1040}
gaps wall 11.576 ms  idle 0.167 ms (1.4%)  chained 1028/1040  launched-ahead 994/1040
gaps == c8 tape 1136: 253 passes x 1124; queues {'2050': 1124}
gaps wall 21.451 ms  idle 0.392 ms (1.8%)  chained 1112/1124  launched-ahead 1051/1124
gather == c1 tape 1052: 255 passes; q8 gathers 41.0/pass {'chained': 10455} chained-bit 1.00 launched-ahead 1.00
gather gather start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass;  run p50 5.48 us
gather follower start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass
gather == c8 tape 1136: 253 passes; q8 gathers 41.0/pass {'chained': 10373} chained-bit 1.00 launched-ahead 1.00
gather gather start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.00 us  sum 0.000 ms/pass;  run p50 5.68 us
gather follower start-after-frontier p10 0.00 p50 0.00 p90 0.00 us mean 0.01 us  sum 0.001 ms/pass
attr N13r4d_moegather12_GLOBAL__N_124moe_gather16 x   41     0.088 ms    0.8 %  each      2.1 us
attr N13r4d_moegather12_GLOBAL__N_124moe_gather16 x   41     0.131 ms    0.6 %  each      3.2 us
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```

### DFly2 (tp2-dfly2-u3.yaml), phases c1, c8, greedy

**A1** (base 855f2b6b, started 06:08:38 AM):
```
probe c1: agg_tps 161.1411512686839 decode_steps 76.0 tok_per_step 3.3684210526315788 ms_step 19.97831934376767 all_decoding_s [0.07026505470275879, 1.5886173248291016] gen 256
probe c8: agg_tps 442.262777346953 decode_steps 99.0 tok_per_step 20.68686868686869 ms_step None all_decoding_s [0.30973172187805176, 3.6364476680755615] gen 2048
greedy: 5b7a3975defae9d6/256 f55fe02071d85330/256 0075e702dfdf7353/103 ae637dc52a38fab7/64
tapes == c1: 152 stamped passes in 2 tapes, 76.0 decode steps; all passes: wall 18.914 idle 0.692 ms a step
tapes tape  1137 MAIN       75 passes (+0 other len) x 1125: wall 15.600 idle 0.530 ms chained 1071 ahead 984 | q8 gather 41/pass lts p50 2.92 p90 3.08 us sum 0.121 ms, follower p50 2.80 sum 0.124
tapes tape   271 DRAFTER    77 passes (+0 other len) x  271: wall 3.474 idle 0.167 ms chained 266 ahead 237
tapes main-all (gather tapes, wall < 2x MAIN): 75 passes, mean 1125 disp: wall 15.600 idle 0.530 ms, ahead 984, q8 gather lts sum 0.121 follower 0.124 ms
tapes drafter-all (merge tapes): 77 passes, mean 271 disp: wall 3.474 idle 0.167 ms, ahead 237
tapes == c8: 134 stamped passes in 4 tapes, 99.0 decode steps; all passes: wall 23.513 idle 0.805 ms a step
tapes tape  1314 MAIN       44 passes (+0 other len) x 1302: wall 43.213 idle 1.464 ms chained 1248 ahead 1122 | q8 gather 41/pass lts p50 3.04 p90 3.92 us sum 0.143 ms, follower p50 2.96 sum 0.158
tapes tape   266 DRAFTER    72 passes (+0 other len) x  266: wall 4.553 idle 0.176 ms chained 261 ahead 239
tapes main-all (gather tapes, wall < 2x MAIN): 47 passes, mean 1291 disp: wall 41.500 idle 1.399 ms, ahead 1114, q8 gather lts sum 0.142 follower 0.156 ms
tapes drafter-all (merge tapes): 87 passes, mean 267 disp: wall 4.337 idle 0.161 ms, ahead 240
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**B1** (head d47d75e1, started 06:09:44 AM):
```
probe c1: agg_tps 162.62315516919148 decode_steps 76.0 tok_per_step 3.3684210526315788 ms_step 19.789429087387887 all_decoding_s [0.0701138973236084, 1.574110507965088] gen 256
probe c8: agg_tps 441.59663187211714 decode_steps 100.0 tok_per_step 20.48 ms_step None all_decoding_s [0.29881858825683594, 3.454362154006958] gen 2048
greedy: 5b7a3975defae9d6/256 f55fe02071d85330/256 0075e702dfdf7353/103 ae637dc52a38fab7/64
tapes == c1: 152 stamped passes in 2 tapes, 76.0 decode steps; all passes: wall 18.772 idle 0.456 ms a step
tapes tape  1137 MAIN       75 passes (+0 other len) x 1125: wall 15.453 idle 0.291 ms chained 1112 ahead 1065 | q8 gather 41/pass lts p50 0.00 p90 0.00 us sum 0.000 ms, follower p50 0.00 sum 0.001
tapes tape   271 DRAFTER    77 passes (+0 other len) x  271: wall 3.476 idle 0.167 ms chained 266 ahead 238
tapes main-all (gather tapes, wall < 2x MAIN): 75 passes, mean 1125 disp: wall 15.453 idle 0.291 ms, ahead 1065, q8 gather lts sum 0.000 follower 0.001 ms
tapes drafter-all (merge tapes): 77 passes, mean 271 disp: wall 3.476 idle 0.167 ms, ahead 238
tapes == c8: 138 stamped passes in 5 tapes, 100.0 decode steps; all passes: wall 22.991 idle 0.630 ms a step
tapes tape  1314 MAIN       42 passes (+0 other len) x 1302: wall 41.562 idle 1.111 ms chained 1289 ahead 1206 | q8 gather 41/pass lts p50 0.00 p90 0.00 us sum 0.000 ms, follower p50 0.00 sum 0.000
tapes tape   266 DRAFTER    73 passes (+0 other len) x  266: wall 4.532 idle 0.170 ms chained 261 ahead 240
tapes main-all (gather tapes, wall < 2x MAIN): 50 passes, mean 1275 disp: wall 38.336 idle 0.982 ms, ahead 1184, q8 gather lts sum 0.000 follower 0.000 ms
tapes drafter-all (merge tapes): 88 passes, mean 267 disp: wall 4.344 idle 0.157 ms, ahead 241
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**B2** (head d47d75e1, started 06:10:48 AM):
```
probe c1: agg_tps 162.82201458350457 decode_steps 76.0 tok_per_step 3.3684210526315788 ms_step 19.755670898839046 all_decoding_s [0.07076644897460938, 1.572197437286377] gen 256
probe c8: agg_tps 435.3219687588481 decode_steps 102.0 tok_per_step 20.07843137254902 ms_step None all_decoding_s [0.295438289642334, 3.719320297241211] gen 2048
greedy: 5b7a3975defae9d6/256 f55fe02071d85330/256 0075e702dfdf7353/103 ae637dc52a38fab7/64
tapes == c1: 152 stamped passes in 2 tapes, 76.0 decode steps; all passes: wall 18.730 idle 0.456 ms a step
tapes tape  1137 MAIN       75 passes (+0 other len) x 1125: wall 15.389 idle 0.289 ms chained 1112 ahead 1065 | q8 gather 41/pass lts p50 0.00 p90 0.00 us sum 0.000 ms, follower p50 0.00 sum 0.001
tapes tape   271 DRAFTER    77 passes (+0 other len) x  271: wall 3.498 idle 0.169 ms chained 266 ahead 237
tapes main-all (gather tapes, wall < 2x MAIN): 75 passes, mean 1125 disp: wall 15.389 idle 0.289 ms, ahead 1065, q8 gather lts sum 0.000 follower 0.001 ms
tapes drafter-all (merge tapes): 77 passes, mean 271 disp: wall 3.498 idle 0.169 ms, ahead 237
tapes == c8: 145 stamped passes in 4 tapes, 102.0 decode steps; all passes: wall 25.122 idle 0.679 ms a step
tapes tape  1314 MAIN       50 passes (+0 other len) x 1302: wall 41.391 idle 1.050 ms chained 1289 ahead 1210 | q8 gather 41/pass lts p50 0.00 p90 0.00 us sum 0.001 ms, follower p50 0.00 sum 0.000
tapes tape   266 DRAFTER    74 passes (+0 other len) x  266: wall 4.593 idle 0.172 ms chained 261 ahead 240
tapes main-all (gather tapes, wall < 2x MAIN): 56 passes, mean 1283 disp: wall 38.756 idle 0.976 ms, ahead 1194, q8 gather lts sum 0.001 follower 0.000 ms
tapes drafter-all (merge tapes): 89 passes, mean 267 disp: wall 4.406 idle 0.165 ms, ahead 240
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**A2** (base 855f2b6b, started 06:11:53 AM):
```
probe c1: agg_tps 160.1876024070916 decode_steps 76.0 tok_per_step 3.3684210526315788 ms_step 20.097105126631888 all_decoding_s [0.07064223289489746, 1.598022222518921] gen 256
probe c8: agg_tps 458.1493681784093 decode_steps 91.0 tok_per_step 22.505494505494507 ms_step None all_decoding_s [0.29667234420776367, 3.6830859184265137] gen 2048
greedy: 5b7a3975defae9d6/256 f55fe02071d85330/256 0075e702dfdf7353/103 ae637dc52a38fab7/64
tapes == c1: 152 stamped passes in 2 tapes, 76.0 decode steps; all passes: wall 18.939 idle 0.691 ms a step
tapes tape  1137 MAIN       75 passes (+0 other len) x 1125: wall 15.618 idle 0.530 ms chained 1071 ahead 984 | q8 gather 41/pass lts p50 2.92 p90 3.08 us sum 0.121 ms, follower p50 2.80 sum 0.124
tapes tape   271 DRAFTER    77 passes (+0 other len) x  271: wall 3.480 idle 0.166 ms chained 266 ahead 237
tapes main-all (gather tapes, wall < 2x MAIN): 75 passes, mean 1125 disp: wall 15.618 idle 0.530 ms, ahead 984, q8 gather lts sum 0.121 follower 0.124 ms
tapes drafter-all (merge tapes): 77 passes, mean 271 disp: wall 3.480 idle 0.166 ms, ahead 237
tapes == c8: 130 stamped passes in 4 tapes, 91.0 decode steps; all passes: wall 27.933 idle 0.933 ms a step
tapes tape  1314 MAIN       49 passes (+0 other len) x 1302: wall 42.881 idle 1.410 ms chained 1248 ahead 1125 | q8 gather 41/pass lts p50 3.04 p90 3.96 us sum 0.145 ms, follower p50 2.96 sum 0.152
tapes tape   266 DRAFTER    71 passes (+0 other len) x  266: wall 4.600 idle 0.175 ms chained 261 ahead 239
tapes main-all (gather tapes, wall < 2x MAIN): 52 passes, mean 1300 disp: wall 42.084 idle 1.378 ms, ahead 1124, q8 gather lts sum 0.145 follower 0.151 ms
tapes drafter-all (merge tapes): 78 passes, mean 266 disp: wall 4.532 idle 0.169 ms, ahead 240
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**A3** (base 855f2b6b, started 06:12:57 AM):
```
probe c1: agg_tps 160.2138464910625 decode_steps 76.0 tok_per_step 3.3684210526315788 ms_step 20.091477193330462 all_decoding_s [0.0708320140838623, 1.5977842807769775] gen 256
probe c8: agg_tps 448.9195950139548 decode_steps 97.0 tok_per_step 21.11340206185567 ms_step None all_decoding_s [0.2956674098968506, 3.638387680053711] gen 2048
greedy: 5b7a3975defae9d6/256 f55fe02071d85330/256 0075e702dfdf7353/103 ae637dc52a38fab7/64
tapes == c1: 152 stamped passes in 2 tapes, 76.0 decode steps; all passes: wall 18.950 idle 0.692 ms a step
tapes tape  1137 MAIN       75 passes (+0 other len) x 1125: wall 15.625 idle 0.529 ms chained 1071 ahead 984 | q8 gather 41/pass lts p50 2.92 p90 3.08 us sum 0.121 ms, follower p50 2.80 sum 0.123
tapes tape   271 DRAFTER    77 passes (+0 other len) x  271: wall 3.485 idle 0.167 ms chained 266 ahead 238
tapes main-all (gather tapes, wall < 2x MAIN): 75 passes, mean 1125 disp: wall 15.625 idle 0.529 ms, ahead 984, q8 gather lts sum 0.121 follower 0.123 ms
tapes drafter-all (merge tapes): 77 passes, mean 271 disp: wall 3.485 idle 0.167 ms, ahead 238
tapes == c8: 136 stamped passes in 4 tapes, 97.0 decode steps; all passes: wall 25.941 idle 0.816 ms a step
tapes tape  1314 MAIN       49 passes (+0 other len) x 1302: wall 42.820 idle 1.322 ms chained 1248 ahead 1129 | q8 gather 41/pass lts p50 3.04 p90 3.92 us sum 0.144 ms, follower p50 2.96 sum 0.152
tapes tape   266 DRAFTER    73 passes (+0 other len) x  266: wall 4.535 idle 0.163 ms chained 261 ahead 240
tapes main-all (gather tapes, wall < 2x MAIN): 52 passes, mean 1292 disp: wall 41.311 idle 1.269 ms, ahead 1122, q8 gather lts sum 0.143 follower 0.151 ms
tapes drafter-all (merge tapes): 84 passes, mean 267 disp: wall 4.382 idle 0.156 ms, ahead 241
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```
**B3** (head d47d75e1, started 06:14:01 AM):
```
probe c1: agg_tps 162.38542934505128 decode_steps 76.0 tok_per_step 3.3684210526315788 ms_step 19.812091400748805 all_decoding_s [0.07069015502929688, 1.576409101486206] gen 256
probe c8: agg_tps 457.31918263076807 decode_steps 92.0 tok_per_step 22.26086956521739 ms_step None all_decoding_s [0.2982168197631836, 3.4891116619110107] gen 2048
greedy: 5b7a3975defae9d6/256 f55fe02071d85330/256 0075e702dfdf7353/103 ae637dc52a38fab7/64
tapes == c1: 152 stamped passes in 2 tapes, 76.0 decode steps; all passes: wall 18.713 idle 0.453 ms a step
tapes tape  1137 MAIN       75 passes (+0 other len) x 1125: wall 15.383 idle 0.287 ms chained 1112 ahead 1065 | q8 gather 41/pass lts p50 0.00 p90 0.00 us sum 0.000 ms, follower p50 0.00 sum 0.000
tapes tape   271 DRAFTER    77 passes (+0 other len) x  271: wall 3.486 idle 0.168 ms chained 266 ahead 237
tapes main-all (gather tapes, wall < 2x MAIN): 75 passes, mean 1125 disp: wall 15.383 idle 0.287 ms, ahead 1065, q8 gather lts sum 0.000 follower 0.000 ms
tapes drafter-all (merge tapes): 77 passes, mean 271 disp: wall 3.486 idle 0.168 ms, ahead 237
tapes == c8: 125 stamped passes in 4 tapes, 92.0 decode steps; all passes: wall 23.177 idle 0.681 ms a step
tapes tape  1314 MAIN       42 passes (+0 other len) x 1302: wall 41.380 idle 1.150 ms chained 1289 ahead 1204 | q8 gather 41/pass lts p50 0.00 p90 0.00 us sum 0.001 ms, follower p50 0.00 sum 0.000
tapes tape   266 DRAFTER    71 passes (+0 other len) x  266: wall 4.581 idle 0.177 ms chained 261 ahead 239
tapes main-all (gather tapes, wall < 2x MAIN): 43 passes, mean 1301 disp: wall 41.074 idle 1.133 ms, ahead 1204, q8 gather lts sum 0.001 follower 0.000 ms
tapes drafter-all (merge tapes): 82 passes, mean 267 disp: wall 4.464 idle 0.170 ms, ahead 240
pre hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
post hip0 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8; hip2 aer cor=0 fatal=0 nonfatal=0 Gen5 x16/root x8;
```

### Greedy parity

nospec: 1 distinct greedy set across its 6 runs (3 base, 3 head). The set (sha256 / generated tokens):
```
d6da4fb33eed29de799b81279721e990b1cc5458d5dd780a5e824373a7435ba6 256
0699709c4be2911589a34d9f85274ca1d5686482a04ef3611ea125792b1a5eac 256
e7a23c5d9a2f3a45a8e9976590318c2e0670e5aa4494b268911817d23a0bce60 102
d21e722efd0c907f1db4277878f87ab142e57b3b43927779c37fea1d40c422ff 64
```
DFly2: 1 distinct greedy set across its 6 runs (3 base, 3 head). The set (sha256 / generated tokens):
```
5b7a3975defae9d648f25111f74365ade561b771c065a78df9defbf00abe3c53 256
f55fe02071d853304b742f5f49bb81ec34d9e090028fa292b46f35f2a6daa19b 256
0075e702dfdf735308b5bdac8e883c5e50945c54e54269a68161b9d97ceeeb01 103
ae637dc52a38fab74ffb874c11dcbf369836dcf520e2062156806290a9b7f490 64
```
The two configs give different sets from each other (different decode configurations); parity is base against head within a config.
