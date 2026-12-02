# scripts/

Harnesses that drive a running engine: bring a model up, measure it, and assert on what comes back
over the wire. They are versioned with the engine so measurements stay reproducible, and each
header records its method (why a window is sampled the way it is, which counter to trust), which is
hard to reconstruct from the number alone.

Scripts that start a server or a conversion run the build at `$BUILD`, by default `build/` in the
checkout the script is in, and default to containers under `$HOME/models/rad/` and checkpoints under
`$HOME/models/<org>/<name>`. A script that starts a server first stops any `radiance` already
running (`oracle.sh` only the one on its own port) and logs to `$HOME/<script>.log`. Most defaults
are environment overrides (`M=` for the container, `P=` for the port, and so on); each script's
header lists its own. A script that starts a server passes its settings as a flag list to
`radiance-flags BIN FLAGS...`, which writes them as the YAML file the server reads (with `rad-yaml`,
beside BIN) and runs `BIN --config FILE` in its place. Scripts that only attach to a live server
need `curl` and `jq`; `cardclock.py`, `agentreplay.py` and `stampgaps.py` need `python3`. Scripts find each other through `$(dirname "$0")`.

## Bringing a model up

| | |
|---|---|
| `hfget.sh` | Fetches a Hugging Face repo with `curl` and `jq`. Resumable, and skips the duplicate weight formats a repo often carries beside its safetensors. A server whose `model` is a repo id runs it. |
| `radiance-flags` | Translates CLI-style flags into a temporary YAML config via `rad-yaml` and executes `BIN --config FILE`. |

## Measuring

| | |
|---|---|
| `cstep2.sh` | Steady-state decode ms/step at each concurrency, against a live server. Waits until exactly C sequences are running before sampling and re-checks at the end, since a window with fewer than C at either edge measures no single concurrency. Model-agnostic (`P=` picks the port). |
| `dprofd.sh` | Per-op device timing (`profile-ops`) at depth and concurrency on a Hy4-flash container (`hy4-flash-iqr-v4-u3.rad`); starts its own server on :8129 and needs a ~16K-token prompt (`PROMPT=<file>`). The counters are cumulative and a run starts with prefill, so one dump mixes prefill and decode; difference two dumps taken after prefill has ended. |
| `agentreplay.py` | Several agent conversations at once against a live server, each growing turn by turn to `--context` tokens and handing tasks to subagents that share its system prompt while it waits (`--rewrite`: a client that replaces its last message every turn). Prints per kind of turn how much of the prompt the cache served and how many continuing turns prefilled their history again, and the prefix-cache counters across the run. The conversations follow `--seed` and carry a fresh nonce, so two servers (one flag apart, restarted between) are sent the same work and share nothing with an earlier run. Takes the key from `--api-key-file`, never the command line. |
| `ident.sh` | Run-to-run reproducibility at a fixed configuration: one hash per (temperature, question), to compare against another run of the same configuration. A speculative run need not match a non-speculative one byte for byte (the split-K count is chosen from M, so reduction orders differ and a near-tie can flip late in a long answer), but a divergence within the first sentence or two is a defect. |
| `cardclock.py` | What holds each card's clock under sustained load, and which card a tensor-parallel step waits for (the slowest rank ends the step). Reads every AMD card's `gpu_metrics` table ten times a second and counts a throttler bit only when the clock is lower while it is set (some firmware keeps a bit on at idle). Drives its own greedy load, or with `--watch` only samples a server under real traffic; `--compare` shows two saved runs side by side. Read-only on the cards. |
| `kv-resident-vs-stock.sh` | This build with `kv-resident: 32768` against the stock image without it, in interleaved ABBA rounds of one cold start a request; the mean paired delta with per-round values and a t interval (`ROUNDS` sets the resolution, ~2.0 % at 4). |
| `kv-union.sh` | How large a ring must be: the union of distinct blocks one `kv_resolve` launch selects at 64k/128k-token prompts, the ring climbed from the 32 768-token floor until no launch overflows. |
| `kv-parity.sh` | That a ring covering the group's context streams nothing and changes no output byte: a dense and a sparse prompt without the key and with `kv-resident: 4096` (the whole `max-model-len x max-num-seqs`), compared byte for byte, with `profile-ops` showing no `kv_resolve` issued. |
| `kv-multiturn-recall.py` | Whether planted facts survive twenty turns whose history outgrows the ring: the same transcript with streaming off and with `kv-resident: 32768` under `max-model-len: 65536`. |
| `kv-stage-parity-64k.sh` | The prefill stage: streaming off against `kv-resident: 32768` on a ~64k-token document, so every chunk past 32 768 tokens takes the one-layer stage; byte-identical output and the staged copies checked in layer order. |
| `statsdump.py` | Records `/stats` to a JSONL file, one row per poll (`--every`, default 1 s), so the dashboard's figures can be read back over time on a machine without a Prometheus scraper. A row is the engine's snapshot verbatim plus the poll's time `t` and the gap since the last good poll `dt_s`; nothing is derived. The file is appended to and rotated at `--max-mib` (default 256, five generations). A failed poll leaves no row; a run that wrote no row, or can no longer write its file, exits 1. The key is taken from `--api-key` or `RADIANCE_API_KEY`. |
| `stampgaps.py` | Reads the CSV that `RADIANCE_AQL_STAMP=N` writes (every dispatch of one recorded pass in N on card 0, start and end) and prints per kind of pass (told apart by tape length) the median wall, the busy time as the union over the queues, the idle share, the gap before an ordered start (p50, p90, sum) and the kernels by share of the dispatch time. |
| `oracle.sh` | Every op compared against libref on the operands the device kernel was handed, which rad-kbench cannot do: its operands are its own (dense, rank 2), while the engine's are arena slices and weights loaded from a file. Starts its own server on :8302. Read it for `MISMATCH` lines, and for `NOT CHECKED` lines naming rows whose weight layout has no published inverse and so cannot be compared. |
| `expert_stats_report.py` | Reads the file `--expert-stats` writes and prints, per routed layer, the share of selections taken by the top 5/10/20 % of experts, the Gini coefficient, the experts never selected, and decode against prefill: each one's top-20 % share, the share of decode selections landing on prefill's top-20 % experts, the Jaccard overlap and the total-variation distance. |
| `kbench-fixtures.sh` | Replays `data/kernels_hy4.rkb` via `rad-kbench` (wired to CTest `kbench_fixtures`). |

## Regression checks against a live server

These cover what `tests/chat_test.cpp` cannot: the server, the wire format, and a real model's output.

| | |
|---|---|
| `tierident.sh` | Whether a session that left VRAM comes back byte for byte, attention blocks and recurrent state both. The repeat from VRAM is the control: without it a differing hash proves nothing, since a cache hit could be tie-divergent. A run where nothing moved is a failure. Needs a server started with `--prefix-cache-mib 512`. |
| `tiercross.sh` | The same check with two sessions in flight, the only way to catch one being served the other's context or state. Compares each restore against that session's device-hit run rather than its cold one. |
