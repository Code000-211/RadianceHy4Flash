<p align="center">
  <img src="dashboard/logo/radiance-wordmark.svg" alt="radiance" height="44">
</p>

<h1 align="center">RadianceHy4Flash</h1>

<p align="center">
  RDNA4 (<code>gfx1201</code>) C++/HIP inference server specialized for <strong>Tencent Hy4-flash (220B MoE)</strong> —<br>
  with IQR-v4 &amp; EXL3-V3 quantization, DFly2 speculative decoding, CAST v3 steering, Vision, and Native Shared-KV Test-Time Compute.
</p>

---

## Overview

**RadianceHy4Flash** is a focused fork of [radiance](https://codeberg.org/StillDeadcode/radiance) built and tuned for **2× and 4× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM each)**. Everything unrelated to Hy4-flash and RDNA4 is stripped out, while adding native EXL3-V3 MoE kernels, CAST v3 control vectors, Zero-KV `</think>`-exit, and in-process Shared-KV Test-Time Compute (TTC).

<p align="center">
  <img src="docs/assets/hy4-architecture.svg" alt="RadianceHy4Flash RDNA4 Architecture" width="100%">
</p>

### Core Capabilities

| Component | Details |
|---|---|
| **Architecture (`hyv4flash`)** | 30 sliding-window + 12 sparse top-k QSA MLA layers, iHC hyper-connections, 512-expert latent MoE (top-16 + shared), 60 GiB Engram n-gram tables |
| **Quantization** | **IQR-v4 (`u3`)** trellis experts (`keptn/hy4-flash-iqr-v4`) and **EXL3-V3 (`exl3i`)** with W2 whole-unit DMA ring (`93%+` landing rate) |
| **Speculative Decoding** | **DFly2** block-drafter (`depth=5`), coupled proposals, traversal verify, load-aware adaptive depth, global + session suffix cache |
| **Test-Time Compute (TTC)** | Native C++ **Shared-KV TTC** (1× prompt prefill, `N` parallel branches, CAST-route gating, elastic admission, math majority + early cancel, internal judge) |
| **Control Vectors (CAST v3)** | Geometry-preserving per-expert steering, rollback-exact PID token gates, OOD router abstention, Zero-KV `</think>`-exit |
| **Multimodal & UI** | 27-layer ViT Vision Encoder (M-RoPE, auto-detected `/opt/ffmpeg` media decoding) + built-in Web Dashboard (`/` and `/dashboard`) |

---

## Benchmarks (2× Radeon AI PRO R9700, TP2, 210 W cap)

Measured on 2× R9700 (`gfx1201`, 210 W power cap, `kv-cache-dtype: i8`, `max-model-len: 262144`, `T = 0.9`, DFly2 enabled):

| Model Container | Size | Startup | 1 Client (`c1`) | 4 Clients (`c4`) | 8 Clients (`c8`) |
|---|---:|---:|---:|---:|---:|
| **`hy4-flash-iqr-v4-u3.rad`** | 129 GiB | ~86 s | **116–125 tok/s** | **255–280 tok/s** | **405 tok/s** |
| **`hy4-flash-exl3-v3-m350.rad`** | 130 GiB | ~86 s | **84–95 tok/s** | **203 tok/s** | **239 tok/s** |

> With `ngram-placement: ram=/dev/shm/radiance-ngram` on a `huge=always` tmpfs, warm restarts reuse the pinned 60 GiB Engram file directly (~22 s to `/health`).

---

## Quick Start (2× R9700, TP2)

### 1. Mount a huge-page tmpfs for Engram (recommended)

```sh
sudo mkdir -p /dev/shm/radiance-ngram
sudo mount -t tmpfs -o size=70G,huge=always tmpfs /dev/shm/radiance-ngram
```

*(In Docker, mount on the host and bind-mount `-v /dev/shm/radiance-ngram:/dev/shm/radiance-ngram`.)*

### 2. Server configuration (`hy4-tp2.yaml`)

```yaml
server:
  host: 127.0.0.1
  port: 8033
  kernels: libr4d_hy4flash,libavx,spechub     # add exl3i for EXL3-V3 containers

memory:
  gpu-headroom-mib: 128

models:
  hy4-flash:
    model: /srv/models/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad
    tp: 2
    placement: expert_tiered                  # cold experts stay in pinned host RAM (W2 DMA)
    host-pool-mib: 39000
    ngram-placement: ram=/dev/shm/radiance-ngram
    kv-cache-dtype: i8                        # halves KV VRAM (~262K ctx on 2× 32 GiB)
    max-model-len: 262144
    max-num-batched-tokens: 2048
    checkpoint-interval: 1984
    max-num-seqs: 8
    # mm-max-patches: 0                       # uncomment to disable the Vision encoder
    prefix-resume: nearest
    prefix-cache-mib: 16384
    # prefix-cache-dir: /var/lib/radiance/prefix  # optional: persist prefix cache across restarts
    busy-prefill-chunk: auto
    checkpoint-slots: 128
    num-speculative-tokens: 5
    draft-window: fixed
    draft-coupling: on
    draft-verify: traversal
    draft-depth: adaptive
    draft-depth-load: on
    draft-depth-load-from: 1
    draft-suffix: on
```

### 3. Start the server

```sh
RADIANCE_HOME=build/radiance_home radiance --config hy4-tp2.yaml
```

The OpenAI-compatible API listens on `http://127.0.0.1:8033/v1` and the built-in Web Dashboard on `http://127.0.0.1:8033/`.

---

## Native Shared-KV Test-Time Compute (TTC)

TTC runs **100% natively in C++** inside the inference server (strictly opt-in; disabled by default). Instead of prefilling a prompt `N` times through an external proxy, the prompt is prefilled **once** and its KV cache pages are shared across all parallel decode branches.

<p align="center">
  <img src="docs/assets/ttc-pipeline.svg" alt="Native Shared-KV Test-Time Compute Pipeline" width="100%">
</p>

### Configuration (CAST-gated TTC)

Add under `models.<name>:` alongside your CAST control vector:

```yaml
    control-vector: /srv/models/cast-v3.gguf
    ttc-default-mode: auto
    ttc-max-n: 3
    max-ttc-seqs: 16
    ttc-elastic: true
    ttc-early-cancel: true
    ttc-cast-routes: deep_reasoning,ml_research_ideation,code_tech
```

| YAML Key / CLI Flag | Default | Description |
|---|---|---|
| `ttc-default-mode` | `off` | `off` \| `auto` \| `math` \| `general` \| `refine` (`refine` synthesizes one corrected answer from all `N` drafts instead of picking one) |
| `ttc-max-n` | `1` | Parallel branch ceiling (`1..16`) |
| `max-ttc-seqs` | `0` (auto: `2 × max-num-seqs`) | Lightweight decode-slot ceiling for TTC branches, decoupled from `max-num-seqs` KV reservation |
| `ttc-elastic` | `true` | Dynamically clamps `N` under live load (`<30%` free KV → `N ≤ 2`, `<15%` → `N = 1`) |
| `ttc-early-cancel` | `true` | Immediately cancels running sibling branches once a strict math majority (`≥ N/2 + 1`) forms |
| `ttc-cast-routes` | *(empty = all)* | Comma-separated CAST route names that trigger parallel branching; non-matching prompts stay `N = 1` |
| `ttc-effort-n` | *(unset)* | Optional per-`reasoning_effort` override map (e.g. `low=1,medium=2,high=4,xhigh=8`) |

**Per-request overrides:** Pass `"ttc": {"mode": "math", "n": 4, "elastic": true, "early_cancel": true}` in the `/v1/chat/completions` JSON body or `X-TTC-N`, `X-TTC-Mode`, `X-TTC-Elastic`, `X-TTC-Early-Cancel` HTTP headers. Precedence: **JSON body > HTTP headers > server defaults**. Requests with `tools` work natively with TTC (if branches emit tool calls under `refine`, the judge picks the best branch verbatim to preserve tool-call syntax).

---

## CAST v3 Control Vectors & Zero-KV `</think>`-Exit

Load a CAST v3 package via `control-vector: /path/to/cast.gguf` (paired with `cast.json`):

- **Geometry-preserving steering:** Per-expert `norm_preserving` and `clamped_norm_preserving` residual steering, low-rank whitened OOD router abstention, and rollback-exact Leaky-PID token gates.
- **Zero-KV `</think>`-exit:** Configured directly inside `cast.json` under `"cast"."think_exit"` (and optional `"think_exit_by_effort"` for `low` / `medium` / `high` / `xhigh`). Applies a commit-only sampler logit boost to `</think>` once the thinking budget is reached — zero extra KV traffic, zero overhead when disabled:

```json
"cast": {
  "think_exit": {
    "enabled": true,
    "min_think_tokens": 64,
    "max_think_tokens": 2048,
    "reserve_output_tokens": 256,
    "ramp_tokens": 256,
    "bias_start": 1.0,
    "bias_max": 8.0
  }
}
```

---

## 4× R9700 (TP4) & Prefill Pipelining

At TP4, all four cards split the experts and weights so more experts remain VRAM-resident. For long prompts, enable two-piece prefill pipelining (`RADIANCE_HY4_PIPE=1` overlaps each piece's all-reduce/junction on lane 1 with the other piece's MoE GEMMs; `RADIANCE_HY4_PIPE_ATTN=1` extends the overlap to attention):

```yaml
models:
  hy4-flash:
    model: /srv/models/hy4-flash-iqr-v4/hy4-flash-iqr-v4.rad
    tp: 4
    num-speculative-tokens: 5
    prefill-span: 2
    max-num-batched-tokens: 8192
    checkpoint-interval: 4096
```

```sh
RADIANCE_HY4_PIPE=1 RADIANCE_HY4_PIPE_ATTN=1 radiance --config hy4-tp4.yaml
```

---

## Build from Source & Docker

### Bare Metal (Linux + ROCm + CMake 3.21+ + Ninja)

```sh
git clone https://github.com/Code000-211/RadianceHy4Flash.git
cd RadianceHy4Flash
./build.sh
```

- `/opt/ffmpeg/lib/pkgconfig` (if present) is auto-detected by CMake with embedded `RPATH` so Vision/media decoding works out of the box.
- Set `RADIANCE_HOME=build/radiance_home` when running directly from a build directory.

### Docker (BuildKit)

```sh
docker/build.sh -t gfx1201 -E '^device_test$'
```

---

## Further Documentation

- [`docs/GUIDE.md`](docs/GUIDE.md) — full server option reference and deployment guide
- [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) — Hy4-flash architecture internals
- [`docs/TP4.md`](docs/TP4.md) — TP4 measurements and tuning notes
- [`docs/OPS.md`](docs/OPS.md) — kernel op schemas (including CAST v3 ops)

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective licenses.
