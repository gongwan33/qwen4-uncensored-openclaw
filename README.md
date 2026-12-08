# Qwen4-35B-A3B + llama.cpp + OpenClaw Installer

Atomic installer for a fully local AI stack: **Qwen4-35B-A3B (Heretic v2, UD-IQ4_XS)** served by **llama.cpp** with CUDA, wired into **OpenClaw** as the default model provider.

## Target Environment

| Component | Requirement |
|---|---|
| OS | Ubuntu 26.04 LTS (x86_64) |
| GPU | NVIDIA RTX 4090 (24 GB VRAM, Ada Lovelace sm_89) |
| Driver | NVIDIA driver with CUDA support (tested with 580.x / CUDA 13.0) |

## What the Script Does

1. **Pre-flight checks** — verifies OS, NVIDIA driver, and GPU.
2. **System packages** — installs build tools, CUDA toolkit, Node.js 24, and dependencies (idempotent).
3. **Builds llama.cpp** from source with CUDA `sm_89`, Release build (skips rebuild if already built at the same commit).
4. **Downloads the model** from Hugging Face (`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF`) into `~/Documents/openclaw_shared_workspace/models` — ~31 GB total (20 GB + 11 GB shards + 861 MB vision projector).
5. **Installs OpenClaw** globally via npm.
6. **Generates a gateway token** (`openssl rand -hex 32`) and merges OpenClaw config atomically — sets `local/qwen4-35b-a3b-uncensored` as the primary model.
7. **Writes start scripts** to `~/.local/bin`.

## Usage

```bash
chmod +x install_qwen4_openclaw.bash
./install_qwen4_openclaw.bash
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--model-dir DIR` | `~/Documents/openclaw_shared_workspace/models` | Where GGUF files are downloaded |
| `--install-dir DIR` | `~/.local/share/qwen4-openclaw` | llama.cpp source + build + venv |
| `--bin-dir DIR` | `~/.local/bin` | Helper scripts and symlinks |
| `--port PORT` | `8080` | llama-server HTTP port |
| `--ctx-size TOKENS` | `65536` | Context window size |
| `--no-vision` | — | Skip vision (mmproj) weights |
| `--force-rebuild` | — | Force rebuild of llama.cpp |
| `--force-download` | — | Force re-verification/download of model files |

### Environment Variable Overrides

All defaults can also be set via env vars: `MODEL_DIR`, `INSTALL_DIR`, `BIN_DIR`, `OPENCLAW_CONFIG_DIR`, `HF_REPO`, `INCLUDE_VISION`, `LLAMA_HOST`, `LLAMA_PORT`, `CTX_SIZE`, `FORCE_REBUILD`, `FORCE_DOWNLOAD`.

## After Installation

Make sure `~/.local/bin` is in your PATH, then:

```bash
# Start both together (recommended):
start-qwen4-openclaw.sh

# Or separately:
start-qwen4-server.sh   # terminal 1 — llama-server
start-openclaw.sh       # terminal 2 — OpenClaw Gateway
```

Verify the model is reachable:

```bash
openclaw infer model run --gateway --model local/qwen4-35b-a3b-uncensored --prompt "Reply with exactly: pong"
```

## llama-server Configuration Highlights

- `-ngl 99` — all layers offloaded to GPU
- `--ctx-size 65536` — 64k context
- `--cache-type-k/v q8_0` — quantized KV cache to save VRAM
- `-fa on` — flash attention
- `--spec-type draft-mtp --spec-draft-n-max 2` — MTP speculative decoding
- Token embeddings pinned to CPU (`-ot per_layer_token_embd=CPU`) — deliberate, frees VRAM

## Files

| File | Purpose |
|---|---|
| `install_qwen4_openclaw.bash` | The installer (this repo) |
| `openclaw_gateway_token.txt` | Generated at runtime — **gitignored**, never commit |
| `start-qwen4-server.sh` | Generated in `~/.local/bin` — starts llama-server |
| `start-openclaw.sh` | Generated in `~/.local/bin` — starts OpenClaw Gateway |
| `start-qwen4-openclaw.sh` | Generated in `~/.local/bin` — starts both together |

## Notes

- The installer is idempotent: safe to re-run; it skips completed steps via stamp files.
- A lock file (`/tmp/install_qwen4_openclaw.lock`) prevents concurrent runs.
- Model download is resumable via the Hugging Face CLI cache.
