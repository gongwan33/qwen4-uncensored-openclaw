#!/usr/bin/env bash
# ==============================================================================
# Atomic Installer: Uncensored Qwen4-35B-A3B (Heretic v2) + llama.cpp + OpenClaw
# Target OS : Ubuntu 26.04 LTS (x86_64)
# Target GPU: NVIDIA RTX 4090 (24 GB VRAM, Ada Lovelace sm_89)
# ==============================================================================
set -euo pipefail
trap 'rc=$?; [[ $rc -ne 0 ]] && printf "\033[1;31m[ERROR]\033[0m Script failed at line %s (exit code %s)\n" "$LINENO" "$rc" >&2' ERR

# --- Configurable Defaults (override via env vars or CLI flags) ---------------
MODEL_DIR="${MODEL_DIR:-${HOME}/Documents/openclaw_shared_workspace/models}"
INSTALL_DIR="${INSTALL_DIR:-${HOME}/.local/share/qwen4-openclaw}"
BIN_DIR="${BIN_DIR:-${HOME}/.local/bin}"
OPENCLAW_CONFIG_DIR="${OPENCLAW_CONFIG_DIR:-${HOME}/.openclaw}"

HF_REPO="${HF_REPO:-OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF}"
MODEL_FILE_1="Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS-00001-of-00002.gguf"
MODEL_FILE_2="Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS-00002-of-00002.gguf"
MMPROJ_FILE="mmproj-Qwen4-35B-A3B-BF16.gguf"

INCLUDE_VISION="${INCLUDE_VISION:-true}"
LLAMA_HOST="${LLAMA_HOST:-127.0.0.1}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-98304}"
FORCE_REBUILD="${FORCE_REBUILD:-false}"
FORCE_DOWNLOAD="${FORCE_DOWNLOAD:-false}"

LOCK_FILE="/tmp/install_qwen4_openclaw.lock"

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --model-dir DIR       Directory to download GGUF model files (default: ${MODEL_DIR})
  --install-dir DIR     Directory for llama.cpp & Python venv (default: ${INSTALL_DIR})
  --bin-dir DIR         Directory for helper start scripts & symlinks (default: ${BIN_DIR})
  --port PORT           llama-server HTTP port (default: ${LLAMA_PORT})
  --ctx-size TOKENS     Context window size (default: ${CTX_SIZE})
  --no-vision           Skip downloading/loading mmproj vision weights
  --force-rebuild       Force rebuild of llama.cpp even if already built
  --force-download      Force re-verification/download of model files
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)      MODEL_DIR="$2"; shift 2 ;;
    --install-dir)    INSTALL_DIR="$2"; shift 2 ;;
    --bin-dir)        BIN_DIR="$2"; shift 2 ;;
    --port)           LLAMA_PORT="$2"; shift 2 ;;
    --ctx-size)       CTX_SIZE="$2"; shift 2 ;;
    --no-vision)      INCLUDE_VISION="false"; shift ;;
    --force-rebuild)  FORCE_REBUILD="true"; shift ;;
    --force-download) FORCE_DOWNLOAD="true"; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

# --- Single-instance lock for atomicity ---------------------------------------
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "ERROR: Another instance of this installer is already running (${LOCK_FILE})." >&2
  exit 1
fi

log()  { printf '\033[1;34m[INFO]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[WARN]\033[0m %s\n' "$*" >&2; }
err()  { printf '\033[1;31m[ERROR]\033[0m %s\n' "$*" >&2; exit 1; }

# Helper for atomic file writes (temp file in same dir + mv)
atomic_write() {
  local target="$1"
  local mode="${2:-0644}"
  local dir
  dir="$(dirname "${target}")"
  mkdir -p "${dir}"
  local tmp
  tmp="$(mktemp "${dir}/.tmp.XXXXXX")"
  cat > "${tmp}"
  chmod "${mode}" "${tmp}"
  mv -f "${tmp}" "${target}"
}

sudo_cmd() {
  if [[ "$(id -u)" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

# --- 1. Pre-flight Checks (Ubuntu 26.04 + NVIDIA RTX 4090) --------------------
log "Running pre-flight checks..."
if [[ -f /etc/os-release ]]; then
  # shellcheck disable=SC1091
  source /etc/os-release
  if [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "26.04" ]]; then
    warn "Detected ${PRETTY_NAME:-unknown OS}; this script is tuned for Ubuntu 26.04."
  fi
fi

command -v nvidia-smi >/dev/null 2>&1 || err "nvidia-smi not found. Install the NVIDIA driver for RTX 4090 first."
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i 0 || true)"
log "Detected GPU: ${GPU_INFO}"

mkdir -p "${MODEL_DIR}" "${INSTALL_DIR}" "${BIN_DIR}" "${OPENCLAW_CONFIG_DIR}"

# Ensure BIN_DIR is on PATH for this session
case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *) export PATH="${BIN_DIR}:${PATH}" ;;
esac

# --- 2. System Packages & CUDA Toolkit (Idempotent) ---------------------------
log "Ensuring system build dependencies are installed..."
APT_PACKAGES=(
  build-essential
  gcc-13
  g++-13
  cmake
  git
  curl
  ca-certificates
  gnupg
  libcurl4-openssl-dev
  pciutils
  ffmpeg
  python3
  python3-pip
  python3-venv
  jq
)

MISSING_PKGS=()
for pkg in "${APT_PACKAGES[@]}"; do
  if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
    MISSING_PKGS+=("${pkg}")
  fi
done

if [[ ! -x /usr/local/cuda/bin/nvcc && ! -x /usr/bin/nvcc ]]; then
  MISSING_PKGS+=(nvidia-cuda-toolkit)
fi

if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
  log "Installing missing apt packages: ${MISSING_PKGS[*]}"
  sudo_cmd apt-get update -qq
  sudo_cmd DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING_PKGS[@]}"
else
  log "All required apt packages are already installed."
fi

if [[ -x /usr/local/cuda/bin/nvcc ]]; then
  SYSTEM_NVCC="/usr/local/cuda/bin/nvcc"
  CUDA_ROOT="/usr/local/cuda"
elif [[ -x /usr/bin/nvcc ]]; then
  SYSTEM_NVCC="/usr/bin/nvcc"
  CUDA_ROOT="/usr"
else
  err "System nvcc not found at /usr/local/cuda/bin/nvcc or /usr/bin/nvcc."
fi
log "Using system CUDA compiler: ${SYSTEM_NVCC} ($("${SYSTEM_NVCC}" --version | tail -n1))"

# --- 3. Node.js 24 LTS+ for OpenClaw (Idempotent) -----------------------------
install_node_if_needed() {
  local need_node="false"
  if ! command -v node >/dev/null 2>&1; then
    need_node="true"
  else
    local node_major
    node_major="$(node -v | sed -E 's/^v([0-9]+).*/\1/')"
    if [[ "${node_major}" -lt 24 ]]; then
      need_node="true"
    fi
  fi

  if [[ "${need_node}" == "true" ]]; then
    log "Installing Node.js 24 LTS (required by OpenClaw)..."
    curl -fsSL https://deb.nodesource.com/setup_24.x | sudo_cmd bash -
    sudo_cmd DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nodejs
  else
    log "Node.js $(node -v) already satisfies OpenClaw requirements."
  fi
}
install_node_if_needed

# --- 4. Build llama.cpp with CUDA (sm_89) Atomically --------------------------
LLAMA_SRC="${INSTALL_DIR}/llama.cpp"
LLAMA_STAMP="${LLAMA_SRC}/.built_commit"

log "Syncing llama.cpp source..."
if [[ ! -d "${LLAMA_SRC}/.git" ]]; then
  rm -rf "${LLAMA_SRC}.tmp"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_SRC}.tmp"
  mv "${LLAMA_SRC}.tmp" "${LLAMA_SRC}"
else
  git -C "${LLAMA_SRC}" fetch --depth 1 origin master
  git -C "${LLAMA_SRC}" reset --hard origin/master
fi

CURRENT_COMMIT="$(git -C "${LLAMA_SRC}" rev-parse HEAD)"
BUILT_COMMIT=""
[[ -f "${LLAMA_STAMP}" ]] && BUILT_COMMIT="$(cat "${LLAMA_STAMP}")"

if [[ "${FORCE_REBUILD}" == "true" || "${CURRENT_COMMIT}" != "${BUILT_COMMIT}" || ! -x "${LLAMA_SRC}/build/bin/llama-server" ]]; then
  log "Building llama.cpp (commit ${CURRENT_COMMIT:0:8}) with CUDA sm_89..."
  rm -rf "${LLAMA_SRC}/build"
  CLEAN_PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  [[ -d /usr/local/cuda/bin ]] && CLEAN_PATH="/usr/local/cuda/bin:${CLEAN_PATH}"
  env -u CC -u CXX -u CFLAGS -u CXXFLAGS -u LDFLAGS -u CUDA_HOME PATH="${CLEAN_PATH}" \
    cmake -S "${LLAMA_SRC}" -B "${LLAMA_SRC}/build" \
      -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
      -DCMAKE_CUDA_COMPILER="${SYSTEM_NVCC}" \
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
      -DCUDAToolkit_ROOT="${CUDA_ROOT}" \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DCMAKE_BUILD_TYPE=Release
  env -u CC -u CXX -u CFLAGS -u CXXFLAGS -u LDFLAGS -u CUDA_HOME PATH="${CLEAN_PATH}" \
    cmake --build "${LLAMA_SRC}/build" --config Release -j"$(nproc)" \
      --target llama-cli llama-server llama-mtmd-cli
  printf '%s\n' "${CURRENT_COMMIT}" | atomic_write "${LLAMA_STAMP}" 0644
else
  log "llama.cpp is already built at commit ${CURRENT_COMMIT:0:8}; skipping rebuild."
fi

ln -sf "${LLAMA_SRC}/build/bin/llama-server" "${BIN_DIR}/llama-server"
ln -sf "${LLAMA_SRC}/build/bin/llama-cli" "${BIN_DIR}/llama-cli"
ln -sf "${LLAMA_SRC}/build/bin/llama-mtmd-cli" "${BIN_DIR}/llama-mtmd-cli"

# --- 5. Download Uncensored Qwen4-35B-A3B into MODEL_DIR (Atomic) -------------
HF_VENV="${INSTALL_DIR}/hf-venv"
HF_VENV_STAMP="${HF_VENV}/.hf_venv_ready"
if [[ ! -f "${HF_VENV_STAMP}" || ! -x "${HF_VENV}/bin/hf" ]]; then
  log "Creating isolated Python venv for Hugging Face CLI..."
  rm -rf "${HF_VENV}" "${HF_VENV}.tmp"
  /usr/bin/python3 -m venv "${HF_VENV}"
  "${HF_VENV}/bin/pip" install --quiet --upgrade pip huggingface_hub
  date -u +"%Y-%m-%dT%H:%M:%SZ" | atomic_write "${HF_VENV_STAMP}" 0644
fi

DOWNLOAD_STAMP="${MODEL_DIR}/.download_complete_v2_iq4xs"
NEED_DOWNLOAD="false"
if [[ "${FORCE_DOWNLOAD}" == "true" || ! -f "${DOWNLOAD_STAMP}" ]]; then
  NEED_DOWNLOAD="true"
elif [[ ! -s "${MODEL_DIR}/${MODEL_FILE_1}" || ! -s "${MODEL_DIR}/${MODEL_FILE_2}" ]]; then
  NEED_DOWNLOAD="true"
elif [[ "${INCLUDE_VISION}" == "true" && ! -s "${MODEL_DIR}/${MMPROJ_FILE}" ]]; then
  NEED_DOWNLOAD="true"
fi

if [[ "${NEED_DOWNLOAD}" == "true" ]]; then
  if [[ ! -w "${MODEL_DIR}" ]] || [[ -e "${MODEL_DIR}/.cache" && ! -w "${MODEL_DIR}/.cache" ]] || [[ -n "$(find "${MODEL_DIR}" -maxdepth 3 ! -writable 2>/dev/null | head -n1)" ]]; then
    log "Fixing ownership on ${MODEL_DIR} for user $(id -un)..."
    sudo_cmd chown -R "$(id -u):$(id -g)" "${MODEL_DIR}"
  fi
  log "Downloading ${HF_REPO} (UD-IQ4_XS) into ${MODEL_DIR}..."
  INCLUDE_ARGS=("--include" "${MODEL_FILE_1}" "--include" "${MODEL_FILE_2}")
  if [[ "${INCLUDE_VISION}" == "true" ]]; then
    INCLUDE_ARGS+=("--include" "${MMPROJ_FILE}")
  fi
  "${HF_VENV}/bin/hf" download "${HF_REPO}" \
    "${INCLUDE_ARGS[@]}" \
    --local-dir "${MODEL_DIR}"
  date -u +"%Y-%m-%dT%H:%M:%SZ" | atomic_write "${DOWNLOAD_STAMP}" 0644
else
  log "Model files already present and verified in ${MODEL_DIR}."
fi

# --- 6. Install OpenClaw CLI (Idempotent) -------------------------------------
log "Installing/updating OpenClaw CLI..."
if command -v openclaw >/dev/null 2>&1; then
  log "OpenClaw already installed: $(openclaw --version || true). Ensuring latest..."
fi
sudo_cmd npm install -g openclaw@latest

# --- 7. Generate/Load Gateway Token & Configure OpenClaw (Atomic Merge) -------
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOKEN_FILE="${SCRIPT_DIR}/openclaw_gateway_token.txt"

if [[ -s "${TOKEN_FILE}" ]]; then
  GATEWAY_TOKEN="$(tr -d '[:space:]' < "${TOKEN_FILE}")"
  log "Reusing existing OpenClaw Gateway token from ${TOKEN_FILE}."
else
  log "Generating random OpenClaw Gateway token at ${TOKEN_FILE}..."
  if command -v openssl >/dev/null 2>&1; then
    GATEWAY_TOKEN="$(openssl rand -hex 32)"
  else
    GATEWAY_TOKEN="$(/usr/bin/python3 -c 'import secrets; print(secrets.token_hex(32))')"
  fi
  printf '%s
' "${GATEWAY_TOKEN}" | atomic_write "${TOKEN_FILE}" 0600
fi

log "Configuring ${OPENCLAW_CONFIG_DIR}/openclaw.json..."
OPENCLAW_CFG="${OPENCLAW_CONFIG_DIR}/openclaw.json"

python3 - "${OPENCLAW_CFG}" "${LLAMA_HOST}" "${LLAMA_PORT}" "${CTX_SIZE}" "${INCLUDE_VISION}" "${GATEWAY_TOKEN}" <<'PYEOF'
import json
import os
import sys
import tempfile

cfg_path, host, port, ctx_size, include_vision, gateway_token = sys.argv[1:7]
ctx_size = int(ctx_size)
input_modalities = ["text", "image"] if include_vision.lower() == "true" else ["text"]

data = {}
if os.path.exists(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            data = {}

agents = data.setdefault("agents", {})
defaults = agents.setdefault("defaults", {})
model_cfg = defaults.setdefault("model", {})
model_cfg["primary"] = "local/qwen4-35b-a3b-uncensored"

models_section = data.setdefault("models", {})
models_section["mode"] = "merge"
providers = models_section.setdefault("providers", {})
providers["local"] = {
    "baseUrl": f"http://{host}:{port}/v1",
    "apiKey": "local",
    "api": "openai-completions",
    "timeoutSeconds": 600,
    "models": [
        {
            "id": "qwen4-35b-a3b-uncensored",
            "name": "Qwen4 35B-A3B Uncensored (Heretic v2 UD-IQ4_XS)",
            "reasoning": True,
            "input": input_modalities,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": ctx_size,
            "maxTokens": 16384,
            "compat": {
                "supportedReasoningEfforts": ["low", "high", "xhigh"],
                "reasoningEffortMap": {"medium": "high"},
            },
        }
    ],
}

gateway = data.setdefault("gateway", {})
gateway.setdefault("mode", "local")
gateway.setdefault("port", 18789)
gateway.setdefault("bind", "loopback")
auth = gateway.setdefault("auth", {})
auth["mode"] = "token"
auth["token"] = gateway_token

os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
os.chmod(os.path.dirname(cfg_path), 0o700)
fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(cfg_path), prefix=".openclaw.json.")
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
os.chmod(tmp_path, 0o600)
os.replace(tmp_path, cfg_path)
PYEOF

# --- 8. Generate Manual Start Scripts (Atomic) --------------------------------
log "Writing manual start scripts to ${BIN_DIR}..."

VISION_FLAG=""
if [[ "${INCLUDE_VISION}" == "true" ]]; then
  VISION_FLAG="--mmproj \"${MODEL_DIR}/${MMPROJ_FILE}\" --image-min-tokens 1024 --no-mmproj-offload"
fi

atomic_write "${BIN_DIR}/start-qwen4-server.sh" 0755 <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin:\${PATH}"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu"
[[ -d /usr/local/cuda/lib64 ]] && export LD_LIBRARY_PATH="/usr/local/cuda/lib64:\${LD_LIBRARY_PATH}"
exec "${BIN_DIR}/llama-server" \\
  --model "${MODEL_DIR}/${MODEL_FILE_1}" \\
  ${VISION_FLAG} \\
  --alias "qwen4-35b-a3b-uncensored" \\
  --host "${LLAMA_HOST}" \\
  --port "${LLAMA_PORT}" \\
  --ctx-size "${CTX_SIZE}" \
  --parallel 1 \\
  -ngl 99 \\
  --load-mode mmap \\
  --lazy-mode on \\
  -ot per_layer_token_embd=CPU \\
  --cache-type-k q8_0 \\
  --cache-type-v q8_0 \\
  -fa on \\
  --spec-type draft-mtp \\
  --spec-draft-n-max 2 \\
  --temp 1.0 \\
  --top-p 0.95 \\
  --top-k 20 \\
  --min-p 0.0
EOF

atomic_write "${BIN_DIR}/start-openclaw.sh" 0755 <<EOF
#!/usr/bin/env bash
set -euo pipefail
echo "Checking llama-server at http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models ..."
if ! curl -fsS "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" >/dev/null 2>&1; then
  echo "llama-server is not responding yet. Start it first with: ${BIN_DIR}/start-qwen4-server.sh" >&2
  exit 1
fi
exec openclaw gateway
EOF

atomic_write "${BIN_DIR}/start-qwen4-openclaw.sh" 0755 <<EOF
#!/usr/bin/env bash
set -euo pipefail

"${BIN_DIR}/start-qwen4-server.sh" &
SERVER_PID=\$!

cleanup() {
  if kill -0 "\${SERVER_PID}" 2>/dev/null; then
    kill "\${SERVER_PID}" 2>/dev/null || true
    wait "\${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Waiting for llama-server on http://${LLAMA_HOST}:${LLAMA_PORT}..."
for _ in \$(seq 1 120); do
  if curl -fsS "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

curl -fsS "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" >/dev/null 2>&1 || {
  echo "ERROR: llama-server failed to become ready in time." >&2
  exit 1
}

echo "Starting OpenClaw Gateway..."
openclaw gateway
EOF

log "Installation complete!"
cat <<EOF

Summary:
  Model folder : ${MODEL_DIR}
  llama.cpp    : ${LLAMA_SRC} (CUDA sm_89)
  OpenClaw cfg : ${OPENCLAW_CFG}
  Gateway token: ${TOKEN_FILE}

Next steps:
  1. Ensure ${BIN_DIR} is in your PATH:
       export PATH="${BIN_DIR}:\$PATH"
  2. Start both llama-server and OpenClaw Gateway together:
       start-qwen4-openclaw.sh
     (Or run them in separate terminals: start-qwen4-server.sh, then start-openclaw.sh)
  3. Verify OpenClaw can reach the model:
       openclaw infer model run --gateway --model local/qwen4-35b-a3b-uncensored --prompt "Reply with exactly: pong"
EOF