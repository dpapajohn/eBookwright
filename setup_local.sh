#!/usr/bin/env bash
# =============================================================================
# eBookwright — Idempotent Local Linux Setup Script
# =============================================================================
# Safely sets up everything needed to run eBookwright 100% locally on Linux.
# Auto-detects GPU (>=6 GB VRAM) vs. CPU-only (16 GB RAM) hardware and selects
# appropriate models automatically. Safe to re-run anytime.
#
# Usage:
#   ./setup_local.sh                    # Auto-detect GPU vs CPU + core models
#   ./setup_local.sh --profile cpu      # Force 16 GB RAM CPU-only profile (glm-ocr + llama3.2)
#   ./setup_local.sh --profile gpu      # Force full GPU profile (glm-ocr + llama3.1 + qwen3-vl:8b)
#   ./setup_local.sh --with-ai-cover    # Also install sd-cli + FLUX.2-Klein-4B (Q8_0 on GPU, Q4_0 on CPU)
#   ./setup_local.sh --no-qwen          # Skip optional qwen3-vl:8b (~6.2 GB)
#   ./setup_local.sh --system-python    # Use existing python3 instead of creating .venv/
#   ./setup_local.sh --run-tests        # Run offline unit tests at the end
#   ./setup_local.sh --help             # Show help
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
SD_DIR="$HOME/.local/share/ebookwright/sd-cpp"
MODELS_DIR="$HOME/.local/share/ebookwright/models"

SD_VULKAN_URL="https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1226-8dfbec8/sd-master-8dfbec8-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"
SD_CPU_URL="https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1226-8dfbec8/sd-master-8dfbec8-bin-Linux-Ubuntu-24.04-x86_64.zip"
FLUX2_VAE_URL="https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors"
QWEN3_4B_URL="https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
FLUX2_KLEIN_Q8_URL="https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf"
FLUX2_KLEIN_Q4_URL="https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_0.gguf"

PROFILE="auto"
WITH_AI_COVER=0
INSTALL_QWEN=1
USE_VENV=1
RUN_TESTS=0

usage() {
  cat <<EOF
Usage: ./setup_local.sh [options]

Idempotent Linux setup for eBookwright (safe to re-run on an existing machine
or run from scratch on a fresh Linux computer).

Options:
  --profile MODE    Hardware profile: auto (default), gpu, or cpu (16 GB RAM CPU-only).
  --with-ai-cover   Also install stable-diffusion.cpp (sd-cli) and FLUX.2-Klein-4B
                    weights (Q8_0 Vulkan on gpu; lighter Q4_0 CPU binary on cpu).
  --no-qwen         Skip pulling optional qwen3-vl:8b (~6.2 GB); eBookwright will
                    use its built-in offline cover heuristic instead.
  --system-python   Skip creating .venv/ and verify/install into user site-packages.
  --run-tests       Run the offline unit tests after setup completes.
  -h, --help        Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)             PROFILE="${2:-}"; shift 2 ;;
    --with-ai-cover|--all) WITH_AI_COVER=1; shift ;;
    --no-qwen)             INSTALL_QWEN=0; shift ;;
    --system-python)       USE_VENV=0; shift ;;
    --run-tests)           RUN_TESTS=1; shift ;;
    -h|--help)             usage; exit 0 ;;
    *)                     echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ "$PROFILE" != "auto" && "$PROFILE" != "gpu" && "$PROFILE" != "cpu" ]]; then
  echo "Error: --profile must be 'auto', 'gpu', or 'cpu' (got '$PROFILE')" >&2
  exit 1
fi

log()  { printf "\n==> %s\n" "$*"; }
ok()   { printf "  [ok] %s\n" "$*"; }
info() { printf "  [..] %s\n" "$*"; }
warn() { printf "  [!!] %s\n" "$*" >&2; }

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    warn "Required command '$1' not found. Please install it with your package manager (e.g., sudo apt install $1)."
    exit 1
  fi
}

# -----------------------------------------------------------------------------
# 1. Basic system checks & hardware auto-detection
# -----------------------------------------------------------------------------
log "1/5 Checking Linux tools, Python 3.9+, and hardware profile"
require_cmd python3
require_cmd curl
if [[ "$WITH_AI_COVER" -eq 1 ]]; then
  require_cmd unzip
fi

python3 -c 'import sys; assert sys.version_info >= (3, 9), f"Python 3.9+ required, found {sys.version}"'
ok "Python $(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))') detected"

detect_profile() {
  # Check NVIDIA >= 6 GB VRAM
  if command -v nvidia-smi >/dev/null 2>&1; then
    local vram_mb
    vram_mb="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ')"
    if [[ -n "$vram_mb" && "$vram_mb" -ge 5800 ]]; then
      echo "gpu"; return
    fi
  fi
  # Check Linux AMD/discrete GPU sysfs VRAM >= 6 GB
  for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    if [[ -r "$f" ]]; then
      local bytes
      bytes="$(cat "$f" 2>/dev/null || echo 0)"
      if [[ "$bytes" -ge 5900000000 ]]; then
        echo "gpu"; return
      fi
    fi
  done
  # Check discrete Vulkan GPU
  if command -v vulkaninfo >/dev/null 2>&1; then
    if vulkaninfo --summary 2>/dev/null | grep -q "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"; then
      echo "gpu"; return
    fi
  fi
  echo "cpu"
}

if [[ "$PROFILE" == "auto" ]]; then
  ACTIVE_PROFILE="$(detect_profile)"
  ok "Auto-detected hardware profile: ${ACTIVE_PROFILE^^}"
else
  ACTIVE_PROFILE="$PROFILE"
  ok "Using explicit hardware profile: ${ACTIVE_PROFILE^^}"
fi

if [[ "$ACTIVE_PROFILE" == "cpu" ]]; then
  INSTALL_QWEN=0
  info "CPU-only profile (16 GB RAM friendly): using glm-ocr + llama3.2 + offline cover heuristic"
fi

# -----------------------------------------------------------------------------
# 2. Python environment & dependencies (Pillow, NumPy, OpenCV)
# -----------------------------------------------------------------------------
log "2/5 Setting up Python dependencies"
if [[ "$USE_VENV" -eq 1 ]]; then
  if [[ ! -x "$VENV_DIR/bin/python3" ]]; then
    info "Creating virtual environment at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
  else
    ok "Virtual environment already exists at $VENV_DIR"
  fi
  PY="$VENV_DIR/bin/python3"
  if "$PY" -c "import PIL, numpy, cv2" >/dev/null 2>&1; then
    ok "Python packages (pillow, numpy, opencv-python-headless) already installed in .venv"
  else
    info "Installing requirements.txt into .venv"
    "$PY" -m pip install --upgrade pip >/dev/null
    "$PY" -m pip install -r "$SCRIPT_DIR/requirements.txt"
    ok "Installed Python dependencies into .venv"
  fi
else
  PY="$(command -v python3)"
  if "$PY" -c "import PIL, numpy, cv2" >/dev/null 2>&1; then
    ok "Python packages (pillow, numpy, opencv-python-headless) already importable"
  else
    info "Installing requirements.txt into user site-packages"
    "$PY" -m pip install --user -r "$SCRIPT_DIR/requirements.txt" || \
      "$PY" -m pip install --user --break-system-packages -r "$SCRIPT_DIR/requirements.txt"
    ok "Installed Python dependencies"
  fi
fi

# -----------------------------------------------------------------------------
# 3. Ollama installation & service check
# -----------------------------------------------------------------------------
log "3/5 Checking Ollama installation & service"
if command -v ollama >/dev/null 2>&1; then
  ok "Ollama already installed ($(ollama --version 2>/dev/null | head -n1))"
else
  info "Installing Ollama via official Linux installer (https://ollama.com/install.sh)"
  curl -fsSL https://ollama.com/install.sh | sh
  ok "Ollama installed"
fi

if curl -fsS http://localhost:11434/api/version >/dev/null 2>&1; then
  ok "Ollama server is running at http://localhost:11434"
else
  warn "Ollama server is not responding at http://localhost:11434."
  warn "Start it with 'sudo systemctl start ollama' or 'ollama serve' in another terminal, then re-run this script."
  exit 1
fi

# -----------------------------------------------------------------------------
# 4. Pull required Ollama models (idempotent: skips models already present)
# -----------------------------------------------------------------------------
log "4/5 Ensuring local Ollama models are pulled (${ACTIVE_PROFILE^^} profile)"
INSTALLED_MODELS="$(ollama list 2>/dev/null | awk 'NR>1 {print $1}')"

ensure_ollama_model() {
  local model="$1"
  local match_base="${model%:latest}"
  if echo "$INSTALLED_MODELS" | grep -Eq "^${match_base}(:latest)?$"; then
    ok "Ollama model '$model' already present"
  else
    info "Pulling Ollama model '$model'..."
    ollama pull "$model"
    ok "Pulled '$model'"
  fi
}

ensure_ollama_model "glm-ocr"
if [[ "$ACTIVE_PROFILE" == "cpu" ]]; then
  ensure_ollama_model "llama3.2"
else
  ensure_ollama_model "llama3.1"
  if [[ "$INSTALL_QWEN" -eq 1 ]]; then
    ensure_ollama_model "qwen3-vl:8b"
  else
    info "Skipping optional qwen3-vl:8b (--no-qwen)"
  fi
fi

# -----------------------------------------------------------------------------
# 5. Optional: stable-diffusion.cpp + FLUX.2-Klein-4B for --enhance-cover ai
# -----------------------------------------------------------------------------
log "5/5 Optional local AI cover restoration (stable-diffusion.cpp + FLUX.2-Klein-4B)"
if [[ "$WITH_AI_COVER" -eq 1 ]]; then
  mkdir -p "$SD_DIR" "$MODELS_DIR"

  if [[ -x "$SD_DIR/sd-cli" ]]; then
    ok "sd-cli already installed at $SD_DIR/sd-cli"
  else
    if [[ "$ACTIVE_PROFILE" == "cpu" ]]; then
      SD_URL="$SD_CPU_URL"
      info "Downloading stable-diffusion.cpp Linux CPU binary..."
    else
      SD_URL="$SD_VULKAN_URL"
      info "Downloading stable-diffusion.cpp Linux Vulkan binary..."
    fi
    TMP_ZIP="$(mktemp /tmp/sd-cpp-XXXXXX.zip)"
    trap 'rm -f "$TMP_ZIP"' EXIT
    curl -fL -o "$TMP_ZIP" "$SD_URL"
    unzip -oq "$TMP_ZIP" -d "$SD_DIR"
    chmod +x "$SD_DIR/sd-cli"
    rm -f "$TMP_ZIP"
    ok "Installed sd-cli to $SD_DIR/sd-cli"
  fi

  download_if_missing() {
    local dest="$1"
    local url="$2"
    local min_bytes="$3"
    if [[ -f "$dest" ]] && [[ "$(stat -c%s "$dest")" -ge "$min_bytes" ]]; then
      ok "Model already present: $(basename "$dest")"
    else
      info "Downloading $(basename "$dest") (resumable)..."
      curl -fL -C - -o "$dest" "$url"
      ok "Downloaded $(basename "$dest")"
    fi
  }

  download_if_missing "$MODELS_DIR/flux2-vae.safetensors" "$FLUX2_VAE_URL" 300000000
  download_if_missing "$MODELS_DIR/Qwen3-4B-Q4_K_M.gguf" "$QWEN3_4B_URL" 2000000000
  if [[ "$ACTIVE_PROFILE" == "cpu" ]]; then
    download_if_missing "$MODELS_DIR/flux-2-klein-4b-Q4_0.gguf" "$FLUX2_KLEIN_Q4_URL" 2200000000
  else
    download_if_missing "$MODELS_DIR/flux-2-klein-4b-Q8_0.gguf" "$FLUX2_KLEIN_Q8_URL" 3800000000
  fi
else
  info "Skipping optional AI cover models (pass --with-ai-cover to install FLUX.2-Klein-4B)"
fi

# -----------------------------------------------------------------------------
# Final verification
# -----------------------------------------------------------------------------
log "Verification"
"$PY" "$SCRIPT_DIR/ebookwright.py" --help >/dev/null
ok "ebookwright.py CLI verified"

if [[ "$RUN_TESTS" -eq 1 ]]; then
  info "Running offline unit tests..."
  (cd "$SCRIPT_DIR" && EBOOKWRIGHT_SKIP_OLLAMA=1 "$PY" -m unittest -v test_ebookwright.py)
  ok "All offline unit tests passed"
fi

cat <<EOF

Setup complete (${ACTIVE_PROFILE^^} profile)! Run eBookwright with:
  $PY $SCRIPT_DIR/ebookwright.py /path/to/book_photos
EOF
