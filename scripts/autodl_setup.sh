#!/usr/bin/env bash
# AutoDL One-Click Environment Setup Script for Pi0.5-Agent (SmolVLA + LIBERO)
# TIP: Run this script in AutoDL "无卡模式开机" (¥0.1/h) to save GPU budget!

set -euo pipefail

DATA_DIR="${DATA_DIR:-/root/autodl-tmp}"
ENV_NAME="${ENV_NAME:-pi05_gpu}"
MODEL_ID="${MODEL_ID:-lerobot/smolvla_base}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== [1/6] Enabling AutoDL Academic Network Acceleration (if available) ==="
if [ -f /etc/network_turbo ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo
fi

echo "=== [2/6] Redirecting HuggingFace / Torch / Pip caches to ${DATA_DIR} ==="
mkdir -p "${DATA_DIR}/hf_cache" "${DATA_DIR}/torch_cache" "${DATA_DIR}/pip_cache" "${DATA_DIR}/results" "${DATA_DIR}/third_party"
export HF_HOME="${DATA_DIR}/hf_cache"
export TORCH_HOME="${DATA_DIR}/torch_cache"
export PIP_CACHE_DIR="${DATA_DIR}/pip_cache"
export MUJOCO_GL="egl"

echo "=== [3/6] Creating / Activating Conda Env '${ENV_NAME}' (Python 3.10) ==="
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. Please use an AutoDL PyTorch base image."
  exit 1
fi
eval "$(conda shell.bash hook)"
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" python=3.10
fi
conda activate "${ENV_NAME}"

echo "=== [4/6] Installing PyTorch, MuJoCo, LeRobot (SmolVLA), and Project Packages ==="
pip install --upgrade pip wheel setuptools
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install mujoco numpy pyyaml pillow imageio imageio-ffmpeg transformers timm huggingface_hub
pip install "lerobot[smolvla]" || pip install lerobot

# Install Pi0.5-Agent modular packages in editable mode
for pkg in pi05_agent_core pi05_agent_application pi05_agent_runtime pi05_agent_benchmarks pi05_agent_navigation pi05_agent_perception pi05_agent_sim; do
  if [ -d "${REPO_DIR}/src/${pkg}" ]; then
    pip install --no-deps -e "${REPO_DIR}/src/${pkg}"
  fi
done

echo "=== [5/6] Cloning & Installing LIBERO under ${DATA_DIR}/third_party/LIBERO ==="
if [ ! -d "${DATA_DIR}/third_party/LIBERO" ]; then
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "${DATA_DIR}/third_party/LIBERO"
fi
pip install -r "${DATA_DIR}/third_party/LIBERO/requirements.txt" || true
pip install --no-deps -e "${DATA_DIR}/third_party/LIBERO"

echo "=== [6/6] Pre-downloading SmolVLA Checkpoint (${MODEL_ID}) & Verifying Imports ==="
python - <<PY
import os
from huggingface_hub import snapshot_download
print("Downloading model snapshot to:", os.environ.get("HF_HOME"))
snapshot_download(repo_id="${MODEL_ID}", ignore_patterns=["*.msgpack", "*.h5"])
import mujoco, torch
print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
print("MuJoCo:", mujoco.__version__)
import pi05_agent_runtime, pi05_agent_benchmarks
print("Pi0.5-Agent packages imported OK!")
PY

echo ""
echo "========================================================================"
echo "Setup complete! Now shut down '无卡模式', boot RTX 4090, and run:"
echo "  bash ${REPO_DIR}/scripts/autodl_run_libero.sh"
echo "========================================================================"
