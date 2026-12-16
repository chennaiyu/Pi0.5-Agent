#!/usr/bin/env bash
# AutoDL RTX 4090 One-Click Evaluation Launcher (SmolVLA Server + LIBERO Dual-System Eval)
# Usage:
#   bash scripts/autodl_run_libero.sh
#   AUTO_SHUTDOWN=1 SUITE=libero_10 TASKS=10 bash scripts/autodl_run_libero.sh

set -euo pipefail

DATA_DIR="${DATA_DIR:-/root/autodl-tmp}"
ENV_NAME="${ENV_NAME:-base}"
MODEL_ID="${MODEL_ID:-lerobot/smolvla_libero}"
POLICY_TYPE="${POLICY_TYPE:-auto}"
VISUAL_ENCODER="${VISUAL_ENCODER:-spatial}"
SUITE="${SUITE:-libero_spatial}"
TASKS="${TASKS:-10}"
CAL_INIT_STATES="${CAL_INIT_STATES:-5}"
TEST_INIT_START="${TEST_INIT_START:-5}"
EVAL_EPISODES_PER_TASK="${EVAL_EPISODES_PER_TASK:-3}"
MAX_STEPS="${MAX_STEPS:-220}"
NUM_SAMPLES="${NUM_SAMPLES:-2}"
ALPHA="${ALPHA:-0.10}"
PERTURBATIONS="${PERTURBATIONS:-none,action_bias,gain_drop,mujoco_damping}"
PORT="${PORT:-8090}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${DATA_DIR}/results/${SUITE}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}"

export HF_HOME="${DATA_DIR}/hf_cache"
export TORCH_HOME="${DATA_DIR}/torch_cache"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export MUJOCO_GL="egl"

eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "Stopping VLA runtime server (PID=${SERVER_PID})..."
    kill "${SERVER_PID}" || true
  fi
}
trap cleanup EXIT

echo "=== [1/3] Starting GPU VLA Runtime Server (${MODEL_ID}, visual=${VISUAL_ENCODER}) ==="
python "${REPO_DIR}/scripts/run_runtime_server.py" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --backend lerobot \
  --model-id "${MODEL_ID}" \
  --policy-type "${POLICY_TYPE}" \
  --dtype bfloat16 \
  --device cuda \
  --visual-encoder "${VISUAL_ENCODER}" \
  --residual-ramp 1 \
  --residual-max-norm 0.65 \
  --preload \
  >"${OUT_DIR}/vla_server.log" 2>&1 &
SERVER_PID=$!

echo "=== [2/3] Waiting for http://127.0.0.1:${PORT}/health ==="
for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Server is healthy after ${i}s!"
    break
  fi
  if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "ERROR: VLA server exited prematurely. Check ${OUT_DIR}/vla_server.log"
    tail -n 40 "${OUT_DIR}/vla_server.log" || true
    exit 1
  fi
  sleep 1
done

echo "=== [3/3] Running LIBERO Dual-System Closed-Loop Evaluation ==="
python "${REPO_DIR}/scripts/run_libero_dual_system.py" \
  --suite "${SUITE}" \
  --server-url "http://127.0.0.1:${PORT}" \
  --tasks "${TASKS}" \
  --cal-init-states "${CAL_INIT_STATES}" \
  --test-init-start "${TEST_INIT_START}" \
  --eval-episodes-per-task "${EVAL_EPISODES_PER_TASK}" \
  --max-steps "${MAX_STEPS}" \
  --num-samples "${NUM_SAMPLES}" \
  --alpha "${ALPHA}" \
  --perturbations "${PERTURBATIONS}" \
  --record-demo \
  --output-dir "${OUT_DIR}" \
  | tee "${OUT_DIR}/eval_stdout.log"

echo "Done! Artifacts saved under: ${OUT_DIR}"

if [ "${AUTO_SHUTDOWN}" = "1" ]; then
  echo "AUTO_SHUTDOWN=1 set -> shutting down AutoDL instance in 15 seconds..."
  sleep 15
  shutdown -h now
fi
