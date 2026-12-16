#!/usr/bin/env bash
# AutoDL RTX 4090D Stage 2 & Stage 3 Paper-Grade Evaluation Launcher
#
# Modes (pass as first argument or STAGE=...):
#   stage2           : LIBERO-Spatial full 10 tasks x 5 cal_init_states (n=50 Mondrian calibration)
#                      + persistent action_bias, gain_drop, mujoco_torque_cap + all paper baselines
#                      (Placebo Retry, Fixed Threshold, STAC Conformal, Global, Mondrian, Ours)
#   stage3_libero10  : LIBERO-10 long-horizon benchmark with Tabletop VLM-RUA (optional local vLLM Qwen2.5-VL-7B)
#   stage3_pi05      : Cross-backbone validation with frozen Pi0.5 (lerobot/pi05_libero_finetuned, ~10GB VRAM)
#   stage3_liberopro : Official LIBERO-PRO persistent OOD benchmark (requires LIBERO_PRO_ROOT)
#
# Examples:
#   bash scripts/autodl_run_stage2_3.sh stage2
#   ENABLE_VLM=1 AUTO_SHUTDOWN=1 bash scripts/autodl_run_stage2_3.sh stage3_libero10
#   MODEL_ID=lerobot/pi05_libero_finetuned POLICY_TYPE=pi05 bash scripts/autodl_run_stage2_3.sh stage3_pi05
#   LIBERO_PRO_ROOT=/root/autodl-tmp/third_party/LIBERO-PRO PRO_PERT=lan ENABLE_VLM=1 \
#       bash scripts/autodl_run_stage2_3.sh stage3_liberopro

set -euo pipefail

STAGE="${1:-${STAGE:-stage2}}"
DATA_DIR="${DATA_DIR:-/root/autodl-tmp}"
ENV_NAME="${ENV_NAME:-base}"
if [ "${STAGE}" = "stage3_pi05" ]; then
  MODEL_ID="${MODEL_ID:-lerobot/pi05_libero_finetuned}"
  POLICY_TYPE="${POLICY_TYPE:-pi05}"
else
  MODEL_ID="${MODEL_ID:-lerobot/smolvla_libero}"
  POLICY_TYPE="${POLICY_TYPE:-auto}"
fi
VISUAL_ENCODER="${VISUAL_ENCODER:-spatial}"
VLA_PORT="${VLA_PORT:-8090}"
VLM_PORT="${VLM_PORT:-8095}"
ENABLE_VLM="${ENABLE_VLM:-0}"
VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
VLM_BASE_URL="${VLM_BASE_URL:-http://127.0.0.1:${VLM_PORT}/v1}"
VLM_API_KEY="${VLM_API_KEY:-EMPTY}"
LIBERO_PRO_ROOT="${LIBERO_PRO_ROOT:-${DATA_DIR}/third_party/LIBERO-PRO}"
PRO_PERT="${PRO_PERT:-lan}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${DATA_DIR}/results/${STAGE}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}"

export HF_HOME="${DATA_DIR}/hf_cache"
export TORCH_HOME="${DATA_DIR}/torch_cache"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export MUJOCO_GL="egl"

eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

VLA_PID=""
VLM_PID=""
cleanup() {
  if [ -n "${VLA_PID}" ] && kill -0 "${VLA_PID}" >/dev/null 2>&1; then
    echo "Stopping VLA runtime server (PID=${VLA_PID})..."
    kill "${VLA_PID}" || true
  fi
  if [ -n "${VLM_PID}" ] && kill -0 "${VLM_PID}" >/dev/null 2>&1; then
    echo "Stopping local vLLM VLM server (PID=${VLM_PID})..."
    kill "${VLM_PID}" || true
  fi
}
trap cleanup EXIT

echo "=== [1/4] Starting System 1 VLA Runtime Server (${MODEL_ID}) on :${VLA_PORT} ==="
python "${REPO_DIR}/scripts/run_runtime_server.py" \
  --host 127.0.0.1 \
  --port "${VLA_PORT}" \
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
VLA_PID=$!

for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${VLA_PORT}/health" >/dev/null 2>&1; then
    echo "System 1 VLA healthy after ${i}s!"
    break
  fi
  if ! kill -0 "${VLA_PID}" >/dev/null 2>&1; then
    echo "ERROR: VLA server exited prematurely. Check ${OUT_DIR}/vla_server.log"
    tail -n 40 "${OUT_DIR}/vla_server.log" || true
    exit 1
  fi
  sleep 1
done

RUA_ARGS=(--rua-mode deterministic)
if [ "${ENABLE_VLM}" = "1" ]; then
  echo "=== [2/4] Starting System 2 Local vLLM (${VLM_MODEL}) on :${VLM_PORT} ==="
  if [ "${VLM_BASE_URL}" = "http://127.0.0.1:${VLM_PORT}/v1" ]; then
    python -m vllm.entrypoints.openai.api_server \
      --model "${VLM_MODEL}" \
      --host 127.0.0.1 \
      --port "${VLM_PORT}" \
      --dtype bfloat16 \
      --gpu-memory-utilization 0.65 \
      --max-model-len 4096 \
      --enable-auto-tool-choice \
      --tool-call-parser hermes \
      >"${OUT_DIR}/vlm_server.log" 2>&1 &
    VLM_PID=$!
    for i in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${VLM_PORT}/v1/models" >/dev/null 2>&1; then
        echo "System 2 vLLM healthy after ${i}s!"
        break
      fi
      if ! kill -0 "${VLM_PID}" >/dev/null 2>&1; then
        echo "WARNING: local vLLM exited; falling back gracefully if remote endpoint unavailable."
        tail -n 30 "${OUT_DIR}/vlm_server.log" || true
        break
      fi
      sleep 1
    done
  fi
  RUA_ARGS=(
    --rua-mode vlm
    --vlm-base-url "${VLM_BASE_URL}"
    --vlm-model "${VLM_MODEL}"
    --vlm-api-key "${VLM_API_KEY}"
  )
else
  echo "=== [2/4] System 2 RUA mode: deterministic (set ENABLE_VLM=1 for Qwen2.5-VL-7B) ==="
fi

echo "=== [3/4] Running Stage '${STAGE}' Evaluation ==="
case "${STAGE}" in
  stage2)
    python "${REPO_DIR}/scripts/run_libero_dual_system.py" \
      --suite libero_spatial \
      --server-url "http://127.0.0.1:${VLA_PORT}" \
      --tasks 10 \
      --cal-init-states 5 \
      --test-init-start 5 \
      --eval-episodes-per-task 3 \
      --max-steps 220 \
      --num-samples 2 \
      --alpha 0.10 \
      --perturbations "none,action_bias,gain_drop,mujoco_torque_cap" \
      --include-placebo-baseline \
      --include-fixed-baseline \
      --include-stac-baseline \
      --record-demo \
      "${RUA_ARGS[@]}" \
      --output-dir "${OUT_DIR}" \
      | tee "${OUT_DIR}/eval_stdout.log"
    ;;
  stage3_libero10)
    python "${REPO_DIR}/scripts/run_libero_dual_system.py" \
      --suite libero_10 \
      --server-url "http://127.0.0.1:${VLA_PORT}" \
      --tasks 10 \
      --cal-init-states 5 \
      --test-init-start 5 \
      --eval-episodes-per-task 2 \
      --max-steps 300 \
      --num-samples 2 \
      --alpha 0.10 \
      --perturbations "none,language_paraphrase,action_bias,mujoco_torque_cap" \
      --all-paper-baselines \
      --always-vlm-interval 50 \
      --record-demo \
      "${RUA_ARGS[@]}" \
      --output-dir "${OUT_DIR}" \
      | tee "${OUT_DIR}/eval_stdout.log"
    ;;
  stage3_pi05)
    python "${REPO_DIR}/scripts/run_libero_dual_system.py" \
      --suite libero_spatial \
      --server-url "http://127.0.0.1:${VLA_PORT}" \
      --tasks 10 \
      --cal-init-states 5 \
      --test-init-start 5 \
      --eval-episodes-per-task 2 \
      --max-steps 220 \
      --num-samples 2 \
      --alpha 0.10 \
      --perturbations "none,action_bias,gain_drop,mujoco_torque_cap" \
      --include-placebo-baseline \
      --include-stac-baseline \
      --record-demo \
      "${RUA_ARGS[@]}" \
      --output-dir "${OUT_DIR}" \
      | tee "${OUT_DIR}/eval_stdout.log"
    ;;
  stage3_liberopro)
    if [ ! -d "${LIBERO_PRO_ROOT}" ]; then
      echo "ERROR: LIBERO_PRO_ROOT=${LIBERO_PRO_ROOT} not found."
      echo "Run once: git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git ${LIBERO_PRO_ROOT}"
      exit 1
    fi
    python "${REPO_DIR}/scripts/run_libero_dual_system.py" \
      --suite libero_spatial \
      --pro-perturbation "${PRO_PERT}" \
      --libero-pro-root "${LIBERO_PRO_ROOT}" \
      --server-url "http://127.0.0.1:${VLA_PORT}" \
      --tasks 10 \
      --cal-init-states 5 \
      --test-init-start 5 \
      --eval-episodes-per-task 2 \
      --max-steps 260 \
      --num-samples 2 \
      --alpha 0.10 \
      --perturbations "none,language_paraphrase" \
      --all-paper-baselines \
      --always-vlm-interval 50 \
      --record-demo \
      "${RUA_ARGS[@]}" \
      --output-dir "${OUT_DIR}" \
      | tee "${OUT_DIR}/eval_stdout.log"
    ;;
  *)
    echo "Unknown STAGE='${STAGE}'. Use: stage2 | stage3_libero10 | stage3_pi05 | stage3_liberopro"
    exit 1
    ;;
esac

echo "=== [4/4] Done! Artifacts saved under: ${OUT_DIR} ==="
if [ "${AUTO_SHUTDOWN}" = "1" ]; then
  echo "AUTO_SHUTDOWN=1 set -> shutting down AutoDL instance in 15 seconds..."
  sleep 15
  shutdown -h now
fi
