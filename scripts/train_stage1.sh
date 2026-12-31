#!/usr/bin/env bash
# UniFlow-IAD Stage-1 Joint Unified SFT (Exact 1.0 Integer Epoch, 1,000 Steps)
#
# Paper configuration (8x GPU DDP, from SenseNova-U1.5-8B-MoT base):
#   - 184 public source categories (Real-IAD + Real-IAD_Variety, zero target images)
#   - 1,000 interleaved steps:
#       * 400 understanding steps x global batch 64 (25,600 trajectories = 1.0 epoch)
#       * 400 repair/preserve + 200 defect-injection flow steps x global batch 48
#   - Joint LoRA (r=128, alpha=256; 1,176 matrices across Und + Gen experts)
#   - Exterior preservation (L_idem), paired in-mask supervision (L_pair),
#     lambda_bg=2.0, background flow alignment=1.5, Base-MCQ KL=0.45, bounded KV grad scaling
#
# Prerequisite:
#   DATA_ROOT=data/datasets IMAGE_ROOT=work bash scripts/prepare_relational_assets.sh
#
# Usage (8-GPU paper reproduction):
#   NPROC=8 MODEL_DIR=models/sensenova/SenseNova-U1.5-8B-MoT \
#     DATA_ROOT=data/datasets IMAGE_ROOT=work \
#     UND_JSONL=data/stage1_sft_25600.jsonl \
#     OUT_DIR=work/stage1_sft \
#     bash scripts/train_stage1.sh
#
# Any extra CLI arguments are forwarded directly to `iadu.fixpoint.train_uniflow_ddp`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

detect_gpu_count() {
  if [[ "${CUDA_VISIBLE_DEVICES+x}" == "x" ]]; then
    local raw="${CUDA_VISIBLE_DEVICES// /}"
    local low="${raw,,}"
    if [[ -z "${raw}" || "${low}" == "none" || "${low}" == "-1" ]]; then
      echo "1"
      return
    fi
    local IFS=','
    local devs=()
    read -r -a devs <<< "${raw}"
    local cnt=0
    for d in "${devs[@]}"; do
      [[ -n "${d}" ]] && cnt=$((cnt + 1))
    done
    echo "$(( cnt >= 1 ? cnt : 1 ))"
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local n
    n="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d '[:space:]')"
    if [[ "${n}" =~ ^[0-9]+$ ]] && (( n >= 1 )); then
      echo "${n}"
      return
    fi
  fi
  echo "1"
}

NPROC="${NPROC:-$(detect_gpu_count)}"
MODEL_DIR="${MODEL_DIR:-models/sensenova/SenseNova-U1.5-8B-MoT}"
SENSENOVA_REPO="${SENSENOVA_REPO:-models/ref_code/SenseNova-U1}"
DATA_ROOT="${DATA_ROOT:-${IAD_DATA_ROOT:-data/datasets}}"
REALIAD_ROOT="${REALIAD_ROOT:-${DATA_ROOT}/Real-IAD}"
VARIETY_ROOT="${VARIETY_ROOT:-${DATA_ROOT}/Real-IAD_Variety}"
IMAGE_ROOT="${IMAGE_ROOT:-work}"
UND_JSONL="${UND_JSONL:-data/stage1_sft_25600.jsonl}"
CF_JSONL="${CF_JSONL:-}"
CLEAN_BASE_DIR="${CLEAN_BASE_DIR:-}"
OUT_DIR="${OUT_DIR:-work/stage1_sft}"

# Paper hyperparameters (8x GPU defaults: global UND batch = 8*4*2 = 64, global Gen batch = 8*6*1 = 48)
STEPS="${STEPS:-1000}"
WARMUP_STEPS="${WARMUP_STEPS:-50}"
SAVE_EVERY="${SAVE_EVERY:-200}"
EVAL_EVERY="${EVAL_EVERY:-100}"
MICRO_BATCH_UND="${MICRO_BATCH_UND:-4}"
UND_GRAD_ACCUM="${UND_GRAD_ACCUM:-2}"
MICRO_BATCH_GEN="${MICRO_BATCH_GEN:-6}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
RANK_UND="${RANK_UND:-128}"
ALPHA_UND="${ALPHA_UND:-256}"
RANK_GEN="${RANK_GEN:-128}"
ALPHA_GEN="${ALPHA_GEN:-256}"
LR_UND="${LR_UND:-1.2e-5}"
LR_B_GEN="${LR_B_GEN:-2.0e-5}"
DECISION_TOKEN_WEIGHT="${DECISION_TOKEN_WEIGHT:-3.0}"
IMG_TOKEN_WEIGHT="${IMG_TOKEN_WEIGHT:-4.0}"
LAMBDA_INJECT_BG="${LAMBDA_INJECT_BG:-2.0}"
LAMBDA_BG_FLOW_MATCH="${LAMBDA_BG_FLOW_MATCH:-1.5}"
BASE_MCQ_KL_WEIGHT="${BASE_MCQ_KL_WEIGHT:-0.45}"
KV_GRAD_SCALE_MAX="${KV_GRAD_SCALE_MAX:-0.15}"
RESUME="${RESUME:-auto}"
SEED="${SEED:-42}"

OPTIONAL_ARGS=()
if [[ -d "${VARIETY_ROOT}" ]]; then
  OPTIONAL_ARGS+=(--variety-root "${VARIETY_ROOT}" --variety-prob 0.35)
fi
if [[ -n "${CF_JSONL}" && -f "${CF_JSONL}" ]]; then
  OPTIONAL_ARGS+=(--cf-jsonl "${CF_JSONL}")
fi
if [[ -n "${CLEAN_BASE_DIR}" && -d "${CLEAN_BASE_DIR}" ]]; then
  OPTIONAL_ARGS+=(--clean-base-dir "${CLEAN_BASE_DIR}")
fi

CMD=(
  torchrun
  --standalone
  --nproc_per_node="${NPROC}"
  -m iadu.fixpoint.train_uniflow_ddp
  --model-dir "${MODEL_DIR}"
  --sensenova-repo "${SENSENOVA_REPO}"
  --realiad-root "${REALIAD_ROOT}"
  "${OPTIONAL_ARGS[@]}"
  --image-root "${IMAGE_ROOT}"
  --und-jsonl "${UND_JSONL}"
  --out-dir "${OUT_DIR}"
  --from-base
  --gen-arch pure_k1
  --no-mot-bridge
  --rank-und "${RANK_UND}"
  --alpha-und "${ALPHA_UND}"
  --rank-gen "${RANK_GEN}"
  --alpha-gen "${ALPHA_GEN}"
  --lambda-bg-flow-match "${LAMBDA_BG_FLOW_MATCH}"
  --base-mcq-kl-weight "${BASE_MCQ_KL_WEIGHT}"
  --und-epoch-shuffle
  --exclude-v3-source-dev
  --decision-token-weight "${DECISION_TOKEN_WEIGHT}"
  --img-token-weight "${IMG_TOKEN_WEIGHT}"
  --lambda-inject-bg "${LAMBDA_INJECT_BG}"
  --lambda-keep-start 4.0
  --lambda-keep-end 12.0
  --lambda-keep-ramp-steps 400
  --keep-grad-cap-ratio 0.60
  --kv-grad-scale-max "${KV_GRAD_SCALE_MAX}"
  --no-telea
  --lr-und "${LR_UND}"
  --lr-b-gen "${LR_B_GEN}"
  --steps "${STEPS}"
  --warmup-steps "${WARMUP_STEPS}"
  --save-every "${SAVE_EVERY}"
  --eval-every "${EVAL_EVERY}"
  --keep-last-ckpts 5
  --log-every 5
  --skip-step0-eval
  --micro-batch-und "${MICRO_BATCH_UND}"
  --und-grad-accum "${UND_GRAD_ACCUM}"
  --micro-batch-gen "${MICRO_BATCH_GEN}"
  --grad-accum "${GRAD_ACCUM}"
  --grad-checkpointing
  --resume "${RESUME}"
  --seed "${SEED}"
  "$@"
)

echo "[train_stage1] Launching Stage-1 Joint SFT (1.0 epoch, ${STEPS} steps): ${CMD[*]}"
exec "${CMD[@]}"
