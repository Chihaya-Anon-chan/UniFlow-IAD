#!/usr/bin/env bash
# UniFlow-IAD Stage-2 Anchored Understanding SFT (Exact 1.0 Integer Epoch, 300 Steps)
#
# Paper configuration (8x GPU DDP, initialized from Stage-1 step-1000 PEFT adapter):
#   - 19,200 curated source-only rows across 184 categories (300 steps x global batch 64 = 1.0 epoch)
#   - All 588/588 generation expert (`_mot_gen`) LoRA tensors remain bit-identically frozen (max |Delta| = 0.0)
#   - Asymmetric LoRA learning rates: lr_a = 1.5e-6 (Und LoRA-A), lr_b = 9.0e-6 (Und LoRA-B)
#   - Three-way anchoring:
#       * KL anchoring to Base SenseNova-U1.5: lambda_KL = 1.40
#       * Shared-KV prefix regularization to Stage 1: lambda_KV = 0.25 (every 4 steps)
#       * Paired option-swap consistency: lambda_swap = 0.25
#
# Leave-one-out ablation controls (Table 1 of the paper):
#   w/o KL anchoring:   LAMBDA_KL=0.0   bash scripts/train_stage2.sh
#   w/o KV reg.:        LAMBDA_KV=0.0   bash scripts/train_stage2.sh
#   w/o Option-swap:    LAMBDA_SWAP=0.0 bash scripts/train_stage2.sh
#
# Usage:
#   NPROC=8 INIT_ADAPTER=work/stage1_sft/ckpt_step_001000/standard_peft_export \
#     TRAIN_JSONL=data/stage2_anchored_19200.jsonl \
#     OUT_DIR=work/stage2_anchored_und \
#     bash scripts/train_stage2.sh
#
# Any extra CLI arguments are forwarded directly to `tools.train_v4_recovery`.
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
INIT_ADAPTER="${INIT_ADAPTER:-work/stage1_sft/ckpt_step_001000/standard_peft_export}"
TRAIN_JSONL="${TRAIN_JSONL:-data/stage2_anchored_19200.jsonl}"
OUT_DIR="${OUT_DIR:-work/stage2_anchored_und}"

# Paper hyperparameters (8x GPU defaults: global batch = 8 * 2 * 4 = 64; 300 * 64 = 19,200 = 1.0 epoch)
STEPS="${STEPS:-300}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR_A="${LR_A:-1.5e-6}"
LR_B="${LR_B:-9.0e-6}"
WARMUP_STEPS="${WARMUP_STEPS:-15}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.15}"
LAMBDA_KL="${LAMBDA_KL:-1.40}"
LAMBDA_KV="${LAMBDA_KV:-0.25}"
KV_EVERY="${KV_EVERY:-4}"
LAMBDA_SWAP="${LAMBDA_SWAP:-0.25}"
SAVE_EVERY="${SAVE_EVERY:-150}"
SAVE_CANDIDATES="${SAVE_CANDIDATES:-150,${STEPS}}"
RESUME="${RESUME:-auto}"
SEED="${SEED:-42}"

VARIETY_ARGS=()
if [[ -d "${VARIETY_ROOT}" ]]; then
  VARIETY_ARGS=(--variety-root "${VARIETY_ROOT}")
fi

CMD=(
  torchrun
  --standalone
  --nproc_per_node="${NPROC}"
  -m tools.train_v4_recovery
  --model-dir "${MODEL_DIR}"
  --sensenova-repo "${SENSENOVA_REPO}"
  --init-adapter "${INIT_ADAPTER}"
  --train-jsonl "${TRAIN_JSONL}"
  --out-dir "${OUT_DIR}"
  --realiad-root "${REALIAD_ROOT}"
  "${VARIETY_ARGS[@]}"
  --steps "${STEPS}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --micro-batch-size "${MICRO_BATCH_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --ratio-mcq 0.50
  --ratio-box 0.21
  --ratio-action 0.24
  --ratio-logical 0.05
  --w-mcq 0.35
  --w-box 0.32
  --w-action 0.27
  --w-logical 0.06
  --lr-a "${LR_A}"
  --lr-b "${LR_B}"
  --warmup-steps "${WARMUP_STEPS}"
  --min-lr-ratio "${MIN_LR_RATIO}"
  --swap-weight "${LAMBDA_SWAP}"
  --anchor-weight 0.0
  --base-mcq-kl-weight "${LAMBDA_KL}"
  --kv-weight "${LAMBDA_KV}"
  --kv-every "${KV_EVERY}"
  --mcq-answer-share 0.35
  --grad-checkpointing
  --save-every "${SAVE_EVERY}"
  --save-candidates "${SAVE_CANDIDATES}"
  --keep-last-ckpts 2
  --resume "${RESUME}"
  --seed "${SEED}"
  "$@"
)

echo "[train_stage2] Launching Stage-2 Anchored Und SFT (1.0 epoch, ${STEPS} steps): ${CMD[*]}"
exec "${CMD[@]}"
