#!/usr/bin/env bash
# UniFlow-IAD Unified Evaluation Launcher (Single-GPU & Local Multi-GPU Sharding)
#
# Four paper task blocks selectable via BENCH=<target>:
#   1. detection         - 4-suite symmetric CGF anomaly detection & pixel segmentation (38 cats, 4-shot, 3 seeds)
#   2. synthesis         - Target-free defect synthesis (MVTec-AD / VisA, 20-step ODE, 4-px feathering, ResNet18-UNet)
#   3. grounding_qa      - Held-out MMAD-BBox (5,076 imgs) + MMAD-MCQ 4K (random 1-shot, seed 42)
#                          (individual aliases: mmad_bbox | mmad_mcq)
#   4. interact_controls - IAD-InteractBench-600 multi-turn editing + symmetric CGF control + multi-defect repair probe
#                          (individual aliases: interact | cgf_controls | repair_controls)
#   5. all               - Run all four primary benchmark suites sequentially
#
# Examples:
#   BENCH=interact NUM_GPUS=1 DEVICE=cuda:0 bash scripts/eval_all.sh
#   BENCH=detection NUM_GPUS=8 bash scripts/eval_all.sh
#   BENCH=all NUM_GPUS=8 LORA_DIR=checkpoints/uniflow_iad_stage2_lora bash scripts/eval_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BENCH="${BENCH:-interact}"
NUM_GPUS="${NUM_GPUS:-1}"
DEVICE="${DEVICE:-cuda:0}"

MODEL_DIR="${MODEL_DIR:-models/sensenova/SenseNova-U1.5-8B-MoT}"
SENSENOVA_REPO="${SENSENOVA_REPO:-models/ref_code/SenseNova-U1}"
DINOV2_DIR="${DINOV2_DIR:-models/facebook/dinov2-large}"
DATA_ROOT="${DATA_ROOT:-${IAD_DATA_ROOT:-data/datasets}}"
MMAD_DIR="${MMAD_DIR:-${DATA_ROOT}/MMAD}"
LORA_DIR="${LORA_DIR:-checkpoints/uniflow_iad_stage2_lora}"
CALIBRATOR_DIR="${CALIBRATOR_DIR:-checkpoints/cgf_calibrator}"
OUT_DIR="${OUT_DIR:-work/eval_all}"
mkdir -p "${OUT_DIR}"

# =============================================================================
# Block 1: 4-Suite Anomaly Detection & Pixel Segmentation (38 Categories)
# =============================================================================
run_detection() {
  echo "[eval_all] [1/4] 4-Suite Symmetric CGF Detection (NUM_GPUS=${NUM_GPUS}) ..."
  local extra_args=()
  if [[ -d "${DINOV2_DIR}" ]]; then
    # Computes both +DINOv2-L fusion (additive & gated + Und) and encoder-free Native G+U in one pass.
    extra_args=(--mode fixpoint_coupled --ruler-kind dinov2 --ruler-path "${DINOV2_DIR}" --dual-native-v2 --fewshot-und-fusion)
  else
    # Pure encoder-free Native MoT mode (zero external vision encoders).
    extra_args=(--mode fixpoint_coupled --ruler-kind sensenova_native --native-feature-source hybrid_shallow --fewshot-und-fusion)
  fi

  if (( NUM_GPUS <= 1 )); then
    python3 -m tools.eval_heldout_suite \
      --allow-heldout-final \
      "${extra_args[@]}" \
      --mmad-dir "${MMAD_DIR}" \
      --datasets mvtec_ad visa mvtec_loco goodsad \
      --k-shots 4 \
      --seeds 0 1 2 \
      --model-dir "${MODEL_DIR}" \
      --sensenova-repo "${SENSENOVA_REPO}" \
      --peft-adapter "${LORA_DIR}" \
      --ckpt-dir "${CALIBRATOR_DIR}" \
      --merge-peft \
      --same-weight-keep \
      --device "${DEVICE}" \
      --out "${OUT_DIR}/detection_cgf.json"
  else
    local pids=()
    local shard_files=()
    for ((i = 0; i < NUM_GPUS; i++)); do
      local shard_out="${OUT_DIR}/detection_cgf_shard_${i}.json"
      shard_files+=("${shard_out}")
      python3 -m tools.eval_heldout_suite \
        --allow-heldout-final \
        "${extra_args[@]}" \
        --mmad-dir "${MMAD_DIR}" \
        --datasets mvtec_ad visa mvtec_loco goodsad \
        --k-shots 4 \
        --seeds 0 1 2 \
        --model-dir "${MODEL_DIR}" \
        --sensenova-repo "${SENSENOVA_REPO}" \
        --peft-adapter "${LORA_DIR}" \
        --ckpt-dir "${CALIBRATOR_DIR}" \
        --merge-peft \
        --same-weight-keep \
        --device "cuda:${i}" \
        --shard-idx "${i}" \
        --num-shards "${NUM_GPUS}" \
        --out "${shard_out}" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}"; done
    python3 -m tools.eval_heldout_suite \
      --merge-shards "${shard_files[@]}" \
      --out "${OUT_DIR}/detection_cgf.json"
  fi
}

# =============================================================================
# Block 2: Target-Free Defect Synthesis (MVTec U-13 & VisA All-12)
# =============================================================================
run_synthesis() {
  # Standard paper protocol: 32 synthetic defects + real normals/class, 20-step ODE,
  # 4-px cosine feathering, 30-epoch ResNet18-UNet downstream evaluator.
  # For full 5-seed manifest-locked reproduction (seeds 42..46), see:
  #   - tools/eval_p1_symmetric_5seed.py  (manifests/synth_split_178a2eb_mvtec_u13_519.json)
  #   - tools/eval_visa_all12_5seed.py    (manifests/synth_split_178a2eb_visa_all12_480.json)
  local dataset="${SYNTH_DATASET:-mvtec_ad}"
  local num_gen="${NUM_GEN_PER_CAT:-32}"
  local unet_epochs="${UNET_EPOCHS:-30}"
  local seed="${SEED:-42}"
  echo "[eval_all] [2/4] Target-Free Defect Synthesis (${dataset}, n=${num_gen}, epochs=${unet_epochs}, seed=${seed}) ..."

  local dino_args=()
  if [[ -d "${DINOV2_DIR}" ]]; then
    dino_args=(--dinov2-path "${DINOV2_DIR}")
  fi

  python3 -m tools.eval_generation_suite \
    --allow-heldout-final \
    --heldout-dataset "${dataset}" \
    --mmad-dir "${MMAD_DIR}" \
    --methods fixpoint_inject \
    --model-dir "${MODEL_DIR}" \
    --sensenova-repo "${SENSENOVA_REPO}" \
    --peft-adapter "${LORA_DIR}" \
    --merge-peft \
    --same-weight-keep \
    "${dino_args[@]}" \
    --num-gen-per-cat "${num_gen}" \
    --unet-epochs "${unet_epochs}" \
    --seed "${seed}" \
    --num-ode-steps 20 \
    --feather-px 4 \
    --g3-backbone resnet18_unet \
    --device "${DEVICE}" \
    --out "${OUT_DIR}/synthesis_${dataset}.json"
}

# =============================================================================
# Block 3: Held-Out Visual Grounding (MMAD-BBox) & Diagnostic QA (MMAD-MCQ 4K)
# =============================================================================
run_mmad() {
  local mode="$1"
  local mmad_extra=()
  if [[ "${mode}" == "mmad_mcq" ]]; then
    local max_mcq="${MMAD_MCQ_MAX_SAMPLES:-4000}"
    mmad_extra=(--k-shot 1 --template-mode random --seed 42)
    if [[ -n "${max_mcq}" && "${max_mcq}" != "0" ]]; then
      mmad_extra+=(--max-samples "${max_mcq}")
    fi
  else
    mmad_extra=(--k-shot 1 --template-mode similar --bbox-coord-scale auto --seed 42)
  fi

  echo "[eval_all] [3/4] Held-Out MMAD (${mode}, NUM_GPUS=${NUM_GPUS}) ..."
  if (( NUM_GPUS <= 1 )); then
    python3 -m tools.eval_mmad_open \
      --mode "${mode}" \
      --allow-heldout-final \
      --mmad-root "${MMAD_DIR}" \
      --model-dir "${MODEL_DIR}" \
      --sensenova-repo "${SENSENOVA_REPO}" \
      --peft-adapter "${LORA_DIR}" \
      --merge-peft \
      --same-weight-keep \
      --disable-thinking \
      --max-new-tokens 512 \
      "${mmad_extra[@]}" \
      --device "${DEVICE}" \
      --out "${OUT_DIR}/${mode}.json" \
      --pred-out "${OUT_DIR}/${mode}.predictions.jsonl"
  else
    local pids=()
    local shard_files=()
    for ((i = 0; i < NUM_GPUS; i++)); do
      local shard_out="${OUT_DIR}/${mode}_shard_${i}.json"
      local shard_pred="${OUT_DIR}/${mode}_shard_${i}.predictions.jsonl"
      shard_files+=("${shard_out}")
      python3 -m tools.eval_mmad_open \
        --mode "${mode}" \
        --allow-heldout-final \
        --mmad-root "${MMAD_DIR}" \
        --model-dir "${MODEL_DIR}" \
        --sensenova-repo "${SENSENOVA_REPO}" \
        --peft-adapter "${LORA_DIR}" \
        --merge-peft \
        --same-weight-keep \
        --disable-thinking \
        --max-new-tokens 512 \
        "${mmad_extra[@]}" \
        --device "cuda:${i}" \
        --shard-idx "${i}" \
        --num-shards "${NUM_GPUS}" \
        --out "${shard_out}" \
        --pred-out "${shard_pred}" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}"; done
    python3 -m tools.eval_mmad_open \
      --mode "${mode}" \
      --merge-shards "${shard_files[@]}" \
      --out "${OUT_DIR}/${mode}.json" \
      --pred-out "${OUT_DIR}/${mode}.predictions.jsonl"
  fi
}

# =============================================================================
# Block 4: Interactive Editing (IAD-InteractBench-600) & Causal Controls
# =============================================================================
run_interact() {
  echo "[eval_all] [4/4] IAD-InteractBench-600 (NUM_GPUS=${NUM_GPUS}) ..."
  local bench_jsonl="${BENCH_JSONL:-benchmarks/iad_interact_bench_600.jsonl}"
  if (( NUM_GPUS <= 1 )); then
    python3 -m tools.eval_iad_interact_bench \
      --allow-heldout-final \
      --bench-jsonl "${bench_jsonl}" \
      --data-root "${DATA_ROOT}" \
      --model-dir "${MODEL_DIR}" \
      --sensenova-repo "${SENSENOVA_REPO}" \
      --peft-adapter "${LORA_DIR}" \
      --merge-peft \
      --same-weight-keep \
      --mot-bridge-ckpt none \
      --disable-thinking \
      --max-new-tokens 512 \
      --ode-steps 20 \
      --feather-px 4 \
      --seed 0 \
      --device "${DEVICE}" \
      --shard-idx 0 \
      --num-shards 1 \
      --out "${OUT_DIR}/interact600_preds.jsonl"
    python3 -m tools.eval_iad_interact_bench \
      --allow-heldout-final \
      --bench-jsonl "${bench_jsonl}" \
      --data-root "${DATA_ROOT}" \
      --merge-shards "${OUT_DIR}/interact600_preds.jsonl" \
      --pred-out "${OUT_DIR}/interact600_merged.jsonl" \
      --summary-out "${OUT_DIR}/interact600_summary.json"
  else
    local pids=()
    local shard_files=()
    for ((i = 0; i < NUM_GPUS; i++)); do
      local shard_out="${OUT_DIR}/interact600_shard_${i}.jsonl"
      shard_files+=("${shard_out}")
      python3 -m tools.eval_iad_interact_bench \
        --allow-heldout-final \
        --bench-jsonl "${bench_jsonl}" \
        --data-root "${DATA_ROOT}" \
        --model-dir "${MODEL_DIR}" \
        --sensenova-repo "${SENSENOVA_REPO}" \
        --peft-adapter "${LORA_DIR}" \
        --merge-peft \
        --same-weight-keep \
        --mot-bridge-ckpt none \
        --disable-thinking \
        --max-new-tokens 512 \
        --ode-steps 20 \
        --feather-px 4 \
        --seed 0 \
        --device "cuda:${i}" \
        --shard-idx "${i}" \
        --num-shards "${NUM_GPUS}" \
        --out "${shard_out}" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}"; done
    python3 -m tools.eval_iad_interact_bench \
      --allow-heldout-final \
      --bench-jsonl "${bench_jsonl}" \
      --data-root "${DATA_ROOT}" \
      --merge-shards "${shard_files[@]}" \
      --pred-out "${OUT_DIR}/interact600_merged.jsonl" \
      --summary-out "${OUT_DIR}/interact600_summary.json"
  fi
}

run_cgf_controls() {
  echo "[eval_all] [Control] Symmetric vs. Asymmetric CGF Control (8 held-out classes) ..."
  local ctrl_dir="${OUT_DIR}/p0_cgf_controls"
  mkdir -p "${ctrl_dir}"
  local pids=()
  for ((i = 0; i < NUM_GPUS; i++)); do
    CUDA_VISIBLE_DEVICES="${i}" python3 -m tools.eval_p0_cgf_controls \
      --split heldout8 \
      --arms original_asymmetric,original_matched \
      --adapter-dir "${LORA_DIR}" \
      --data-root "${DATA_ROOT}" \
      --output-dir "${ctrl_dir}" \
      --rank "${i}" \
      --world-size "${NUM_GPUS}" \
      --allow-heldout-final &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}"; done
  python3 -m tools.eval_p0_cgf_controls \
    --split heldout8 \
    --arms original_asymmetric,original_matched \
    --adapter-dir "${LORA_DIR}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${ctrl_dir}" \
    --aggregate
}

run_repair_controls() {
  echo "[eval_all] [Control] Multi-Defect Autonomous Diagnose-and-Repair Probe (120 images) ..."
  local ctrl_dir="${OUT_DIR}/repair_controls"
  mkdir -p "${ctrl_dir}"
  python3 -m tools.eval_self_diagnosis_repair_closed_loop \
    --allow-heldout-final \
    --mvtec-zip "${MMAD_DIR}/MVTec-AD.zip" \
    --visa-zip "${MMAD_DIR}/VisA.zip" \
    --model-dir "${MODEL_DIR}" \
    --sensenova-repo "${SENSENOVA_REPO}" \
    --peft-adapter "${LORA_DIR}" \
    --dinov2-path "${DINOV2_DIR}" \
    --device "${DEVICE}" \
    --out-dir "${ctrl_dir}"
}

case "${BENCH}" in
  detection)         run_detection ;;
  synthesis)         run_synthesis ;;
  mmad_bbox)         run_mmad mmad_bbox ;;
  mmad_mcq)          run_mmad mmad_mcq ;;
  grounding_qa)
    run_mmad mmad_bbox
    run_mmad mmad_mcq
    ;;
  interact)          run_interact ;;
  cgf_controls)      run_cgf_controls ;;
  repair_controls)   run_repair_controls ;;
  interact_controls)
    run_interact
    run_cgf_controls
    run_repair_controls
    ;;
  all)
    run_detection
    run_synthesis
    run_mmad mmad_bbox
    run_mmad mmad_mcq
    run_interact
    ;;
  *)
    echo "Unknown BENCH='${BENCH}'. Expected: detection | synthesis | grounding_qa | mmad_bbox | mmad_mcq | interact | cgf_controls | repair_controls | interact_controls | all" >&2
    exit 2
    ;;
esac
