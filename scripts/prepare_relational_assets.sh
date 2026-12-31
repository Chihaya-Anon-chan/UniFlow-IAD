#!/usr/bin/env bash
# Deterministically regenerate derived relational-kit PNG scene assets
# (`v3_relational_train` = 1,600 scenes; `v3_relational_dev` = 150 scenes)
# strictly from public Real-IAD and Real-IAD_Variety archives.
#
# Usage:
#   DATA_ROOT=data/datasets IMAGE_ROOT=work bash scripts/prepare_relational_assets.sh
#
# Set BUILD_DEV=0 to skip generating the 150 source-dev relational scenes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

DATA_ROOT="${DATA_ROOT:-${IAD_DATA_ROOT:-data/datasets}}"
REALIAD_ROOT="${REALIAD_ROOT:-${DATA_ROOT}/Real-IAD}"
VARIETY_ROOT="${VARIETY_ROOT:-${DATA_ROOT}/Real-IAD_Variety}"
IMAGE_ROOT="${IMAGE_ROOT:-work}"
BUILD_DEV="${BUILD_DEV:-1}"

TRAIN_OUT="${IMAGE_ROOT}/v3_dataset/v3_relational_train"
DEV_OUT="${IMAGE_ROOT}/v3_dataset/v3_relational_dev"

echo "[prepare_relational_assets] Generating 1,600 source-train relational scenes -> ${TRAIN_OUT}"
python3 -m tools.build_uniflow_v3_dataset \
  --only-relational \
  --source-split v3_source_train \
  --num-relational-episodes 1600 \
  --relational-sham-ratio 0.36 \
  --max-categories-per-source 27 \
  --max-assets-per-category 18 \
  --seed 42 \
  --realiad-root "${REALIAD_ROOT}" \
  --variety-root "${VARIETY_ROOT}" \
  --relational-out-dir "${TRAIN_OUT}"

if [[ "${BUILD_DEV}" != "0" ]]; then
  echo "[prepare_relational_assets] Generating 150 source-dev relational scenes -> ${DEV_OUT}"
  python3 -m tools.build_uniflow_v3_dataset \
    --only-relational \
    --source-split v3_source_dev \
    --num-relational-episodes 150 \
    --relational-sham-ratio 0.36 \
    --max-assets-per-category 24 \
    --seed 2026 \
    --realiad-root "${REALIAD_ROOT}" \
    --variety-root "${VARIETY_ROOT}" \
    --relational-out-dir "${DEV_OUT}"
fi

echo "[prepare_relational_assets] Done. Set IMAGE_ROOT=${IMAGE_ROOT} when running Stage-1/Stage-2 training."
