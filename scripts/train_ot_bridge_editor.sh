#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/path/to/CAG_512}"
EXP_NAME="${EXP_NAME:-ot_bridge_editor_cag_512}"
LOG_DIR="${LOG_DIR:-logs/${EXP_NAME}}"
N_GPU="${N_GPU:-1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MICROBATCH="${MICROBATCH:-1}"

python train.py \
  --name "${EXP_NAME}" \
  --n-gpu-per-node "${N_GPU}" \
  --corrupt "vessel_composite:edge_source=image;boundary_width=3" \
  --cond-x1 \
  --image-size 512 \
  --dataset-dir "${DATA_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --microbatch "${MICROBATCH}" \
  --num-itr 500000 \
  --lr 1e-4 \
  --beta-max 10 \
  --log-writer tensorboard \
  --log-dir "${LOG_DIR}" \
  "$@"
