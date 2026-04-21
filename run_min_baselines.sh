#!/usr/bin/env bash
set -euo pipefail

# Run from the project folder:
#   bash run_min_baselines.sh

echo "[INFO] Starting minimal baseline smoke runs..."

COMMON_ARGS=(
  --data_root objectfolder
  --epochs 10
  --batch_size 16
  --num_workers 0
  --compile false
)

echo "[INFO] Running single-modal baselines"
for modality in vision audio tactile; do
  echo "[RUN] singlevit_${modality}"
  python train_single.py \
    --modality "${modality}" \
    "${COMMON_ARGS[@]}"
done

echo "[INFO] Running multimodal baselines"
for mode in v_only a_only t_only joint_all; do
  echo "[RUN] mmvit_${mode}"
  python train_multi.py \
    --run_mode "${mode}" \
    "${COMMON_ARGS[@]}"
done

echo "[INFO] Minimal baseline runs complete."
echo "[INFO] Next: python plot_baselines.py --results_dir results --out_dir plots"
