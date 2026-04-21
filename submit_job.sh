#!/usr/bin/env bash
#SBATCH --job-name=smoke_single_vision
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

cd "${SLURM_SUBMIT_DIR}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate multimodal

python train_single.py \
  --modality vision \
  --data_root objectfolder \
  --epochs 1 \
  --batch_size 4 \
  --num_workers 1 \
  --lr 1e-3 \
  --weight_decay 1e-4 \
  --compile false
