#!/usr/bin/env bash

# Usage:
#   bash write_submit_job_multi.sh <run_mode> <lr> <wd>
# Example:
#   bash write_submit_job_multi.sh joint_all 1e-3 1e-4
#   sbatch submit_job.sh

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <run_mode> <lr> <wd>" >&2
  exit 1
fi

RUN_MODE="$1"   # joint_all | v_only | a_only | t_only
LR="$2"
WD="$3"

if [[ "${RUN_MODE}" != "joint_all" && "${RUN_MODE}" != "v_only" && "${RUN_MODE}" != "a_only" && "${RUN_MODE}" != "t_only" ]]; then
  echo "Invalid run_mode: ${RUN_MODE}. Expected one of: joint_all, v_only, a_only, t_only" >&2
  exit 1
fi

SUBMIT_SCRIPT="submit_job.sh"

cat > "${SUBMIT_SCRIPT}" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=multi_${RUN_MODE}
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00

cd "\${SLURM_SUBMIT_DIR}"

# Optional: activate your environment here if needed.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate multimodal

python train_multi.py \\
  --run_mode "${RUN_MODE}" \\
  --epochs 100 \\
  --batch_size 64 \\
  --num_workers 1 \\
  --lr "${LR}" \\
  --weight_decay "${WD}" \\
  --compile false
EOF

echo "Wrote ${SUBMIT_SCRIPT}"
echo "Next: sbatch submit_job.sh"
