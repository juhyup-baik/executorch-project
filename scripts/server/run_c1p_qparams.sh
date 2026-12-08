#!/bin/bash
#SBATCH --partition=<your_partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/%u/thesis/thesis_log/%x_%j.out
#SBATCH --error=/data/%u/thesis/thesis_error/%x_%j.err
# 사용: sbatch -J c1p_qparams run_c1p_qparams.sh
SIF=/data/$USER/containers/ubuntu2204.sif
singularity exec --bind /data/$USER "$SIF" bash -s <<'IN'
set -eo pipefail
source /data/$USER/et_qnn/container_rc.sh
PTE=$(ls /data/$USER/thesis/artifacts/llama1b_16a8w_kv_256_c1p/*.pte | head -1)
CKPT=/data/$USER/thesis/models/llama3_2_1b_instruct/original/consolidated.00.pth
OUT=/data/$USER/thesis/artifacts/llama1b_16a8w_kv_256_c1p/qparams
echo "pte=$PTE"; cd /tmp
python /data/$USER/thesis/scripts/server/c1p_qparams.py "$PTE" "$CKPT" "$OUT"
IN
