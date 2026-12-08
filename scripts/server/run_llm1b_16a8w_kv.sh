#!/bin/bash
#SBATCH --job-name=run_llm1b_16a8w_kv
#SBATCH --partition=<your_partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data/%u/thesis/thesis_log/%x_%j.out
#SBATCH --error=/data/%u/thesis/thesis_error/%x_%j.err

mkdir -p /data/$USER/tmp
export TMPDIR=/data/$USER/tmp TEMP=/data/$USER/tmp TMP=/data/$USER/tmp
SIF=/data/$USER/containers/ubuntu2204.sif

singularity exec --bind /data/$USER "$SIF" bash -s <<'EOF'
set -eo pipefail
source /data/$USER/et_qnn/container_rc.sh
export HF_HOME=/data/$USER/.cache/huggingface
export HF_HUB_DISABLE_XET=1

echo "===== 0. 환경·레시피 확인 ====="
date; hostname; ldd --version | head -1; which python
cd /tmp
python -c "import executorch.examples.qualcomm.oss_scripts.llama.static_llm_quant_recipe as m; print('1B recipe default:', m.Llama3_1BQuantRecipe.default_quant_dtype)"

echo "===== 1. 변환 ====="
cd /data/$USER/et_qnn/executorch
M=/data/$USER/thesis/models/llama3_2_1b_instruct/original
time python examples/qualcomm/oss_scripts/llama/llama.py \
  --build_folder /data/$USER/et_qnn/dummy_build --soc_model QCM6490 --compile_only \
  --checkpoint $M/consolidated.00.pth --params $M/params.json \
  --tokenizer_model $M/tokenizer.model \
  --decoder_model llama3_2-1b_instruct --model_mode kv --max_seq_len 256 \
  --prompt "I would like to learn python, could you teach me with a simple example?" \
  --calib_tasks wikitext --calib_limit 1 \
  -a /data/$USER/thesis/artifacts/llama1b_16a8w_kv

echo "===== 2. 결과 ====="
ls -lh /data/$USER/thesis/artifacts/llama1b_16a8w_kv
date
EOF