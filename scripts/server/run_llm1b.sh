#!/bin/bash
#SBATCH --partition=<your_partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data/%u/thesis/thesis_log/%x_%j.out
#SBATCH --error=/data/%u/thesis/thesis_error/%x_%j.err
# 사용: sbatch -J llm1b_kv_512 run_llm1b.sh kv 512 [prefill_ar_len]

export MODE=${1:-kv} SEQ=${2:-256} PAR=${3:-32}
export QD=${QD:-16a8w}
export CALARGS=${CALARGS:-"--calib_tasks wikitext --calib_limit 1"}
export TAG=${TAG:-}                # 결과 폴더 이름 뒤에 붙일 표시 (예: _cal8)
export A=/data/$USER/thesis/artifacts/llama1b_${QD}_${MODE}_${SEQ}${TAG}
echo "calib=$CALARGS tag=$TAG"

RF=/data/$USER/anaconda3/envs/et_qnn/lib/python3.12/site-packages/executorch/examples/qualcomm/oss_scripts/llama/static_llm_quant_recipe.py
# 레시피가 QD 상태와 다르면 중단 (폴더 이름이 잘못 붙는 것을 막음)
if ! cmp -s "$RF" "$RF.$QD"; then echo "ERROR: 레시피가 $QD 상태가 아님"; exit 1; fi
echo "recipe=$QD"

mkdir -p /data/$USER/tmp
export TMPDIR=/data/$USER/tmp TEMP=/data/$USER/tmp TMP=/data/$USER/tmp
SIF=/data/$USER/containers/ubuntu2204.sif

singularity exec --bind /data/$USER "$SIF" bash -s <<'EOF'
set -eo pipefail
source /data/$USER/et_qnn/container_rc.sh
export HF_HOME=/data/$USER/.cache/huggingface
export HF_HUB_DISABLE_XET=1



echo "===== 0. 환경·레시피 확인 ====="
echo "MODE=$MODE SEQ=$SEQ PAR=$PAR A=$A"
date; hostname; ldd --version | head -1; which python
cd /tmp
python -c "import executorch.examples.qualcomm.oss_scripts.llama.static_llm_quant_recipe as m; print('1B recipe default:', m.Llama3_1BQuantRecipe.default_quant_dtype)"

echo "===== 1. 변환 ====="
cd /data/$USER/et_qnn/executorch
M=/data/$USER/thesis/models/llama3_2_1b_instruct/original
EXTRA=""; [ "$MODE" = "hybrid" ] && EXTRA="--prefill_ar_len $PAR"
time python examples/qualcomm/oss_scripts/llama/llama.py \
  --build_folder /data/$USER/et_qnn/dummy_build --soc_model QCM6490 --compile_only \
  --checkpoint $M/consolidated.00.pth --params $M/params.json --tokenizer_model $M/tokenizer.model \
  --decoder_model llama3_2-1b_instruct --model_mode $MODE --max_seq_len $SEQ $EXTRA \
  --prompt "I would like to learn python, could you teach me with a simple example?" \
  $CALARGS -a $A

echo "===== 2. 결과 ====="
ls -lh $A; date

EOF