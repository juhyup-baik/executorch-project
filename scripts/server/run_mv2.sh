#!/bin/bash
#SBATCH --job-name=run_mv2
#SBATCH --partition=<your_partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=/data/%u/thesis/thesis_log/%x_%j.out
#SBATCH --error=/data/%u/thesis/thesis_error/%x_%j.err

# 1. 임시파일·캐시를 /data로 (홈과 /tmp 용량 보호)
mkdir -p /data/$USER/tmp /data/$USER/logs /data/$USER/.cache/pip
export TMPDIR=/data/$USER/tmp TEMP=/data/$USER/tmp TMP=/data/$USER/tmp
export PIP_CACHE_DIR=/data/$USER/.cache/pip
export CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-6}

SIF=/data/$USER/containers/ubuntu2204.sif

# 2. 컨테이너 안에서 실행 (아래 EOF까지가 컨테이너 안 명령)
singularity exec --bind /data/$USER "$SIF" bash -s <<'EOF'
set -eo pipefail
source /data/$USER/et_qnn/container_rc.sh

echo "===== 0. 환경 확인 ====="
date; hostname
ldd --version | head -1
which python; python -V
echo "QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "CMAKE_BUILD_PARALLEL_LEVEL=$CMAKE_BUILD_PARALLEL_LEVEL"
for t in git make cmake ninja; do
  command -v $t >/dev/null || { echo "MISSING: $t"; exit 1; }
  echo "$t: $(command -v $t)"
done
if ldd $QNN_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so | grep -i "not found"; then
  echo "QNN 라이브러리 의존성 누락 → 중단"; exit 1
fi

cd /data/$USER/et_qnn/executorch
mkdir -p /data/$USER/thesis/artifacts

mkdir -p /data/$USER/et_qnn/dummy_build

time python examples/qualcomm/scripts/mobilenet_v2.py \
  --soc_model QCM6490 --compile_only --ci \
  --build_folder /data/$USER/et_qnn/dummy_build \
  -a /data/$USER/thesis/artifacts/mobilenet_v2
ls -lh /data/$USER/thesis/artifacts/mobilenet_v2

EOF