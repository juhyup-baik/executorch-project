#!/bin/bash
# M1' (11/24): 한 프로세스에서 대화 여러 개(--num_sessions)를 쓰는 qnn_llama_runner
# - build-qnn 설치본(라이브러리)은 읽기만 하고, examples/qualcomm만 build-qnn-m1에 새로 빌드
# - 패치는 빌드하는 동안만 소스에 적용하고, 끝나면(실패해도) 되돌린다
set -eo pipefail

cd ~/my_project/executorch
P=$HOME/thesis/patches/m1_multi_session_runner.diff
FILES="examples/qualcomm/oss_scripts/llama/runner/runner.cpp examples/qualcomm/oss_scripts/llama/runner/runner.h examples/qualcomm/oss_scripts/llama/qnn_llama_runner.cpp"
export QNN_SDK_ROOT=$HOME/my_project/QNN_2.37/qairt/2.37.0.250724
PY=$HOME/my_project/executorch_env/bin/python
BR=$PWD/build-qnn
EX=$PWD/build-qnn-m1/examples_qualcomm
J=${J:-2}

echo "===== ENV ====="
date; git rev-parse HEAD; gcc --version | head -1; cmake --version | head -1

echo "===== 0. 패치 적용 ====="
git diff --quiet -- $FILES || { echo "ERROR: 대상 소스에 이미 수정이 있음. 중단"; git diff --stat -- $FILES; exit 1; }
git apply --check $P
git apply $P
trap 'git apply -R "$P" && git diff --quiet -- $FILES && echo "소스 원복 완료" || echo "WARNING: 소스 원복을 직접 확인할 것 (git diff -- $FILES)"' EXIT
git diff --stat -- $FILES

echo "===== 1. examples/qualcomm → build-qnn-m1 ====="
cmake -S examples/qualcomm -B $EX \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$BR;$BR/third-party/gflags" \
  -DSUPPORT_REGEX_LOOKAHEAD=ON \
  -DBUILD_TESTING=OFF \
  -DEXECUTORCH_ENABLE_LOGGING=ON \
  -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
  -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
  -DPYTHON_EXECUTABLE=$PY
cmake --build $EX -j$J --target qnn_llama_runner

echo "===== 2. 결과 ====="
ls -lh $EX/oss_scripts/llama/qnn_llama_runner
# --help는 0이 아닌 값으로 끝나므로(gflags) pipefail에 걸리지 않게 출력만 먼저 받는다
HELP=$($EX/oss_scripts/llama/qnn_llama_runner --help 2>&1 || true)
echo "$HELP" | grep -A2 "num_sessions" || echo "WARNING: --num_sessions 플래그가 보이지 않음"
date
