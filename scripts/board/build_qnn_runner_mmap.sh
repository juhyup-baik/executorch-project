#!/bin/bash
# QNN용 ExecuTorch 런타임 + qnn_executor_runner 보드 네이티브 빌드
# CPU 환경(cmake-out 등)과 분리: 모든 결과물은 build-qnn/ 안에만 생성
set -eo pipefail

cd ~/my_project/executorch
export QNN_SDK_ROOT=$HOME/my_project/QNN_2.37/qairt/2.37.0.250724
PY=$HOME/my_project/executorch_env/bin/python
BR=$PWD/build-qnn
EX=$PWD/build-qnn-mmap/examples_qualcomm
J=2

echo "===== ENV ====="
date; git rev-parse HEAD; echo "QNN_SDK_ROOT=$QNN_SDK_ROOT"
gcc --version | head -1; cmake --version | head -1; $PY -V

echo "===== 1. ExecuTorch 본체 (QNN 백엔드 포함) ====="


echo "===== 2. examples/qualcomm (qnn_executor_runner) ====="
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

echo "===== 3. 결과 ====="
find $EX -name qnn_executor_runner -type f -exec ls -lh {} \;
date