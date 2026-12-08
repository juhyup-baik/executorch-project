#!/bin/bash
# K1 (11/24): Module 플래너 영역을 0으로 채우지 않는 할당(큰 영역은 익명 mmap)으로 바꾼 CPU llama_main
# - 기존 cmake-out은 건드리지 않는다. 같은 빌드 옵션을 cmake-out의 CMakeCache에서 읽어 cmake-out-k1에 새로 빌드
# - 패치는 빌드하는 동안만 소스에 적용하고, 끝나면(실패해도) 되돌린다
# - 오래 걸린다(ExecuTorch 본체 전체 빌드). tmux나 nohup 안에서 실행할 것
set -eo pipefail

cd ~/my_project/executorch
P=$HOME/thesis/patches/k1_lazy_planned_buffer.diff
FILES="extension/module/module.cpp extension/module/module.h"
OLD=$PWD/cmake-out
NEW=$PWD/cmake-out-k1
J=${J:-2}
# [11/25] python 명시: 기존 cmake-out 캐시에 PYTHON_EXECUTABLE이 없어 /usr/bin/python3(torch 없음)이 잡혀 실패했다(20261124_222950_k1check). M1′·mmap 빌드 스크립트와 같은 방식
PY=$HOME/my_project/executorch_env/bin/python
PYOPTS=(-DPYTHON_EXECUTABLE=$PY -DPython3_EXECUTABLE=$PY)

echo "===== ENV ====="
date; git rev-parse HEAD; gcc --version | head -1; cmake --version | head -1
$PY -c "import torch; print('python', __import__('sys').executable, 'torch', torch.__version__)" || { echo "ERROR: $PY에서 torch를 못 찾음"; exit 1; }
[ -f $OLD/CMakeCache.txt ] || { echo "ERROR: $OLD/CMakeCache.txt 없음"; exit 1; }
[ -f $OLD/examples/models/llama/CMakeCache.txt ] || { echo "ERROR: $OLD/examples/models/llama/CMakeCache.txt 없음"; exit 1; }

# CMakeCache의 "이름:종류=값" 줄 중 고른 이름만 -D옵션으로 바꾼다 (INTERNAL·STATIC 항목 제외)
opts() {
  grep -E "^($2)(:[A-Z]+)?=" "$1" | grep -v -E ':(INTERNAL|STATIC)=' \
    | sed -E 's/^([A-Za-z0-9_]+):[A-Z]+=(.*)$/-D\1=\2/'
}
mapfile -t CORE_OPTS  < <(opts $OLD/CMakeCache.txt 'EXECUTORCH_[A-Z0-9_]+|CMAKE_BUILD_TYPE|PYTHON_EXECUTABLE')
mapfile -t LLAMA_OPTS < <(opts $OLD/examples/models/llama/CMakeCache.txt 'EXECUTORCH_[A-Z0-9_]+|CMAKE_BUILD_TYPE|PYTHON_EXECUTABLE|SUPPORT_REGEX_LOOKAHEAD')
echo "--- 본체 옵션 (cmake-out에서 읽음)"; printf '%s\n' "${CORE_OPTS[@]}"
echo "--- llama 옵션 (cmake-out/examples/models/llama에서 읽음)"; printf '%s\n' "${LLAMA_OPTS[@]}"

echo "===== 0. 패치 적용 ====="
git diff --quiet -- $FILES || { echo "ERROR: 대상 소스에 이미 수정이 있음. 중단"; git diff --stat -- $FILES; exit 1; }
git apply --check $P
git apply $P
trap 'git apply -R "$P" && git diff --quiet -- $FILES && echo "소스 원복 완료" || echo "WARNING: 소스 원복을 직접 확인할 것 (git diff -- $FILES)"' EXIT
git diff --stat -- $FILES

echo "===== 1. ExecuTorch 본체 → cmake-out-k1 ====="
cmake -S . -B $NEW "${CORE_OPTS[@]}" "${PYOPTS[@]}" -DCMAKE_INSTALL_PREFIX=$NEW
cmake --build $NEW -j$J --target install --config Release

echo "===== 2. llama_main → cmake-out-k1/examples/models/llama ====="
cmake -S examples/models/llama -B $NEW/examples/models/llama "${LLAMA_OPTS[@]}" "${PYOPTS[@]}" \
  -DCMAKE_INSTALL_PREFIX=$NEW -DCMAKE_PREFIX_PATH=$NEW -DCMAKE_FIND_ROOT_PATH=$NEW \
  -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH
# 새 본체를 찾았는지 확인 (기존 cmake-out을 가리키면 K1이 빠진 러너가 된다)
grep -E '^executorch_DIR' $NEW/examples/models/llama/CMakeCache.txt
grep -E '^executorch_DIR' $NEW/examples/models/llama/CMakeCache.txt | grep -q "cmake-out-k1" \
  || { echo "ERROR: llama가 cmake-out-k1이 아닌 ExecuTorch를 찾음"; exit 1; }
cmake --build $NEW/examples/models/llama -j$J --config Release --target llama_main

echo "===== 3. 결과 ====="
ls -lh $NEW/examples/models/llama/llama_main
date
