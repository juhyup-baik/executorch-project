#!/bin/bash
# stories260k (kv 모드) NPU 실행. 측정 스크립트로 감싸도 PID가 유지되도록 마지막에 exec 사용.
# 사용: ./run_260k_npu.sh [프롬프트] [출력 접두어]
set -e
PROMPT="${1:-Once upon a time}"
TAG="${2:-run_260k_npu_$(date +%m%d_%H%M)}"

cd ~/my_project/npu_run/stories260k
export QNN_SDK_ROOT=$HOME/my_project/QNN_2.37/qairt/2.37.0.250724
export LD_LIBRARY_PATH=$HOME/my_project/qnn_shim:$QNN_SDK_ROOT/lib/aarch64-ubuntu-gcc9.4:$HOME/my_project/executorch/build-qnn/lib
export ADSP_LIBRARY_PATH=$QNN_SDK_ROOT/lib/hexagon-v68/unsigned
LR=$HOME/my_project/executorch/build-qnn/examples_qualcomm/oss_scripts/llama/qnn_llama_runner
PTE=stories260k_kv_llama_qnn.pte

# 실행 조건 기록
{ date; echo "prompt=$PROMPT"; sha256sum $PTE tokenizer.bin; \
  git -C ~/my_project/scripts rev-parse --short HEAD 2>/dev/null || echo "scripts: no git"; } > ${TAG}.meta

# 화면 출력을 로그 파일에도 저장 (tee는 별도 프로세스라 러너 PID에 영향 없음)
exec > >(tee ${TAG}.log) 2>&1

exec $LR -model_path $PTE -tokenizer_path tokenizer.bin \
    -eval_mode 0 -seq_len 128 -temperature 0 \
    --prompt "$PROMPT" -output_path ${TAG}_outputs.txt