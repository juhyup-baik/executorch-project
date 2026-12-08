#!/bin/bash
# NPU LLM 스모크 테스트: 로드·생성 여부만 확인 (메모리 측정 아님)
set -u
export QNN_SDK_ROOT=$HOME/my_project/QNN_2.37/qairt/2.37.0.250724
export LD_LIBRARY_PATH=$HOME/my_project/qnn_shim:$QNN_SDK_ROOT/lib/aarch64-ubuntu-gcc9.4:$HOME/my_project/executorch/build-qnn/lib
export ADSP_LIBRARY_PATH=$QNN_SDK_ROOT/lib/hexagon-v68/unsigned
LR=$HOME/my_project/executorch/build-qnn/examples_qualcomm/oss_scripts/llama/qnn_llama_runner
N=$HOME/my_project/npu_run
OUT=$N/smoke_$(date +%m%d_%H%M); mkdir -p $OUT
printf "name\texit\tsec\tstart\toutput_bytes\n" > $OUT/summary.tsv

run() {  # 이름 pte 토크나이저 버전 eval_mode seq_len 프롬프트
  local name=$1 pte=$2 tok=$3 ver=$4 em=$5 seq=$6 prompt=$7
  echo "=== $name ($(date +%H:%M:%S)) ==="
  local start=$(date '+%F %T') t0=$(date +%s)
  timeout 900 $LR -model_path $pte -tokenizer_path $tok -decoder_model_version $ver \
    -eval_mode $em -seq_len $seq -temperature 0 --prompt "$prompt" \
    -output_path $OUT/${name}_outputs.txt -performance_output_path $OUT/${name}_speed.txt \
    > $OUT/${name}.log 2>&1
  local rc=$?
  local bytes=$(wc -c < $OUT/${name}_outputs.txt 2>/dev/null || echo 0)
  printf "%s\t%s\t%s\t%s\t%s\n" $name $rc $(( $(date +%s) - t0 )) "$start" $bytes >> $OUT/summary.tsv
  sleep 30   # 칩 온도 안정
}

P1="I would like to learn python, could you teach me with a simple example?"
P2="What is the capital of France? Answer in one sentence."
for p in P1 P2; do
  for m in cal8 chat16; do
    run 1b_${m}_$p $N/llama1b/llama1b_16a8w_kv_256_$m.pte $N/llama1b/tokenizer.model llama3 0 256 "${!p}"
  done
done
echo "done: $OUT"; column -t $OUT/summary.tsv