#!/bin/bash
# B0 smoke (11/24): 1B 임베딩 CPU 대체 .pte(emb8, emb4) 실행 여부 + mlock 없는 러너(NEW) 확인
# smoke_npu_llm.sh 복사, 실행 목록만 변경 (메모리 측정 아님)
set -u
export QNN_SDK_ROOT=$HOME/my_project/QNN_2.37/qairt/2.37.0.250724
export LD_LIBRARY_PATH=$HOME/my_project/qnn_shim:$QNN_SDK_ROOT/lib/aarch64-ubuntu-gcc9.4:$HOME/my_project/executorch/build-qnn/lib
export ADSP_LIBRARY_PATH=$QNN_SDK_ROOT/lib/hexagon-v68/unsigned
RUNNER=${RUNNER:-$HOME/my_project/executorch/build-qnn/examples_qualcomm/oss_scripts/llama/qnn_llama_runner}
echo "runner=$RUNNER"
LR=$RUNNER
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

OLD=$HOME/my_project/executorch/build-qnn/examples_qualcomm/oss_scripts/llama/qnn_llama_runner
NEW=$HOME/my_project/executorch/build-qnn-mmap/examples_qualcomm/oss_scripts/llama/qnn_llama_runner
T=$N/llama1b/tokenizer.model
P1="I would like to learn python, could you teach me with a simple example?"
P2="What is the capital of France? Answer in one sentence."

LR=$OLD; echo "runner=$LR"
for E in emb8 emb4; do
  run 1b_kv_256_${E}_P1_old $N/llama1b/llama1b_16a8w_kv_256_${E}.pte $T llama3 0 256 "$P1"
  run 1b_kv_256_${E}_P2_old $N/llama1b/llama1b_16a8w_kv_256_${E}.pte $T llama3 0 256 "$P2"
done
LR=$NEW; echo "runner=$LR"
run 1b_kv_256_emb8_P1_new $N/llama1b/llama1b_16a8w_kv_256_emb8.pte $T llama3 0 256 "$P1"
echo "done: $OUT"; column -t $OUT/summary.tsv
