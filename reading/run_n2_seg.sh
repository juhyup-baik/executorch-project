#!/bin/bash
# N2 (12/03): CPU 1B .pte의 파일 구간 지도(세그먼트·상수 텐서). 맥에서 실행, 보드는 읽기 전용(약 10초). 측정 사이에 돌릴 것.
# 선택: 실행 중인 llama_main의 smaps를 같이 해석하려면 SMAPS=보드경로 를 앞에 붙인다(예: SMAPS=/tmp/llama_smaps.txt).
set -euo pipefail
OUT=$HOME/thesis/reading/t1; MD='~/my_project/models/pte/Llama-3.2-1B-Instruct-8da4w-gptq'
scp -q "$OUT/pte_planned_dump.py" "$OUT/pte_segments.py" rubik:/tmp/
EXTRA=""; [ -n "${SMAPS:-}" ] && EXTRA="--smaps $SMAPS"
ssh rubik "cd /tmp && python3 -I /tmp/pte_segments.py $MD/Llama-3.2-1B-Instruct-8da4w-gptq-8k.pte $EXTRA" > "$OUT/seg_8k.txt" 2>&1
grep -E "extended header|program flatbuffer|bytes by kind|constant tensors|^  v|smaps mappings" "$OUT/seg_8k.txt" | head -20
