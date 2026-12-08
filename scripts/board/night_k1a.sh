#!/bin/bash
# K1A 빌드·정확성 검사 (12/02): 빌드 → (k-a)~(k-d) → 판정
# exp.sh k1abuild가 tmux 'k1'에서 부른다(night_k1.sh와 같은 틀). 결과: results/runs/<시각>_k1acheck/ (state, progress.log, result.txt, 실행별 출력)
# 기존 cmake-out·cmake-out-k1·executorch_env는 건드리지 않는다(빌드는 build_cpu_k1a.sh가 cmake-out-k1a에만, 패치는 끝나면 원복)
set -uo pipefail
REPO=$HOME/thesis
OUT=$REPO/results/runs/$(date +%Y%m%d_%H%M%S)_k1acheck
mkdir -p "$OUT"; echo "$OUT" > "$REPO/results/runs/.k1_current"
st()  { echo "$1" > "$OUT/state"; echo "[$(date +%T)] $1" >> "$OUT/progress.log"; }
res() { echo "$1" >> "$OUT/result.txt"; }
ET=$HOME/my_project/executorch
K1=$ET/cmake-out-k1/examples/models/llama/llama_main
K1A=$ET/cmake-out-k1a/examples/models/llama/llama_main
MD=$HOME/my_project/models/pte/Llama-3.2-1B-Instruct-8da4w-gptq
PTE=$MD/Llama-3.2-1B-Instruct-8da4w-gptq-8k.pte
COMMON=(--model_path="$PTE" --tokenizer_path="$MD/tokenizer.json" --cpu_threads=8 --temperature=0)
KV=(--k1a_kv_bytes_per_token=65536 --k1a_cg_reclaim=inactive)
PROMPTS=(
  "I would like to learn python, could you teach me with a simple example?"
  "What is the capital of France? Answer in one sentence."
  "Explain in simple words why the sky looks blue during the day."
  "Write a short poem about a cat sleeping in the warm afternoon sun."
  "List three healthy breakfast ideas and explain why each one is good for you."
)
# stdout 비교: 그대로 같으면 "같음", 시간 정보 줄을 빼고 같으면 "시간 줄 빼면 같음", 아니면 "다름"
same() {
  if cmp -s "$1" "$2"; then echo "같음"; return 0; fi
  f() { grep -v -E 'PyTorchObserver|[0-9]+(\.[0-9]+)? ?(ms|s|tok/s|tokens/s)\b' "$1"; }
  if cmp -s <(f "$1") <(f "$2"); then echo "시간 줄 빼면 같음"; return 0; fi
  echo "다름"; return 1
}

st precheck
[ -f "$PTE" ] || { st "failed: 8k .pte 없음"; exit 1; }
[ -x "$K1" ] || { st "failed: K1 러너 없음($K1)"; exit 1; }

st building
t0=$(date +%s)
if ! bash "$REPO/scripts/board/build_cpu_k1a.sh" > "$OUT/build.log" 2>&1; then
  tail -40 "$OUT/build.log" > "$OUT/build_tail.txt"; st "failed: build (build_tail.txt)"; exit 1
fi
res "build_s=$(( $(date +%s) - t0 ))"
grep -q "소스 원복 완료" "$OUT/build.log" && res "source_reverted=yes" || res "source_reverted=NO(직접 확인 필요)"
[ -x "$K1A" ] || { st "failed: k1a llama_main 없음"; exit 1; }
res "k1a_flags=$("$K1A" --help 2>&1 | grep -c 'k1a_')(5 예상)"

ok=1
st "checking k-a"
"$K1"  "${COMMON[@]}" --prompt=Hello --seq_len=34 > "$OUT/ka_k1.out"  2> "$OUT/ka_k1.err";  res "ka_k1 exit=$?";  sleep 20
"$K1A" "${COMMON[@]}" --prompt=Hello --seq_len=34 > "$OUT/ka_k1a.out" 2> "$OUT/ka_k1a.err"; res "ka_k1a exit=$?"; sleep 20
r=$(same "$OUT/ka_k1.out" "$OUT/ka_k1a.out") || ok=0; res "k-a stdout=$r"
grep -q '\[K1A\]' "$OUT/ka_k1a.err" && { res "k-a [K1A] 줄이 있음(판정이 꺼져 있어야 함)"; ok=0; } || res "k-a [K1A] 줄 없음(판정 꺼짐)"

st "checking k-b"
i=0
for p in "${PROMPTS[@]}"; do
  i=$((i+1))
  "$K1"  "${COMMON[@]}" --prompt="$p" --seq_len=64 > "$OUT/kb_p${i}_k1.out"  2> "$OUT/kb_p${i}_k1.err";  e1=$?; sleep 20
  "$K1A" "${COMMON[@]}" "${KV[@]}" --prompt="$p" --seq_len=64 > "$OUT/kb_p${i}_k1a.out" 2> "$OUT/kb_p${i}_k1a.err"; e2=$?; sleep 20
  r=$(same "$OUT/kb_p${i}_k1.out" "$OUT/kb_p${i}_k1a.out") || ok=0
  line=$(grep -h '\[K1A\]' "$OUT/kb_p${i}_k1a.err" | head -1)
  dec=$(echo "$line" | grep -o 'decision=[a-z]*')
  [ "$dec" = "decision=accept" ] || ok=0
  res "k-b p$i exit k1=$e1 k1a=$e2 stdout=$r $dec"
  echo "p$i $line" >> "$OUT/k1a_lines.txt"
done

st "checking k-c"
# 첫 accept 줄의 판정 값(planned·W·check_us). 전체 줄은 k1a_lines.txt
head -1 "$OUT/k1a_lines.txt" | grep -o -E '(L|P|need_mib|avail_mib|check_us|W_mib|planned_mib|mem_available_mib|cg_avail_mib|cg_dir)=[^ ]*' | tr '\n' ' ' | sed 's/^/k-c /' >> "$OUT/result.txt"; echo >> "$OUT/result.txt"
res "k-c check_us 전체: $(grep -o 'check_us=[0-9]*' "$OUT/k1a_lines.txt" | tr '\n' ' ')"

st "checking k-d"
"$K1A" "${COMMON[@]}" "${KV[@]}" --k1a_margin_mib=100000 --prompt=Hello --seq_len=34 > "$OUT/kd_k1a.out" 2> "$OUT/kd_k1a.err"; e=$?
dec=$(grep -h '\[K1A\]' "$OUT/kd_k1a.err" | grep -o 'decision=[a-z]*' | head -1)
bytes=$(wc -c < "$OUT/kd_k1a.out")
res "k-d exit=$e(3 예상) $dec stdout_bytes=$bytes(0 예상)"
[ "$e" = 3 ] && [ "$dec" = "decision=reject" ] && [ "$bytes" = 0 ] || ok=0

if [ "$ok" = 1 ]; then st "done: PASS"; else st "done: FAIL(result.txt 확인)"; fi
