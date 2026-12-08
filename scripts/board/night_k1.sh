#!/bin/bash
# K1 밤 작업 (11/24): 사전 점검 → 빌드 → 정확성 검사(B.2) → 진단(B.3) → 판정
# exp.sh k1build가 tmux 'k1'에서 부른다. 결과: results/runs/<시각>_k1check/ (state, progress.log, result.txt, 실행별 출력)
# 기존 cmake-out·executorch_env는 건드리지 않는다(빌드는 build_cpu_k1.sh가 cmake-out-k1에만, 패치는 끝나면 원복)
set -uo pipefail
REPO=$HOME/thesis
OUT=$REPO/results/runs/$(date +%Y%m%d_%H%M%S)_k1check
mkdir -p "$OUT"; echo "$OUT" > "$REPO/results/runs/.k1_current"
st()  { echo "$1" > "$OUT/state"; echo "[$(date +%T)] $1" >> "$OUT/progress.log"; }
res() { echo "$1" >> "$OUT/result.txt"; }
ET=$HOME/my_project/executorch
OLD=$ET/cmake-out/examples/models/llama/llama_main
NEW=$ET/cmake-out-k1/examples/models/llama/llama_main
MD=$HOME/my_project/models/pte/Llama-3.2-1B-Instruct-8da4w-gptq
ARGS=(--tokenizer_path="$MD/tokenizer.json" --prompt=Hello --seq_len=34 --cpu_threads=8 --temperature=0)

st precheck
res "thp_enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
res "thp_defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null)"
grep -q MADV_NOHUGEPAGE "$REPO/patches/k1_lazy_planned_buffer.diff" && res "patch_nohugepage=yes" || res "patch_nohugepage=no"
for w in 2k 4k 8k; do [ -f "$MD/Llama-3.2-1B-Instruct-8da4w-gptq-$w.pte" ] || { st "failed: .pte 없음 $w"; exit 1; }; done

st building
t0=$(date +%s)
if ! bash "$REPO/scripts/board/build_cpu_k1.sh" > "$OUT/build.log" 2>&1; then
  tail -40 "$OUT/build.log" > "$OUT/build_tail.txt"; st "failed: build (build_tail.txt)"; exit 1
fi
res "build_s=$(( $(date +%s) - t0 ))"
grep -q "소스 원복 완료" "$OUT/build.log" && res "source_reverted=yes" || res "source_reverted=NO(직접 확인 필요)"
[ -x "$NEW" ] || { st "failed: 새 llama_main 없음"; exit 1; }

st checking
same_all=1
for w in 2k 4k 8k; do
  pte=$MD/Llama-3.2-1B-Instruct-8da4w-gptq-$w.pte
  for r in old new; do
    bin=$OLD; [ "$r" = new ] && bin=$NEW
    "$bin" --model_path="$pte" "${ARGS[@]}" > "$OUT/${w}_$r.out" 2> "$OUT/${w}_$r.err"
    res "${w}_$r exit=$?"
    sleep 20
  done
  if cmp -s "$OUT/${w}_old.out" "$OUT/${w}_new.out"; then
    res "${w} stdout=같음"
  else  # 시간 정보 줄을 빼고 한 번 더 비교
    f() { grep -v -E 'PyTorchObserver|[0-9]+(\.[0-9]+)? ?(ms|s|tok/s|tokens/s)\b' "$1"; }
    if cmp -s <(f "$OUT/${w}_old.out") <(f "$OUT/${w}_new.out"); then res "${w} stdout=시간 줄 빼면 같음"
    else res "${w} stdout=다름"; same_all=0; fi
  fi
  grep -h "RSS after loading model" "$OUT/${w}_old.err" "$OUT/${w}_new.err" 2>/dev/null | sed "s/^/${w} 참고 /" >> "$OUT/result.txt"
done

st diagnosing
for w in 2k 4k 8k; do
  ET_K1_DEBUG=1 "$NEW" --model_path="$MD/Llama-3.2-1B-Instruct-8da4w-gptq-$w.pte" "${ARGS[@]}" > "$OUT/${w}_debug.out" 2>&1
  grep '\[K1\]' "$OUT/${w}_debug.out" | sed "s/^/${w} /" >> "$OUT/k1_lines.txt"
  sleep 20
done
# 창마다 가장 큰 영역의 resident/size. 0.9 이상이면 로드 중에 전부 건드린 것 → K1 효과 없음(B.3 멈춤 조건)
verdict=$(python3 - "$OUT/k1_lines.txt" 2>>"$OUT/result.txt" <<'PY'
import re, sys
best = {}
for line in open(sys.argv[1]) if __import__('os').path.exists(sys.argv[1]) else []:
    m = re.match(r'(\S+) \[K1\] method=(\S+) buffer=(\d+) size=(\d+) resident=(\d+)', line)
    if m:
        w, size, resi = m.group(1), int(m.group(4)), int(m.group(5))
        if w not in best or size > best[w][0]:
            best[w] = (size, resi)
if not best:
    print('NOLINES'); sys.exit()
bad = []
for w, (s, r) in sorted(best.items()):
    print(f'{w} largest size={s/2**20:.2f}MiB resident={r/2**20:.2f}MiB ratio={r/s:.3f}', file=sys.stderr)
    if r / s >= 0.9:
        bad.append(w)
print('STOP' if bad else 'OK')
PY
)
res "k1_debug=$verdict"
if [ "$same_all" = 1 ] && [ "$verdict" = OK ]; then st "done: PASS"
elif [ "$same_all" = 0 ]; then st "done: FAIL(출력 다름)"
elif [ "$verdict" = STOP ]; then st "done: STOP(가장 큰 영역이 로드 직후 거의 다 상주)"
else st "done: CHECK($verdict)"; fi
