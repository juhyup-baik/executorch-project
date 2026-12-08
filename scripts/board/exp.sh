#!/bin/bash
# 맥의 Claude Code가 SSH로 부르는 보드 쪽 유일한 진입점 (2026-11-16)
#   ssh rubik thesis/scripts/board/exp.sh <명령>
#   preflight               실험 전 보드 상태 점검(읽기만)
#   check <x.toml> [옵션]   git pull → 검사와 실행 계획만 출력(실행하지 않음)
#   launch <x.toml> [옵션]  git pull → dry-run 검사 → tmux 세션 'exp'에서 실행(SSH가 끊겨도 계속)
#   status                  현재/마지막 실험 진행 상황
#   wait [초]               실험이 끝나거나 초가 지날 때까지 진행 기록 표시(기본 540)
#   abort                   실행 중인 실험에 Ctrl-C (그 실행의 AFTER 기록·meta는 남김)
#   list                    최근 결과 폴더
#   files                   npu_run·models 아래 .pte 목록(크기, 경로). 파일 이름 확인용, 읽기만
#   diag                    NPU 진단(남은 러너, MemAvailable, DMA-BUF 합계, fastrpc 커널 로그, 장치 파일). 읽기만, results/runs/diag_<시각>.txt에도 저장
#   k1build                 실험이 없을 때만 git pull → tmux 'k1'에서 night_k1.sh(K1 빌드·정확성 검사·진단)
#   k1abuild                실험이 없을 때만 git pull → tmux 'k1'에서 night_k1a.sh(K1A 빌드·정확성 검사 J절)
#   k1status / k1wait [초]  K1·K1A 작업 상태 / 끝나거나 초가 지날 때까지 기다린 뒤 상태(기본 540)
#   hwinfo                  메모리 종류 등 하드웨어 정보(읽기만, sudo 없음)
#   cgcheck                 user scope cgroup(MemoryMax) 사용 가능 여부와 exec 시 pid 유지 확인(실험이 없을 때만)
set -uo pipefail
REPO="$HOME/thesis"; RUNS="$REPO/results/runs"; CUR="$RUNS/.current"; SESSION=exp
cd "$REPO" || exit 1
running() { tmux has-session -t "$SESSION" 2>/dev/null; }
load_cur() { dir=""; pid=""; state="없음"; [ -f "$CUR" ] && source "$CUR"; }

case "${1:-}" in
preflight)
  echo "== git";        git log --oneline -1; git status --short | head -5
  echo "== 실험";       running && echo "실행 중 (tmux $SESSION)" || echo "없음"
  echo "== load";       cat /proc/loadavg
  echo "== mem(MiB)";   free -m | head -2
  echo "== 온도 최댓값(°C)"
  cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1 | awk '{printf "%.1f\n", $1/1000}'
  echo "== Claude Code(비어 있어야 함)"; pgrep -a claude || echo "없음"
  echo "== CPU 상위";   ps -eo pid,comm,%cpu,rss --sort=-%cpu | head -6
  echo "== bufinfo";    sudo -n cat /sys/kernel/debug/dma_buf/bufinfo 2>/dev/null | tail -1 || echo "읽기 실패"
  ;;
check)
  shift; exp="${1:?사용: check experiments/<이름>.toml [옵션]}"; shift
  git pull --ff-only || { echo "git pull 실패"; exit 1; }
  python3 scripts/board/run_experiment.py "$exp" "$@" --dry-run
  ;;
launch)
  shift; exp="${1:?사용: launch experiments/<이름>.toml [옵션]}"; shift
  running && { echo "이미 실험 실행 중 → status 확인"; exit 1; }
  git pull --ff-only || { echo "git pull 실패"; exit 1; }
  python3 scripts/board/run_experiment.py "$exp" "$@" --dry-run || exit 1
  mkdir -p "$RUNS"
  tmux new-session -d -s "$SESSION" \
    "python3 scripts/board/run_experiment.py $(printf '%q ' "$exp" "$@") > $RUNS/driver_last.log 2>&1"
  sleep 3; load_cur; echo "시작: $dir (state=$state)"
  ;;
diag)
  mkdir -p "$RUNS"; out="$RUNS/diag_$(date +%Y%m%d_%H%M%S).txt"
  python3 -c "import sys; sys.path.insert(0, 'scripts/board'); import run_experiment as r; r.collect_diag('$out', 'exp.sh diag')" \
    && cat "$out" && echo "저장: $out"
  ;;
status)
  load_cur; echo "state=$state  dir=$dir"; running && echo "(tmux $SESSION 살아 있음)"
  if [ -n "$dir" ]; then tail -n 8 "$dir/progress.log" 2>/dev/null; echo; tail -n 5 "$dir/runs.tsv" 2>/dev/null; fi
  ;;
wait)
  N="${2:-540}"; load_cur
  if [ "$state" != running ] || ! kill -0 "$pid" 2>/dev/null; then
    echo "state=$state"; tail -n 5 "$dir/progress.log" 2>/dev/null; exit 0
  fi
  # 프로세스를 하나만 띄워 두고 기다린다(반복 접속은 그 자체가 메모리 잡음)
  timeout "$N" tail -n 3 -f --pid="$pid" "$dir/progress.log"
  load_cur; echo "state=$state"
  ;;
abort)
  if running; then tmux send-keys -t "$SESSION" C-c; echo "Ctrl-C 보냄 → status로 확인"; else echo "실행 중인 실험 없음"; fi
  ;;
list)
  ls -1t "$RUNS" 2>/dev/null | head -10
  ;;
files)
  find -L "$HOME/my_project/npu_run" "$HOME/my_project/models" -name '*.pte' -printf '%s\t%p\n' 2>/dev/null | sort -k2
  ;;
k1build)
  running && { echo "실험 실행 중 → 끝난 뒤에"; exit 1; }
  tmux has-session -t k1 2>/dev/null && { echo "K1 작업 이미 실행 중 → k1status"; exit 1; }
  pgrep -f run_experiment.py >/dev/null && { echo "실행기 프로세스가 남아 있음"; exit 1; }
  git pull --ff-only || { echo "git pull 실패"; exit 1; }
  tmux new-session -d -s k1 "bash scripts/board/night_k1.sh"
  sleep 3; echo "시작: $(cat "$RUNS/.k1_current" 2>/dev/null)"
  ;;
k1abuild)
  running && { echo "실험 실행 중 → 끝난 뒤에"; exit 1; }
  tmux has-session -t k1 2>/dev/null && { echo "K1 작업 이미 실행 중 → k1status"; exit 1; }
  pgrep -f run_experiment.py >/dev/null && { echo "실행기 프로세스가 남아 있음"; exit 1; }
  git pull --ff-only || { echo "git pull 실패"; exit 1; }
  tmux new-session -d -s k1 "bash scripts/board/night_k1a.sh"
  sleep 3; echo "시작: $(cat "$RUNS/.k1_current" 2>/dev/null)"
  ;;
k1status|k1wait)
  if [ "$1" = k1wait ]; then
    end=$(( SECONDS + ${2:-540} ))
    while tmux has-session -t k1 2>/dev/null && [ $SECONDS -lt $end ]; do sleep 30; done
  fi
  d=$(cat "$RUNS/.k1_current" 2>/dev/null); echo "dir=$d"
  tmux has-session -t k1 2>/dev/null && echo "(tmux k1 살아 있음)"
  [ -n "$d" ] && { echo "state=$(cat "$d/state" 2>/dev/null)"; tail -n 5 "$d/progress.log" 2>/dev/null; echo "--- result.txt"; cat "$d/result.txt" 2>/dev/null; }
  ;;
hwinfo)
  echo "== device-tree memory"; for f in /proc/device-tree/memory*/device_type /proc/device-tree/memory*/name; do [ -r "$f" ] && echo "$f: $(tr -d '\0' < "$f")"; done
  echo "== ddr 관련 compatible"; grep -l -i -a ddr /proc/device-tree/*/compatible 2>/dev/null | head -5 | while read -r f; do echo "$f: $(tr '\0' ' ' < "$f")"; done
  echo "== meminfo"; head -3 /proc/meminfo
  echo "== cpu"; lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)|MHz' || grep -m3 -E 'CPU part|processor' /proc/cpuinfo
  ;;
cgcheck)
  running && { echo "실험 실행 중 → 끝난 뒤에"; exit 1; }
  systemd-run --user --scope --quiet -p MemoryMax=500M true && echo CGROUP_OK || echo "CGROUP_FAIL(user scope 불가 → N2는 대체안 3-3)"
  bash -c 'echo "outer pid $$"; exec systemd-run --user --scope --quiet -p MemoryMax=500M bash -c "echo inner pid \$\$; cat /proc/self/cgroup"' 2>&1
  ;;
*)
  sed -n '2,16p' "$REPO/scripts/board/exp.sh"; exit 1
  ;;
esac
