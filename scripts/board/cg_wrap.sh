#!/bin/bash
# 메모리 상한(cgroup v2 MemoryMax)을 건 user scope 안에서 러너를 실행한다. sudo 없음
# 사용: cg_wrap.sh <MemoryMax MiB> -- <러너> <인자...>
# - systemd-run --scope는 등록 뒤 명령을 exec한다(pid 같음 → memory_monitor가 그대로 잰다)
# - MemorySwapMax=0: swap이 없는 보드지만 명시. 상한을 넘으면 그 scope 안에서만 OOM kill(SIGKILL → exit −9)
set -euo pipefail
max=$1; shift
[ "${1:-}" = "--" ] && shift
exec systemd-run --user --scope --quiet -p "MemoryMax=${max}M" -p MemorySwapMax=0 "$@"
