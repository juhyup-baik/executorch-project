#!/bin/bash
# 러너가 stdout에 토큰을 내보내는 시각을 기록하는 감싸기(꼬리 지연 p50/p95/p99용)
# 사용: tok_time.sh <기록 파일> -- <러너> <인자...>
# - stdbuf -o0으로 러너의 stdout 버퍼를 끄고 exec로 러너가 된다(pid 같음 → memory_monitor가 러너를 그대로 잰다)
# - stdout은 tok_stamp.py를 거쳐 원래 로그로 그대로 간다. 기록 파일 한 줄 = "<에포크 ns>\t<바이트 수>"(read 한 번)
# - 분석: scripts/analysis/token_latency.py (첫 토큰 시각 = 로그의 PyTorchObserver first_token_ms)
set -euo pipefail
out=$1; shift
[ "${1:-}" = "--" ] && shift
here=$(cd "$(dirname "$0")" && pwd)
exec stdbuf -o0 "$@" > >(exec python3 -I "$here/tok_stamp.py" "$out")
