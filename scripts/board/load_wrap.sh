#!/usr/bin/env bash
# 부하를 건 상태에서 러너를 실행하는 감싸기.
# 사용: load_wrap.sh none            -- <러너> <인자...>
#       load_wrap.sh mem <need_mib> <target_avail_mib> -- <러너> <인자...>
#       load_wrap.sh cpu <n>         -- <러너> <인자...>
#       load_wrap.sh churn <need_mib> <target_avail_mib> <file> -- <러너> <인자...>   [11/27 E5] mem과 같게 잡은 뒤 <file>을 계속 읽어 페이지 캐시를 휘젓는다
#       load_wrap.sh mempin   <need_mib> <target_avail_mib> <load_cpus> <run_cpus> -- ...          [11/27 E5-B] mem + 부하는 load_cpus, 러너는 run_cpus에 묶음
#       load_wrap.sh churnpin <need_mib> <target_avail_mib> <file> <load_cpus> <run_cpus> -- ...   [11/27 E5-B] churn + 같은 CPU 묶기(CPU 경쟁을 빼고 캐시 휘젓기만 남기기)
#         cpus는 쉼표 목록(예: 0 / 1,2,3,4,5,6,7). 묶기는 os.sched_setaffinity, 러너는 exec 전에 이 셸에 걸어 그대로 물려받는다
# 부하를 띄우고 준비될 때까지 기다린 뒤 exec로 러너가 된다(pid가 같아 memory_monitor가 그대로 러너를 잰다).
# 부하 프로세스는 부모(=러너) pid가 사라지면 0.5 s 안에 스스로 끝난다. OOM 때는 부하가 먼저 죽도록 oom_score_adj=1000.
# 메모리 부하: 익명 메모리를 실제로 써서(페이지마다 쓰기) 잡는다. 양 = 지금 MemAvailable − need − target
set -euo pipefail
mode=$1; shift
case "$mode" in
  none) ;;
  mem)  need=$1 target=$2; shift 2 ;;
  cpu)  n=$1; shift ;;
  churn) need=$1 target=$2 cfile=$3; shift 3 ;;
  mempin) need=$1 target=$2 lcpus=$3 rcpus=$4; shift 4 ;;
  churnpin) need=$1 target=$2 cfile=$3 lcpus=$4 rcpus=$5; shift 5 ;;
  *) echo "load_wrap: 모르는 모드 $mode" >&2; exit 2 ;;
esac
[ "${1:-}" = "--" ] && shift
ready=$(mktemp)
holder() {  # $1 = 종류, $2 = 값, $3 = 휘저을 파일(churn만), $4 = 부하 CPU 목록(pin 모드만)
  python3 -I - "$1" "$2" "$$" "$ready" "${3:-}" "${4:-}" <<'PY' &
import os, sys, time
kind, val, parent, ready = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cfile = sys.argv[5] if len(sys.argv) > 5 else ''
lcpus = sys.argv[6] if len(sys.argv) > 6 else ''
if lcpus:
    os.sched_setaffinity(0, {int(c) for c in lcpus.split(',')})
try:
    open('/proc/self/oom_score_adj', 'w').write('1000')
except OSError:
    pass
def alive():
    return os.getppid() == parent
if kind in ('mem', 'churn'):
    chunk = 64 << 20
    blocks = []
    for _ in range(max(val, 0) // 64):
        b = bytearray(chunk)
        b[::4096] = b'\x01' * (chunk // 4096)   # 페이지마다 1바이트 써서 실제로 잡는다
        blocks.append(b)
    msg = f'held_mib={len(blocks) * 64}'
    if kind == 'churn':
        msg += f' churn={cfile}'
    if lcpus:
        msg += f' load_cpus={sorted(os.sched_getaffinity(0))}'
    open(ready, 'w').write(msg + '\n')
    passes = 0
    while alive():
        if kind == 'churn':   # 파일을 처음부터 끝까지 반복해서 읽는다(페이지 캐시 휘젓기)
            with open(cfile, 'rb', buffering=0) as f:
                while alive() and f.read(4 << 20):
                    pass
            passes += 1
        else:
            time.sleep(0.5)
else:  # cpu
    me, pids = os.getpid(), []
    for _ in range(val):
        pid = os.fork()
        if pid == 0:                      # 바쁜 루프. 감독(me)이 사라지면 끝
            while os.getppid() == me:
                pass
            os._exit(0)
        pids.append(pid)
    open(ready, 'w').write(f'cpu_workers={val}\n')
    while alive():
        time.sleep(0.5)
    for p in pids:
        try: os.kill(p, 9)
        except OSError: pass
PY
}
case "$mode" in
  mem)
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    hold=$(( avail - need - target ))
    echo "[load_wrap] MemAvailable ${avail} MiB, 러너 몫 ${need}, 목표 ${target} → 점유 ${hold} MiB" >&2
    holder mem "$hold" ;;
  cpu)
    echo "[load_wrap] CPU 바쁜 루프 ${n}개" >&2
    holder cpu "$n" ;;
  churn)
    [ -f "$cfile" ] || { echo "load_wrap: 파일 없음 $cfile" >&2; exit 2; }
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    hold=$(( avail - need - target ))
    echo "[load_wrap] MemAvailable ${avail} MiB, 러너 몫 ${need}, 목표 ${target} → 점유 ${hold} MiB + 휘젓기 $cfile" >&2
    holder churn "$hold" "$cfile" ;;
  mempin|churnpin)
    [ "$mode" = mempin ] || [ -f "$cfile" ] || { echo "load_wrap: 파일 없음 $cfile" >&2; exit 2; }
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    hold=$(( avail - need - target ))
    echo "[load_wrap] MemAvailable ${avail} MiB, 러너 몫 ${need}, 목표 ${target} → 점유 ${hold} MiB, 부하 CPU ${lcpus}, 러너 CPU ${rcpus}${cfile:+ + 휘젓기 $cfile}" >&2
    if [ "$mode" = mempin ]; then holder mem "$hold" "" "$lcpus"; else holder churn "$hold" "$cfile" "$lcpus"; fi
    python3 -I -c "import os,sys; os.sched_setaffinity(int(sys.argv[1]), {int(c) for c in sys.argv[2].split(',')})" "$$" "$rcpus"
    echo "[load_wrap] 러너 CPU 묶음: $(awk '/Cpus_allowed_list/{print $2}' /proc/$$/status)" >&2 ;;
esac
if [ "$mode" != none ]; then
  for _ in $(seq 1 600); do [ -s "$ready" ] && break; sleep 0.1; done
  echo "[load_wrap] 준비: $(cat "$ready") / MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB" >&2
fi
rm -f "$ready"
exec "$@"
