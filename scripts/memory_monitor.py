#!/usr/bin/env python3
"""프로세스·시스템·NPU(DMA-BUF) 메모리 CSV 로거 v2 (단위: KiB)

사용 예:
    python3 memory_monitor.py -o out.csv -i 0.1 --dmabuf-every 1 \
        --child-log out.log --meta out.meta.json ./runner -model_path a.pte

v2 변경 (2026-11-16)
  1. 좀비 0행 버그 수정: 끝났지만 아직 회수(wait)되지 않은 프로세스(좀비)는
     /proc/<pid>/status에 Vm* 줄이 없다. 예전엔 없는 값을 0으로 채워 0행이 찍혔다.
     → 그런 샘플은 기록하지 않는다.
  2. Elapsed_s(기준 시점부터 경과 초), Tag(BASELINE/RUN/AFTER/AFTER+1s) 열 추가.
     시스템 스냅샷 행의 프로세스 열은 0 대신 빈칸(그래프가 0으로 떨어지지 않게).
  3. /proc/meminfo에 Slab, SUnreclaim, KernelStack, PageTables 추가(커널 쪽 메모리).
  4. DMA-BUF 읽기 간격 분리(--dmabuf-every): 매 샘플마다 sudo 프로세스를 띄우면
     그 자체가 CPU·메모리 잡음이 된다. 읽지 않은 샘플은 빈칸, 읽기 실패는 -1.
  5. --thermal-zone(온도), --timeout(시간 초과 시 종료), --child-log(러너 출력 분리),
     --meta(종료 코드와 peak 3종을 JSON으로) 추가. 기본 간격 1.0초 → 0.1초.
v2.1 (2026-11-24): VmLck_KiB 열(mlock된 양), MinFlt/MajFlt 열(/proc/<pid>/stat의 누적 페이지 폴트 횟수) 추가.
     MajFlt = 디스크 I/O가 필요했던 폴트, MinFlt = 디스크 없이 해결된 폴트.
     IoRead_KiB 열(/proc/<pid>/io의 read_bytes = 실제로 저장장치에서 읽은 양) 추가. 미리 읽기(readahead) 때문에
     MajFlt는 콜드 비용을 과소평가한다(64 MiB를 다시 읽어도 MajFlt 1, 11/24 확인). 콜드 비교에는 IoRead를 쓴다.
     열은 맨 뒤에 붙였다.
v2.4 (2026-12-03, N2): 타깃이 메모리 상한이 걸린 cgroup(memory.max ≠ max, 예: cg_wrap.sh의 scope) 안에 있으면
     그 cgroup 값을 매 샘플 Cg_* 열로 남긴다(맨 뒤): memory.max·current·peak, memory.stat의 anon·file·file_mapped·
     unevictable·inactive_file·active_file, memory.events의 oom·oom_kill. 모니터는 cgroup 밖에서 읽으므로 상한에 영향 없음.
     상한 없는 실행은 빈칸. 타깃 종료 직후 한 번 더 읽어 meta의 cg_final에(scope가 이미 사라졌으면 null).
     죽기 직전의 oom_kill 증가는 마지막 샘플에 안 잡힐 수 있다 → cg_final 또는 커널 로그로 확인
v2.2 (2026-11-24): --dump-every/--dump-file: 지정 간격마다 DMA-BUF 객체 목록 전체(bufinfo), 타깃의 dma-buf fd 정보
     (/proc/<pid>/fdinfo, sudo 불필요), dmabuf 매핑(/proc/<pid>/maps)을 텍스트로 남긴다. 객체별 크기 분석(R5)용
"""
import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime

# /proc/[pid]/status 항목 (KiB)
STATUS_KEYS = ['VmSize', 'VmRSS', 'VmHWM', 'RssAnon', 'RssFile', 'RssShmem', 'VmLck']
# /proc/meminfo 항목 (KiB)
MEMINFO_KEYS = ['MemAvailable', 'CmaFree', 'Shmem', 'Slab', 'SUnreclaim', 'KernelStack', 'PageTables']
# [v2.4] cgroup 열: memory.stat 키(바이트 → KiB), memory.events 키(횟수)
CG_STAT_KEYS = ['anon', 'file', 'file_mapped', 'unevictable', 'inactive_file', 'active_file']
CG_EVENT_KEYS = ['oom', 'oom_kill']
CG_COLS = (['Cg_Max_KiB', 'Cg_Current_KiB', 'Cg_Peak_KiB']
           + ['Cg_' + ''.join(w.capitalize() for w in k.split('_')) + '_KiB' for k in CG_STAT_KEYS]
           + ['Cg_' + ''.join(w.capitalize() for w in k.split('_')) for k in CG_EVENT_KEYS])
# 이 명령으로 감싸면 PID가 타깃이 아니라 래퍼를 가리킨다.
# (env는 자기 자신을 타깃으로 바꿔치기(exec)하므로 PID가 같아 괜찮다)
WRAPPER_COMMANDS = {'sudo', 'sh', 'bash', 'zsh', 'time', 'nice', 'nohup', 'timeout', 'taskset', 'stdbuf'}

HEADER = (['Timestamp', 'Elapsed_s', 'Tag', 'PID']
          + [f'{k}_KiB' for k in STATUS_KEYS]
          + [f'Sys_{k}_KiB' for k in MEMINFO_KEYS]
          + ['DmaBuf_Objects', 'DmaBuf_KiB', 'Temp_C', 'MinFlt', 'MajFlt', 'IoRead_KiB']
          # [v2.3, 12/01 N6] CPU 사용량: 프로세스 utime+stime 누적 틱, 시스템 /proc/stat 누적 틱(바쁨, 전체). 틱률은 meta의 clk_tck
          + ['CpuTicks', 'SysCpuBusy', 'SysCpuTotal']
          + CG_COLS)  # [v2.4]


def get_proc_status(pid):
    """프로세스 메모리 지표(KiB). 프로세스가 없거나 좀비면 None."""
    found = {}
    state = ''
    try:
        with open(f'/proc/{pid}/status', 'r', encoding='utf-8') as f:
            for line in f:
                key, _, val = line.partition(':')
                if key == 'State':
                    state = val.strip()[:1]
                elif key in STATUS_KEYS:
                    found[key] = int(val.split()[0])
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        return None
    if state == 'Z' or 'VmRSS' not in found:  # [v2] 좀비 0행 방지
        return None
    out = {k: found.get(k, 0) for k in STATUS_KEYS}
    out['minflt'], out['majflt'] = get_faults(pid)
    out['io_read'] = get_io_read(pid)
    out['cpu_ticks'] = get_cpu_ticks(pid)
    return out


def get_cpu_ticks(pid):
    """[v2.3] /proc/<pid>/stat의 utime + stime(14·15번째, 틱 누적). 실패 시 ''."""
    try:
        with open(f'/proc/{pid}/stat', 'r') as f:
            rest = f.read().rsplit(')', 1)[1].split()
        return int(rest[11]) + int(rest[12])
    except (OSError, IndexError, ValueError):
        return ''


def cg_dir_of(pid):
    """[v2.4] 타깃의 cgroup v2 폴더. memory.max가 숫자(상한 있음)일 때만, 아니면 None.
    systemd-run --scope가 exec 전에 자기를 scope로 옮기므로 매 샘플 다시 읽는다(파일 하나, 가벼움)."""
    try:
        with open(f'/proc/{pid}/cgroup') as f:
            path = next((l.strip()[3:] for l in f if l.startswith('0::')), None)
        if not path:
            return None
        d = '/sys/fs/cgroup' + path
        with open(d + '/memory.max') as f:
            return d if f.read().strip() != 'max' else None
    except (OSError, ValueError):
        return None


def read_cg(d):
    """[v2.4] cgroup 폴더 d의 값 dict(KiB, 이벤트는 횟수). 폴더가 없으면 None."""
    if not d:
        return None
    def num(name):
        with open(f'{d}/{name}') as f:
            v = f.read().strip()
        return '' if v == 'max' else int(v) // 1024
    try:
        out = {'Cg_Max_KiB': num('memory.max'), 'Cg_Current_KiB': num('memory.current')}
        try:
            out['Cg_Peak_KiB'] = num('memory.peak')
        except OSError:
            out['Cg_Peak_KiB'] = ''
        kv = {}
        for name in ('memory.stat', 'memory.events'):
            with open(f'{d}/{name}') as f:
                for line in f:
                    k, _, v = line.partition(' ')
                    kv[k] = int(v)
    except (OSError, ValueError):
        return None
    for k, col in zip(CG_STAT_KEYS, CG_COLS[3:3 + len(CG_STAT_KEYS)]):
        out[col] = kv[k] // 1024 if k in kv else ''
    for k, col in zip(CG_EVENT_KEYS, CG_COLS[3 + len(CG_STAT_KEYS):]):
        out[col] = kv.get(k, '')
    return out


def get_sys_cpu():
    """[v2.3] /proc/stat 첫 줄(cpu 합계) → (바쁨 틱, 전체 틱). 바쁨 = 전체 − idle − iowait. 실패 시 ('', '')."""
    try:
        with open('/proc/stat', 'r') as f:
            v = [int(x) for x in f.readline().split()[1:]]
        total = sum(v[:8])
        return total - v[3] - v[4], total
    except (OSError, IndexError, ValueError):
        return '', ''


def get_io_read(pid):
    """[v2.1] /proc/<pid>/io의 read_bytes(저장장치에서 실제로 읽은 바이트, 누적) → KiB. 실패 시 ''."""
    try:
        with open(f'/proc/{pid}/io', 'r') as f:
            for line in f:
                if line.startswith('read_bytes:'):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError):
        pass
    return ''


def get_faults(pid):
    """[v2.1] /proc/<pid>/stat의 누적 minflt(10번째), majflt(12번째). 읽기 실패 시 ('', '').
    2번째 필드(comm)에 공백·괄호가 들어갈 수 있어 마지막 ')' 뒤부터 센다."""
    try:
        with open(f'/proc/{pid}/stat', 'r') as f:
            rest = f.read().rsplit(')', 1)[1].split()
        return int(rest[7]), int(rest[9])
    except (OSError, IndexError, ValueError):
        return '', ''


def get_sys_meminfo():
    """/proc/meminfo 값(KiB). 커널에 없는 항목은 None(→ CSV 빈칸)."""
    info = {k: None for k in MEMINFO_KEYS}
    try:
        with open('/proc/meminfo', 'r', encoding='utf-8') as f:
            for line in f:
                key, _, val = line.partition(':')
                if key in info:
                    info[key] = int(val.split()[0])
    except OSError:
        pass
    return info


def get_dmabuf_info():
    """bufinfo의 Total 줄에서 (객체 수, KiB). 실패 시 (-1, -1)."""
    try:
        out = subprocess.check_output(
            ['sudo', '-n', 'cat', '/sys/kernel/debug/dma_buf/bufinfo'],
            text=True, stderr=subprocess.DEVNULL,
        )
        m = re.search(r'Total\s+(\d+)\s+objects,\s+(\d+)\s+bytes', out)
        if m:
            return int(m.group(1)), int(m.group(2)) // 1024
    except Exception:
        pass
    return -1, -1


def write_dump(path, pid, elapsed):
    """[v2.2] DMA-BUF 객체별 기록 한 묶음을 파일 끝에 붙인다. 실패한 부분은 '(읽기 실패)'로 남기고 계속한다."""
    parts = ['===== DUMP t=%.3f pid=%d %s' % (elapsed, pid, now_str())]
    try:
        parts.append('--- bufinfo')
        parts.append(subprocess.check_output(['sudo', '-n', 'cat', '/sys/kernel/debug/dma_buf/bufinfo'],
                                             text=True, stderr=subprocess.DEVNULL))
    except Exception as e:
        parts.append('(읽기 실패) %r' % (e,))
    parts.append('--- fdinfo')
    try:
        for fd in sorted(os.listdir(f'/proc/{pid}/fd'), key=lambda x: int(x)):
            try:
                link = os.readlink(f'/proc/{pid}/fd/{fd}')
            except OSError:
                continue
            if 'dmabuf' in link or 'dma_buf' in link:
                try:
                    info = open(f'/proc/{pid}/fdinfo/{fd}').read().strip().replace('\n', ' | ')
                except OSError:
                    info = '(읽기 실패)'
                parts.append('fd %s %s %s' % (fd, link, info))
    except OSError as e:
        parts.append('(읽기 실패) %r' % (e,))
    parts.append('--- maps(dmabuf)')
    try:
        parts += [l.rstrip() for l in open(f'/proc/{pid}/maps') if 'dmabuf' in l or 'dma_buf' in l]
    except OSError as e:
        parts.append('(읽기 실패) %r' % (e,))
    with open(path, 'a', encoding='utf-8') as f:
        f.write('\n'.join(parts) + '\n')


def signal_child(pid, sig):
    """[v2] Popen.terminate()는 내부에서 poll()로 자식을 먼저 회수(reap)해 버려서
    뒤의 os.wait4가 '자식 없음' 오류로 죽는다(AFTER 행·meta 유실). 그래서 os.kill을 직접 쓴다."""
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass


def read_temp(paths):
    """온도 파일(밀리°C) 여러 개 중 최댓값(°C). 경로가 없으면 None."""
    vals = []
    for p in paths:
        try:
            with open(p) as f:
                vals.append(int(f.read().strip()) / 1000.0)
        except (OSError, ValueError):
            pass
    return round(max(vals), 1) if vals else None


def now_str():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]


def fmt(v):
    return 'N/A' if v is None else f'{v:,}'


def write_row(writer, f, t0, tag, pid, proc, sysm, dma, temp, cg=None):
    proc_vals = [proc[k] for k in STATUS_KEYS] if proc else [''] * len(STATUS_KEYS)
    sys_vals = ['' if sysm[k] is None else sysm[k] for k in MEMINFO_KEYS]
    dma_vals = ['', ''] if dma is None else list(dma)
    flt_vals = [proc['minflt'], proc['majflt'], proc['io_read']] if proc else ['', '', '']
    cpu_vals = [proc['cpu_ticks'] if proc else ''] + list(get_sys_cpu())
    cg_vals = [cg[c] for c in CG_COLS] if cg else [''] * len(CG_COLS)  # [v2.4]
    writer.writerow([now_str(), f'{time.monotonic() - t0:.3f}', tag, pid]
                    + proc_vals + sys_vals + dma_vals + ['' if temp is None else temp] + flt_vals + cpu_vals + cg_vals)
    f.flush()


def snapshot(writer, f, t0, tag, args):
    """실행 전(BASELINE)·종료 직후(AFTER)·1초 뒤(AFTER+1s) 시스템 상태. PID는 0."""
    sysm = get_sys_meminfo()
    dma = get_dmabuf_info() if args.dmabuf_every >= 0 else None
    temp = read_temp(args.thermal_zone)
    write_row(writer, f, t0, tag, 0, None, sysm, dma, temp)
    dma_s = 'N/A' if dma is None or dma[1] < 0 else f'{dma[1]:,} KiB ({dma[0]} objs)'
    print(f"[{tag:<8}] Avail: {fmt(sysm['MemAvailable'])} | CMA: {fmt(sysm['CmaFree'])} | "
          f"Slab: {fmt(sysm['Slab'])} | DmaBuf: {dma_s} | Temp: {temp}", flush=True)


def main():
    p = argparse.ArgumentParser(description='프로세스/시스템/NPU(DMA-BUF) 메모리 CSV 로거 v2 (단위: KiB)')
    p.add_argument('-o', '--output', default='mem_log.csv', help='CSV 경로(항상 새로 씀)')
    p.add_argument('-i', '--interval', type=float, default=0.1,
                   help='샘플링 간격(초). 화면 출력은 이와 별개로 약 1초마다')
    p.add_argument('--dmabuf-every', type=float, default=1.0,
                   help='DMA-BUF 읽기 간격(초). 0=매 샘플, 음수=읽지 않음')
    p.add_argument('--thermal-zone', action='append', default=[],
                   help='온도 파일 경로. 여러 번 주면 최댓값 기록')
    p.add_argument('--timeout', type=float, default=0, help='이 시간(초)을 넘기면 타깃 종료. 0=무제한')
    p.add_argument('--child-log', default=None, help='타깃의 stdout/stderr를 저장할 파일')
    p.add_argument('--meta', default=None, help='종료 코드·peak 값을 저장할 JSON 파일')
    p.add_argument('--dump-every', type=float, default=0, help='DMA-BUF 객체 목록 전체를 남길 간격(초). 0=안 함')
    p.add_argument('--dump-file', default=None, help='객체 목록을 붙일 텍스트 파일(--dump-every와 함께)')
    p.add_argument('command', nargs=argparse.REMAINDER, help='실행할 명령어와 인자')
    args = p.parse_args()

    if not args.command:
        p.error('실행할 명령어를 입력해주세요.')
    first = os.path.basename(args.command[0])
    if first in WRAPPER_COMMANDS:
        sys.exit(f"[Error] 명령어가 '{first}'로 시작합니다. 래퍼의 PID를 재게 됩니다. "
                 f"환경변수는 'env VAR=val ./runner' 형태나 실행기 쪽에서 넘기세요.")

    interval = args.interval
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    max_rss = max_af = last_hwm = max_lck = 0
    sample_count = 0
    rusage = None
    exit_code = None
    timed_out = interrupted = False
    kill_at = None

    with open(args.output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        print(f"[실행 준비] {' '.join(args.command)} | 간격 {interval}s | DMA-BUF {args.dmabuf_every}s | {args.output}")
        print('-' * 95)

        t0 = time.monotonic()
        snapshot(writer, f, t0, 'BASELINE', args)

        child_out = open(args.child_log, 'w') if args.child_log else None
        start_wall = datetime.now().isoformat(timespec='seconds')
        t_start = time.monotonic()
        process = subprocess.Popen(args.command, stdout=child_out,
                                   stderr=subprocess.STDOUT if child_out else None)
        pid = process.pid
        print(f'[모니터링] 타깃 PID {pid}', flush=True)

        print_every = max(1, round(1.0 / interval))
        cg_dir, cg_last, cg_final, cg_max_cur, cg_max_unev = None, None, None, 0, 0  # [v2.4]
        last_dma_t = float('-inf')
        last_dump_t = float('-inf')
        try:
            while True:
                loop_start = time.monotonic()
                mem = get_proc_status(pid)
                if mem is not None:
                    sysm = get_sys_meminfo()
                    dma = None
                    if args.dump_every > 0 and args.dump_file and loop_start - last_dump_t >= args.dump_every:
                        write_dump(args.dump_file, pid, loop_start - t_start)
                        last_dump_t = loop_start
                    if args.dmabuf_every >= 0 and loop_start - last_dma_t >= args.dmabuf_every:
                        dma = get_dmabuf_info()
                        last_dma_t = loop_start
                    temp = read_temp(args.thermal_zone)
                    cg_now = cg_dir_of(pid)
                    cg_dir = cg_now or cg_dir  # [v2.4] 마지막으로 본 상한 cgroup을 기억(종료 뒤 읽기용)
                    cg = read_cg(cg_now)
                    write_row(writer, f, t0, 'RUN', pid, mem, sysm, dma, temp, cg)
                    if cg:
                        cg_max_cur = max(cg_max_cur, cg['Cg_Current_KiB'])
                        cg_max_unev = max(cg_max_unev, cg['Cg_Unevictable_KiB'] or 0)
                        cg_last = cg

                    max_rss = max(max_rss, mem['VmRSS'])
                    max_af = max(max_af, mem['RssAnon'] + mem['RssFile'])
                    max_lck = max(max_lck, mem['VmLck'])
                    last_hwm = mem['VmHWM']
                    sample_count += 1
                    if sample_count == 1 or sample_count % print_every == 0:
                        print(f"[#{sample_count:05d}] {loop_start - t_start:7.1f}s | RSS {mem['VmRSS']:,} "
                              f"(Anon {mem['RssAnon']:,}, File {mem['RssFile']:,}) | "
                              f"Avail {fmt(sysm['MemAvailable'])} | Temp {temp}", flush=True)

                waited, status, ru = os.wait4(pid, os.WNOHANG)
                if waited == pid:
                    cg_final = read_cg(cg_dir)  # [v2.4] scope가 아직 남아 있으면 종료 직후 값(oom_kill 포함)
                    rusage = ru
                    exit_code = os.waitstatus_to_exitcode(status)
                    process.returncode = exit_code
                    break

                if args.timeout > 0 and not timed_out and loop_start - t_start > args.timeout:
                    print(f'[시간 초과] {args.timeout}s 경과 → SIGTERM', flush=True)
                    timed_out = True
                    signal_child(pid, signal.SIGTERM)
                    kill_at = loop_start + 10
                if kill_at is not None and loop_start > kill_at:
                    signal_child(pid, signal.SIGKILL)
                    kill_at = None

                time.sleep(max(0.0, interval - (time.monotonic() - loop_start)))
        except KeyboardInterrupt:
            print('\n[중지] Ctrl-C → 타깃 종료', flush=True)
            interrupted = True
            signal_child(pid, signal.SIGTERM)
            _, status, rusage = os.wait4(pid, 0)
            exit_code = os.waitstatus_to_exitcode(status)
            process.returncode = exit_code

        duration = time.monotonic() - t_start
        if child_out:
            child_out.close()

        snapshot(writer, f, t0, 'AFTER', args)
        time.sleep(1.0)  # 지연 해제 확인
        snapshot(writer, f, t0, 'AFTER+1s', args)

    meta = {
        'clk_tck': os.sysconf('SC_CLK_TCK'),  # [v2.3] CpuTicks 단위(보통 100/s)
        'command': args.command, 'start': start_wall, 'duration_s': round(duration, 3),
        'exit_code': exit_code, 'timed_out': timed_out, 'interrupted': interrupted,
        'interval_s': interval, 'dmabuf_every_s': args.dmabuf_every, 'samples': sample_count,
        'max_sampled_vmrss_kib': max_rss, 'max_sampled_anon_plus_file_kib': max_af,
        'max_sampled_vmlck_kib': max_lck,
        'last_vmhwm_kib': last_hwm, 'ru_maxrss_kib': rusage.ru_maxrss if rusage else None,
        # [v2.4] 상한 cgroup(없으면 null)
        'cg_dir': cg_dir, 'max_sampled_cg_current_kib': cg_max_cur if cg_dir else None,
        'max_sampled_cg_unevictable_kib': cg_max_unev if cg_dir else None,
        'cg_last_sample': cg_last, 'cg_final': cg_final,
    }
    if args.meta:
        with open(args.meta, 'w', encoding='utf-8') as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=1)

    print('-' * 95)
    print(f'[완료] exit {exit_code} | 시간초과 {timed_out} | 샘플 {sample_count}개(+기준행 3) | {duration:.1f}s')
    print('[Peak 교차 확인 (KiB)]')
    print(f'  1. 샘플링된 최대 VmRSS : {max_rss:,}')
    print(f'  2. 마지막 VmHWM        : {last_hwm:,}')
    print(f"  3. 커널 ru_maxrss      : {fmt(meta['ru_maxrss_kib'])}")
    sys.exit(0 if exit_code == 0 and not timed_out else 1)


if __name__ == '__main__':
    main()
