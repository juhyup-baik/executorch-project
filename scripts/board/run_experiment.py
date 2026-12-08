#!/usr/bin/env python3
"""보드 전용 실험 실행기 (2026-11-16)

    python3 scripts/board/run_experiment.py experiments/<이름>.toml \
        [--repeats N] [--only '패턴,패턴'] [--smoke] [--dry-run] [--allow-dirty]

보통은 맥의 Claude Code가 `ssh rubik thesis/scripts/board/exp.sh launch ...`로 부르고,
이 스크립트는 보드의 tmux 세션 안에서 돈다(SSH가 끊겨도 실험은 계속).

결과: ~/thesis/results/runs/<YYYYMMDD_HHMMSS>_<이름>/
    env.txt / files.tsv / plan.tsv  실행 전 환경 기록
    runs.tsv                        실행 1회 = 1줄 (exit, 시간, 온도, peak)
    progress.log                    진행 기록
    <조건>_<태그>.csv / .log / .meta.json / .mon.log
    태그: w0 = 워밍업(통계 제외), r1..rN = 본 측정, s1 = 스모크(--smoke)
    experiment.json                 조건·예측([[expect]]) 목록 (맥의 summarize.py가 읽음)
"""
import argparse
import fnmatch
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit('Python 3.11 이상 필요(tomllib). 보드의 /usr/bin/python3(3.12)로 실행하세요.')
import tomllib  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BOARD_CFG = REPO / 'scripts' / 'board' / 'board.toml'
MONITOR = REPO / 'scripts' / 'memory_monitor.py'
RUNS_DIR = REPO / 'results' / 'runs'
CURRENT = RUNS_DIR / '.current'
SHA_CACHE = Path.home() / '.cache' / 'thesis_sha256.json'

# 실험 중 같이 돌면 안 되는 프로세스. /proc/<pid>/comm은 15자에서 잘린다.
HEAVY_COMMS = {'cc1plus', 'cc1', 'ninja', 'make', 'cmake', 'ld', 'ld.lld', 'apt', 'apt-get',
               'dpkg', 'scp', 'rsync', 'sha256sum', 'qnn_llama_runne', 'qnn_executor_ru',
               'llama_main', 'llama-cli', 'llama-bench', 'llama-completio',
               'claude', 'node'}  # 보드에서 Claude Code가 켜져 있으면 RAM·CPU 오염


# ---------- 설정 읽기 ----------
class _Keep(dict):
    def __missing__(self, key):  # 모르는 이름은 '{이름}' 그대로 둔다(예: 실행 시점에 정해지는 {out})
        return '{' + key + '}'


def fill(text, vars_):
    """'{이름}' 치환을 바뀌지 않을 때까지 반복(중첩 허용)한 뒤 '~'를 확장."""
    s = str(text)
    for _ in range(6):
        new = s.format_map(_Keep(vars_))
        if new == s:
            break
        s = new
    return os.path.expanduser(s)


def load_board():
    cfg = tomllib.loads(BOARD_CFG.read_text())
    v = {'home': str(Path.home()), 'repo': str(REPO)}
    for k, val in cfg.get('paths', {}).items():
        v[k] = fill(val, v)
    runners = {k: fill(val, v) for k, val in cfg.get('runners', {}).items()}
    envs = {n: {k: fill(val, v) for k, val in d.items()} for n, d in cfg.get('env', {}).items()}
    return cfg, v, runners, envs


def expand_conditions(exp, base_vars):
    vars_ = dict(base_vars)
    for k, val in exp.get('vars', {}).items():
        vars_[k] = fill(val, vars_)
    conds = []
    if exp.get('control', 0):
        conds.append(dict(name='control', runner='sleep', args=[str(exp.get('control_s', 15))],
                          files=[], evict=[], env=None, cwd=None, warmup=False, concurrent=1, stagger_s=0, dump_every=0,
                min_avail_mib=0,
                          repeats=int(exp['control']), timeout_s=120, is_control=True))
    for c in exp.get('conditions', []):
        sweep = c.get('sweep', {})
        keys = list(sweep)
        for combo in itertools.product(*[sweep[k] for k in keys]):  # sweep이 없으면 1번
            cv = dict(vars_)
            cv.update({k: str(x) for k, x in zip(keys, combo)})
            for k, val in c.get('vars', {}).items():
                cv[k] = fill(val, cv)
            conds.append(dict(
                name=fill(c['name'], cv), runner=c['runner'],
                args=[fill(a, cv) for a in c.get('args', [])],
                files=[fill(x, cv) for x in c.get('files', [])],
                evict=[fill(x, cv) for x in c.get('evict', [])],
                concurrent=int(c.get('concurrent', 1)), stagger_s=float(c.get('stagger_s', 3)),
                dump_every=float(c.get('dump_every', 0)),
                min_avail_mib=float(c.get('min_avail_mib', 0)),
                env=c.get('env'), cwd=fill(c['cwd'], cv) if c.get('cwd') else None,
                warmup=c.get('warmup', exp.get('warmup', True)),
                repeats=int(c.get('repeats', exp.get('repeats', 3))),
                timeout_s=c.get('timeout_s', exp.get('timeout_s', 900)), is_control=False))
    return conds


def build_plan(conds, order):
    plan = []
    if order == 'block':
        for c in conds:
            if c['warmup']:
                plan.append((c, 'w0'))
            plan += [(c, f'r{i}') for i in range(1, c['repeats'] + 1)]
    elif order == 'interleave':
        plan += [(c, 'w0') for c in conds if c['warmup']]
        for i in range(1, max(c['repeats'] for c in conds) + 1):
            k = (i - 1) % len(conds)  # 반복마다 시작 조건을 돌려서 순서 효과를 분산
            plan += [(c, f'r{i}') for c in conds[k:] + conds[:k] if i <= c['repeats']]
    else:
        sys.exit(f"order는 'block' 또는 'interleave': {order}")
    return plan


def validate(conds, runners, envs):
    problems = []
    for c in conds:
        rp = runners.get(c['runner'], os.path.expanduser(c['runner']))
        c['runner_path'] = rp
        if not (os.path.isfile(rp) and os.access(rp, os.X_OK)):
            problems.append(f"[{c['name']}] 러너 없음/실행 불가: {rp}")
        for f in c['files'] + c['evict']:
            if not os.path.exists(f):
                problems.append(f"[{c['name']}] 파일 없음: {f}")
        if c['cwd'] and not os.path.isdir(c['cwd']):
            problems.append(f"[{c['name']}] cwd 없음: {c['cwd']}")
        if c['env'] and c['env'] not in envs:
            problems.append(f"[{c['name']}] board.toml에 [env.{c['env']}] 없음")
        for a in c['args'] + c['files']:
            left = a.replace('{out}', '')
            if '{' in left and '}' in left:
                problems.append(f"[{c['name']}] 치환 안 된 이름: {a}")
    names = [c['name'] for c in conds]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        problems.append(f'조건 이름 중복: {sorted(dup)}')
    return problems


# ---------- 보드 상태 ----------
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def git(repo, *a):
    r = subprocess.run(['git', '-C', str(repo), *a], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else f'(git 실패: {r.stderr.strip()[:80]})'


def thermal_paths(types):
    out = []
    for z in sorted(Path('/sys/class/thermal').glob('thermal_zone*')):
        try:
            t = (z / 'type').read_text().strip()
        except OSError:
            continue
        if not types or t in types:
            out.append((str(z / 'temp'), t))
    return out


def temp_c(paths):
    vals = []
    for p, _ in paths:
        try:
            vals.append(int(Path(p).read_text().strip()) / 1000.0)
        except (OSError, ValueError):
            pass
    return round(max(vals), 1) if vals else float('nan')


def cached_kib(path):
    """[11/24 수정] 파일 중 페이지 캐시에 올라 있는 양(KiB). 커널 mincore()를 ctypes로 직접 부른다.
    보드에 fincore 명령이 없어(11/24 책임자 보고) 외부 명령에 기대지 않는다. 실패하면 -1."""
    import ctypes
    import mmap
    try:
        size = os.path.getsize(path)
        if size == 0:
            return 0
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        page = os.sysconf('SC_PAGE_SIZE')
        npages = (size + page - 1) // page
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                return -1
            try:
                vec = (ctypes.c_ubyte * npages)()
                if libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                    return -1
                return sum(b & 1 for b in vec) * page // 1024
            finally:
                libc.munmap(ctypes.c_void_p(addr), size)   # 매핑만 할 뿐 페이지를 읽지 않으므로 캐시를 채우지 않는다
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        return -1


def evict_cache(paths):
    """[11/24] 콜드 측정: 파일을 페이지 캐시에서 내린다(posix_fadvise DONTNEED, 일반 사용자로 가능, sudo 없음).
    다른 프로세스가 매핑 중인 페이지는 남는다. 남은 캐시 양(KiB)을 돌려준다(잴 수 없으면 -1).
    재는 데 실패해도 예외를 내지 않는다(실행은 계속, runs.tsv에 -1로 남음)."""
    left = 0
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        k = cached_kib(p)
        if k < 0:
            return -1
        left += k
    return left


def uptime_s():
    try:
        return round(float(Path('/proc/uptime').read_text().split()[0]))
    except (OSError, ValueError, IndexError):
        return ''


def mem_available_mib():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return float('nan')


DIAG_CMDS = [  # [11/24 R7] 읽기만 하는 진단. sudo는 bufinfo 하나만
    ('uptime', 'cat /proc/uptime'),
    ('러너 프로세스', "ps -eo pid,etimes,rss,stat,cmd | grep -E 'qnn_llama_runner|qnn_executor_runner|llama_main' | grep -v grep"
                     " || echo '(러너 프로세스 없음)'"),
    ('fastrpc 장치를 연 프로세스(같은 사용자만 보임)',
     "for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q -E 'fastrpc|adsprpc' && echo \"$(basename $p) $(cat $p/comm 2>/dev/null)\"; done"
     " | grep . || echo '(없음)'"),
    ('MemAvailable', 'grep -E "MemAvailable|CmaFree" /proc/meminfo'),
    ('bufinfo 합계', 'sudo -n cat /sys/kernel/debug/dma_buf/bufinfo | tail -3'),
    ('커널 로그(fastrpc/cdsp/smmu)', "(dmesg 2>/dev/null || journalctl -k -n 400 --no-pager 2>/dev/null) | grep -iE 'fastrpc|cdsp|adsprpc|smmu|dsp' | tail -20"),
    ('장치 파일', "ls -l /dev | grep -iE 'fastrpc|adsprpc|dsp'"),
    ('fastrpc 오류 누적(부팅 후)', "(dmesg 2>/dev/null || journalctl -k -b --no-pager 2>/dev/null) | "
     "awk '/unmmap pt/{u++} /Error Creating map/{m++} END{print \"unmmap_pt_error=\" u+0, \"creating_map_error=\" m+0}'"),
]


def rpc_err_counts():
    """[11/24 R7] 부팅 후 커널 로그의 fastrpc 오류 누적 수 'unmmap/map'(읽을 수 없으면 '')"""
    out = sh("(dmesg 2>/dev/null || journalctl -k -b --no-pager 2>/dev/null) | "
             "awk '/unmmap pt/{u++} /Error Creating map/{m++} END{print u+0 \"/\" m+0}'")
    return out.strip().splitlines()[-1] if out.strip() else ''


def collect_diag(path, title=''):
    """[11/24 R7] 진단 결과를 파일로 남긴다(실패한 실행마다, 그리고 exp.sh diag)."""
    parts = ['# 진단 %s %s' % (title, datetime.now().isoformat(timespec='seconds'))]
    for name, cmd in DIAG_CMDS:
        parts += ['## ' + name, sh(cmd) or '(출력 없음 또는 권한 없음)']
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(parts) + '\n')


def heavy_procs():
    found = []
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                comm = (p / 'comm').read_text().strip()
            except OSError:
                continue
            if comm in HEAVY_COMMS:
                found.append(f'{p.name}:{comm}')
    return found


def sha256(path):
    st = os.stat(path)
    key = f'{os.path.realpath(path)}|{st.st_size}|{int(st.st_mtime)}'
    try:
        cache = json.loads(SHA_CACHE.read_text())
    except (OSError, ValueError):
        cache = {}
    if key not in cache:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        cache[key] = h.hexdigest()
        SHA_CACHE.parent.mkdir(parents=True, exist_ok=True)
        SHA_CACHE.write_text(json.dumps(cache, indent=1))
    return cache[key]


def write_env(outdir, cfg, base_vars, conds, zones):
    lines = [f'date: {datetime.now().isoformat(timespec="seconds")}',
             f'host: {platform.node()}', f'kernel: {platform.release()}',
             f'python(실행기): {sys.version.split()[0]}',
             f'command: {" ".join(sys.argv)}', '',
             f'thesis: {git(REPO, "rev-parse", "HEAD")}',
             f'thesis_dirty: {bool(git(REPO, "status", "--porcelain"))}']
    for name, path in cfg.get('repos', {}).items():
        p = fill(path, base_vars)
        lines.append(f'{name}: {git(p, "rev-parse", "HEAD")} ({p})')
    lines += ['', '[thermal zones 사용]'] + [f'  {t}: {p}' for p, t in zones]
    lines += ['', '[모든 thermal zone]', sh('for z in /sys/class/thermal/thermal_zone*; '
                                          'do echo "  $(cat $z/type) $(cat $z/temp)"; done')]
    lines += ['', '[governor]', sh('cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c')]
    lines += ['', '[loadavg]', sh('cat /proc/loadavg'), '', '[free -k]', sh('free -k')]
    lines += ['', '[packages]', sh("dpkg-query -W -f='${Package} ${Version}\\n' "
                                   "qcom-fastrpc1 qcom-libdmabufheap 2>&1")]
    lines += ['', '[sudo bufinfo]', sh('sudo -n cat /sys/kernel/debug/dma_buf/bufinfo | tail -1')]
    lines += ['', '[/proc/meminfo]', Path('/proc/meminfo').read_text()]
    (outdir / 'env.txt').write_text('\n'.join(lines))
    pip = Path.home() / 'my_project' / 'executorch_env' / 'bin' / 'pip'
    if pip.exists():  # 읽기만 함
        (outdir / 'env_pip_executorch_env.txt').write_text(sh(f'{pip} freeze'))

    rows = ['path\tsize_bytes\tsha256']
    seen = set()
    for c in conds:
        for f in c['files'] + [c['runner_path']]:
            if f in seen or not os.path.isfile(f):
                continue
            seen.add(f)
            rows.append(f'{f}\t{os.path.getsize(f)}\t{sha256(f)}')
    (outdir / 'files.tsv').write_text('\n'.join(rows) + '\n')


# ---------- 실행 ----------
def main():
    ap = argparse.ArgumentParser(description='보드 메모리 측정 실험 실행기')
    ap.add_argument('experiment', help='experiments/<이름>.toml')
    ap.add_argument('--repeats', type=int, help='본 측정 반복 횟수 덮어쓰기(대조 제외)')
    ap.add_argument('--only', help="실행할 조건 이름 패턴(쉼표 구분, 예: '16a8w_*'). control은 항상 포함")
    ap.add_argument('--smoke', action='store_true',
                    help='스모크: 조건마다 1회만(워밍업·대조 없음). 돌아가는지만 확인, 통계에 쓰지 않음')
    ap.add_argument('--dry-run', action='store_true', help='검사와 실행 계획만 출력')
    ap.add_argument('--allow-dirty', action='store_true', help='커밋 안 된 수정이 있어도 실행')
    args = ap.parse_args()

    if platform.system() != 'Linux' or platform.machine() != 'aarch64':
        sys.exit('보드(aarch64 Linux) 전용입니다. 맥에서는 exp.sh를 SSH로 부르세요.')

    cfg, base_vars, runners, envs = load_board()
    exp_path = Path(args.experiment).resolve()
    exp = tomllib.loads(exp_path.read_text())
    conds = expand_conditions(exp, base_vars)
    all_names = {c['name'] for c in conds}
    if args.only:
        pats = [p.strip() for p in args.only.split(',')]
        # control(대조)은 --only와 무관하게 남긴다: 빠지면 그 실행의 측정 잡음을 알 수 없다(11/17 시운전)
        conds = [c for c in conds if c['is_control'] or any(fnmatch.fnmatch(c['name'], p) for p in pats)]
    if args.repeats:
        for c in conds:
            if not c['is_control']:
                c['repeats'] = args.repeats
    if args.smoke:
        conds = [c for c in conds if not c['is_control']]
    if not conds:
        sys.exit('실행할 조건이 없습니다(--only 확인).')

    problems = validate(conds, runners, envs)
    expects = exp.get('expect', [])
    for e in expects:  # 예측 항목 형식 검사
        miss = [k for k in ('id', 'what', 'metric', 'condition', 'on_out') if k not in e]
        if miss:
            problems.append(f"[expect {e.get('id', '?')}] 빠진 항목: {miss}")
        for k in ('condition', 'minus'):
            if k in e and e[k] not in all_names:
                problems.append(f"[expect {e.get('id', '?')}] 없는 조건 이름: {e[k]}")
        if e.get('on_out') not in (None, 'escalate', 'repeat', 'note'):
            problems.append(f"[expect {e.get('id', '?')}] on_out은 escalate/repeat/note 중 하나")
        if 'min' not in e and 'max' not in e:
            problems.append(f"[expect {e.get('id', '?')}] min 또는 max가 필요")
    dirty = git(REPO, 'status', '--porcelain')
    if dirty and not args.allow_dirty:
        problems.append('~/thesis에 커밋 안 된 수정이 있습니다(공유한 코드 ≠ 실행한 코드 방지):\n' + dirty)

    order = exp.get('order', 'block')
    plan = [(c, 's1') for c in conds] if args.smoke else build_plan(conds, order)
    mon = {**cfg.get('monitor', {}), **exp.get('monitor', {})}
    th = {**cfg.get('thermal', {}), **exp.get('thermal', {})}
    if args.smoke:
        th['min_rest_s'] = min(th.get('min_rest_s', 30), 10)
    zones = thermal_paths(th.get('zones', []))

    print(f"실험 {exp.get('name')}{' [스모크]' if args.smoke else ''}: "
          f"조건 {len(conds)}개, 실행 {len(plan)}회, 순서 {order}, 예측 {len(expects)}개")
    for i, (c, tag) in enumerate(plan, 1):
        print(f'  {i:3d}. {c["name"]}_{tag}')
    if problems:
        print('\n[문제]\n' + '\n'.join(problems))
        sys.exit(2)
    if not zones:
        print('[경고] thermal zone을 찾지 못함: 온도 기록·쿨다운 없이 진행')
    if args.dry_run:
        print('\n[dry-run] 검사 통과')
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    outdir = RUNS_DIR / (f"{datetime.now():%Y%m%d_%H%M%S}_{exp.get('name', exp_path.stem)}"
                         + ('_smoke' if args.smoke else ''))
    outdir.mkdir()  # 이미 있으면 에러(이어쓰기 방지)
    (outdir / 'experiment.toml').write_text(exp_path.read_text())
    (outdir / 'board.toml').write_text(BOARD_CFG.read_text())
    (outdir / 'experiment.json').write_text(json.dumps({
        'name': exp.get('name', exp_path.stem), 'description': exp.get('description', ''),
        'smoke': args.smoke, 'order': order, 'only': args.only,
        'conditions': [{k: c[k] for k in ('name', 'runner', 'is_control', 'warmup', 'repeats', 'files', 'evict',
                                          'concurrent')}
                       for c in conds],
        'expect': expects}, ensure_ascii=False, indent=1))
    (outdir / 'plan.tsv').write_text('order\tcondition\ttag\n' + ''.join(
        f'{i}\t{c["name"]}\t{tag}\n' for i, (c, tag) in enumerate(plan, 1)))

    def set_state(state):
        CURRENT.write_text(f'dir={outdir}\npid={os.getpid()}\nstate={state}\n')

    def log(msg):
        line = f'{datetime.now():%m-%d %H:%M:%S} {msg}'
        print(line, flush=True)
        with open(outdir / 'progress.log', 'a') as f:
            f.write(line + '\n')

    set_state('running')
    log(f'시작: {outdir.name} (실행 {len(plan)}회)')
    log('환경 기록 중(env.txt, 모델 sha256 — 처음엔 오래 걸리고 파일이 페이지 캐시에 올라감)')
    write_env(outdir, cfg, base_vars, conds, zones)
    collect_diag(outdir / 'diag' / '_start.txt', '실험 시작 전')

    runs_tsv = outdir / 'runs.tsv'
    runs_tsv.write_text('condition\ttag\texit\ttimed_out\tduration_s\ttemp_start_c\ttemp_end_c\t'
                        'rest_s\tmax_vmrss_kib\tlast_vmhwm_kib\tru_maxrss_kib\tcsv\tcache_left_kib\textra\tuptime_s'
                        '\trpc_err_before\trpc_err_after\n')
    skip, fails_in_row, state = set(), 0, 'done'
    try:
        for i, (c, tag) in enumerate(plan, 1):
            if c['name'] in skip:
                log(f'[{i}/{len(plan)}] {c["name"]}_{tag} 건너뜀(워밍업 실패)')
                continue
            t_wait = time.monotonic()
            while (busy := heavy_procs()):
                if time.monotonic() - t_wait > 1800:
                    raise RuntimeError(f'무거운 프로세스가 30분째 실행 중: {busy}')
                log(f'대기: 무거운 프로세스 {busy}')
                time.sleep(30)

            t_rest = time.monotonic()
            time.sleep(th.get('min_rest_s', 30))
            while zones and temp_c(zones) > th.get('cool_to_c', 50.0) \
                    and time.monotonic() - t_rest < th.get('max_wait_s', 300):
                time.sleep(5)
            rest_s, t0 = round(time.monotonic() - t_rest), temp_c(zones)
            cache_left = ''
            if c['evict']:
                cache_left = evict_cache(c['evict'])
                log(f"캐시 비움: {len(c['evict'])}개 파일, 남은 캐시 {cache_left} KiB")

            stem = f"{c['name']}_{tag}"
            base = outdir / stem
            cmd = [sys.executable, str(MONITOR), '-o', f'{base}.csv',
                   '-i', str(mon.get('interval_s', 0.1)),
                   '--dmabuf-every', str(mon.get('dmabuf_every_s', 1.0)),
                   '--timeout', str(c['timeout_s']),
                   '--child-log', f'{base}.log', '--meta', f'{base}.meta.json']
            for p, _ in zones:
                cmd += ['--thermal-zone', p]
            if c['dump_every'] > 0:  # [11/24] DMA-BUF 객체 목록 전체 기록(R5)
                cmd += ['--dump-every', str(c['dump_every']), '--dump-file', f'{base}.dump.txt']
            cmd += [c['runner_path']] + [a.replace('{out}', str(base)) for a in c['args']]
            env = os.environ.copy()
            if c['env']:
                env.update(envs[c['env']])

            log(f'[{i}/{len(plan)}] {stem} 시작 (휴식 {rest_s}s, {t0}°C)')
            extra_skipped = []
            up0 = uptime_s()
            rpc0 = rpc_err_counts()
            extras = []  # [11/24] 동시 실행(R4): 같은 러너를 몇 초 늦게 추가로 띄운다. 측정은 첫 프로세스 + 시스템 지표
            with open(f'{base}.mon.log', 'w') as ml:
                proc = subprocess.Popen(cmd, env=env, cwd=c['cwd'] or None,
                                        stdout=ml, stderr=subprocess.STDOUT)
                t_first = time.monotonic()
                for k in range(2, c['concurrent'] + 1):
                    time.sleep(c['stagger_s'])
                    if proc.poll() is not None:
                        log(f'[{i}/{len(plan)}] {stem}: 첫 프로세스가 먼저 끝나 추가 실행 {k}번을 띄우지 않음')
                        break
                    avail = mem_available_mib()
                    if c['min_avail_mib'] and avail < c['min_avail_mib']:
                        log(f'[{i}/{len(plan)}] {stem}: 추가 실행 {k}번 생략 — MemAvailable {avail:.0f} MiB < {c["min_avail_mib"]:.0f} (OOM 방지)')
                        extra_skipped.append(f'p{k}:skipped_lowmem({avail:.0f}MiB)')
                        break
                    xb = f'{base}_p{k}'
                    xlog = open(f'{xb}.log', 'w')
                    xp = subprocess.Popen([c['runner_path']] + [a.replace('{out}', xb) for a in c['args']],
                                          env=env, cwd=c['cwd'] or None, stdout=xlog, stderr=subprocess.STDOUT)
                    extras.append((k, xp, xlog, round(time.monotonic() - t_first, 2)))
                    log(f'[{i}/{len(plan)}] {stem}: 추가 실행 {k}번 시작 (+{extras[-1][3]}s, pid {xp.pid})')
                try:
                    proc.wait()
                except KeyboardInterrupt:
                    state = 'aborted'
                    proc.wait()  # 모니터가 AFTER 기록·meta 저장을 마치도록 기다림
            extra_info = []
            for k, xp, xlog, t_off in extras:
                deadline = time.monotonic() + c['timeout_s']
                while xp.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.5)
                if xp.poll() is None:
                    xp.kill()
                    xp.wait()
                xlog.close()
                extra_info.append(f'p{k}:exit={xp.returncode},start=+{t_off}s')
            extra_info += extra_skipped
            if extra_info:
                log(f'[{i}/{len(plan)}] {stem}: 추가 실행 ' + ', '.join(extra_info))
            try:
                m = json.loads(Path(f'{base}.meta.json').read_text())
            except (OSError, ValueError):
                m = {}
            ok = m.get('exit_code') == 0 and not m.get('timed_out')
            if extras and any(xp.returncode != 0 for _, xp, _, _ in extras):
                ok = False  # 추가 실행이 실패하면 동시 실행 조건으로서는 실패
            with open(runs_tsv, 'a') as f:
                f.write('\t'.join(str(x) for x in [
                    c['name'], tag, m.get('exit_code'), m.get('timed_out'), m.get('duration_s'),
                    t0, temp_c(zones), rest_s, m.get('max_sampled_vmrss_kib'),
                    m.get('last_vmhwm_kib'), m.get('ru_maxrss_kib'), f'{stem}.csv', cache_left,
                    ';'.join(extra_info), up0, rpc0, rpc_err_counts()]) + '\n')
            log(f"[{i}/{len(plan)}] {stem} 끝: exit={m.get('exit_code')} "
                f"timeout={m.get('timed_out')} {m.get('duration_s')}s")
            if state == 'aborted':
                break
            if not ok:
                collect_diag(outdir / 'diag' / f'{stem}.txt', stem)
                log(f'[{i}/{len(plan)}] {stem} 실패 → 진단 diag/{stem}.txt')
            if ok:
                fails_in_row = 0
            elif exp.get('continue_on_fail'):
                pass  # [11/24 R7] 실패가 데이터인 실험: 건너뛰거나 멈추지 않는다
            else:
                fails_in_row += 1
                if tag == 'w0':
                    skip.add(c['name'])
                if fails_in_row >= 3:
                    state = 'failed'
                    log('연속 3회 실패 → 중단. 마지막 실행의 .log 끝부분을 확인하세요')
                    break
    except KeyboardInterrupt:
        state = 'aborted'
    except Exception as e:  # 실행기 자체 오류도 기록을 남긴다
        state = 'failed'
        log(f'실행기 오류: {e!r}')
    log(f'종료: {state}')
    set_state(state)


if __name__ == '__main__':
    main()
