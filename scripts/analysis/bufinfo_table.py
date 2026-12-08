#!/usr/bin/env python3
"""DMA-BUF 객체별 표 (R5, 2026-11-24)

    python3 scripts/analysis/bufinfo_table.py results/runs/<폴더>           # 폴더 안의 *.dump.txt 전부
    python3 scripts/analysis/bufinfo_table.py <파일>.dump.txt

입력: memory_monitor.py --dump-every가 남긴 묶음(===== DUMP t=... pid=...)
      각 묶음 = bufinfo 전체 + 타깃의 dma-buf fd 정보(fdinfo) + dmabuf 매핑
출력: 같은 폴더의 bufinfo_table.md
      - 실행별: 첫 묶음(t≈0, 로드 전)에 없고 중간 묶음(안정 구간)에 있는 객체 = 이 실행이 만든 객체, 크기 내림차순
      - 타깃 프로세스가 fd로 들고 있는 객체 표시(fdinfo의 ino와 bufinfo의 ino가 같으면)
      - 조건 간 비교: 크기별 객체 수
bufinfo 한 줄 형식(리눅스 dma-buf.c): size  flags  mode  count  exp_name  ino  name  (탭 구분) (보드에서 확인 필요)
"""
import collections
import glob
import os
import re
import sys

ROW = re.compile(r'^\s*(\d+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+(\d+)\s+(\S+)\s+(\d+)\s*(.*)$')
MiB = 1024.0 * 1024.0


def parse(path):
    dumps, cur, sec = [], None, None
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\n')
        m = re.match(r'===== DUMP t=([\d.]+) pid=(\d+)', line)
        if m:
            cur = {'t': float(m.group(1)), 'pid': int(m.group(2)), 'objs': {}, 'fd_inos': set(), 'unparsed': 0,
                   'total': None, 'maps': 0}
            dumps.append(cur)
            sec = None
            continue
        if cur is None:
            continue
        if line.startswith('--- '):
            sec = line[4:]
            continue
        if sec == 'bufinfo':
            r = ROW.match(line)
            if r:
                size, _, _, count, exp, ino, name = r.groups()
                cur['objs'][int(ino)] = {'size': int(size), 'count': int(count), 'exp': exp,
                                         'name': (name or '').strip() or '<none>'}
                continue
            t = re.search(r'Total\s+(\d+)\s+objects,\s+(\d+)\s+bytes', line)
            if t:
                cur['total'] = (int(t.group(1)), int(t.group(2)))
            elif line.strip() and not line.startswith(('\t', ' ', 'Dma-buf', 'size', 'Total', 'Attached')):
                cur['unparsed'] += 1
        elif sec == 'fdinfo':
            for k in re.findall(r'ino:\s*(\d+)', line):
                cur['fd_inos'].add(int(k))
        elif sec and sec.startswith('maps'):
            cur['maps'] += 1
    return dumps


def run_table(path):
    dumps = parse(path)
    name = os.path.basename(path).replace('.dump.txt', '')
    if len(dumps) < 2:
        return name, None, ['- %s: 묶음이 %d개라 비교 불가' % (name, len(dumps))]
    first = dumps[0]
    mid = dumps[len(dumps) // 2] if len(dumps) > 2 else dumps[-1]
    new = {k: v for k, v in mid['objs'].items() if k not in first['objs']}
    L = ['### %s (기준 t=%.1f s, 비교 t=%.1f s, 묶음 %d개)' % (name, first['t'], mid['t'], len(dumps)), '']
    tot_new = sum(v['size'] for v in new.values())
    L.append('- 새 객체 %d개, 합 %.1f MiB. bufinfo 합계: 기준 %s → 비교 %s' % (
        len(new), tot_new / MiB, fmt_total(first['total']), fmt_total(mid['total'])))
    if mid['unparsed']:
        L.append('- ⚠ 해석 못 한 bufinfo 줄 %d개(형식이 예상과 다름 → 원문 확인)' % mid['unparsed'])
    L += ['', '| 크기(MiB) | 바이트 | exp_name | name | count | 타깃 fd 보유 |', '|---|---|---|---|---|---|']
    for ino, v in sorted(new.items(), key=lambda kv: -kv[1]['size']):
        L.append('| %.3f | %d | %s | %s | %d | %s |' % (v['size'] / MiB, v['size'], v['exp'], v['name'], v['count'],
                                                     '예' if ino in mid['fd_inos'] else ''))
    sizes = collections.Counter(v['size'] for v in new.values())
    return name, sizes, L + ['']


def fmt_total(t):
    return '-' if t is None else '%d개 %.1f MiB' % (t[0], t[1] / MiB)


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
    files = sorted(glob.glob(os.path.join(arg, '*.dump.txt'))) if os.path.isdir(arg) else [arg]
    if not files:
        sys.exit('*.dump.txt가 없습니다: %s' % arg)
    out_dir = arg if os.path.isdir(arg) else os.path.dirname(arg)
    L = ['# DMA-BUF 객체별 표', '', '이 실행이 만든 객체 = 첫 묶음(로드 전)에 없고 중간 묶음에 있는 것. 정의는 scripts/analysis/bufinfo_table.py', '']
    cmp_rows = {}
    for f in files:
        name, sizes, part = run_table(f)
        L += part
        if sizes:
            cmp_rows[name] = sizes
    if len(cmp_rows) > 1:
        all_sizes = sorted({s for c in cmp_rows.values() for s in c}, reverse=True)
        L += ['## 조건 간 비교: 크기별 객체 수', '', '| 크기(MiB) | ' + ' | '.join(cmp_rows) + ' |',
              '|---|' + '---|' * len(cmp_rows)]
        for s in all_sizes:
            L.append('| %.3f | ' % (s / MiB) + ' | '.join(str(c.get(s, 0)) for c in cmp_rows.values()) + ' |')
    out = os.path.join(out_dir, 'bufinfo_table.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('저장:', out)


if __name__ == '__main__':
    main()
