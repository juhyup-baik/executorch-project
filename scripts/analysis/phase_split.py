#!/usr/bin/env python3
"""실행별 majflt·디스크 읽기를 '로드~첫 토큰'과 '디코드(첫 토큰~끝)' 구간으로 나눈다.
사용: python3 scripts/analysis/phase_split.py results/runs/<폴더>
- 구간 경계는 러너 로그의 PyTorchObserver(model_load_start_ms, first_token_ms, 에포크 ms)
- CSV Timestamp는 보드 현지 시각이라 시차를 자동으로 찾는다(첫 토큰 시각이 CSV 범위 안에 들어오는 시간 차)
- 표본 간격(기본 0.1 s)만큼 경계가 흐려진다. summarize.py 값이 아니므로 보고에는 '이 스크립트의 계산'으로 적는다
"""
import csv, json, re, glob, os, sys, datetime as dt
from collections import defaultdict

def main(run_dir):
    res = defaultdict(list)
    for log in sorted(glob.glob(os.path.join(run_dir, '*_r[0-9].log'))):
        stem = log[:-4]; cond = os.path.basename(stem).rsplit('_', 1)[0]
        if cond == 'control' or not os.path.exists(stem + '.csv'):
            continue
        hit = re.findall(r'PyTorchObserver\s*(\{.*\})', open(log, errors='replace').read())
        if not hit:
            continue
        j = json.loads(hit[-1])
        rows = [r for r in csv.DictReader(open(stem + '.csv')) if r['Tag'] == 'RUN' and r.get('MajFlt')]
        if not rows:
            continue
        ts = [dt.datetime.strptime(r['Timestamp'], '%Y-%m-%d %H:%M:%S.%f') for r in rows]
        utc = lambda ms: dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).replace(tzinfo=None)
        off = next((h for h in range(-14, 15) if ts[0] <= utc(j['first_token_ms']) + dt.timedelta(hours=h) <= ts[-1]), None)
        if off is None:
            continue
        def at(ms):
            t = utc(ms) + dt.timedelta(hours=off)
            k = max([i for i, x in enumerate(ts) if x <= t] or [0])
            return int(rows[k]['MajFlt']), int(rows[k]['IoRead_KiB'])
        m0, i0 = at(j['model_load_start_ms']); m1, i1 = at(j['first_token_ms'])
        m2, i2 = int(rows[-1]['MajFlt']), int(rows[-1]['IoRead_KiB'])
        res[cond].append((m1 - m0, (i1 - i0) / 1024, m2 - m1, (i2 - i1) / 1024))
    print('| 조건 | n | 로드~첫 토큰 majflt | 로드~첫 토큰 읽기(MiB) | 디코드 majflt | 디코드 읽기(MiB) |')
    print('|---|---|---|---|---|---|')
    for c, v in res.items():
        n = len(v); f = lambda k: sum(x[k] for x in v) / n
        print(f'| {c} | {n} | {f(0):.1f} | {f(1):.1f} | {f(2):.1f} | {f(3):.2f} |')

if __name__ == '__main__':
    main(sys.argv[1])
