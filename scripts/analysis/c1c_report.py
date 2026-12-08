#!/usr/bin/env python3
"""C1c(CPU mlock 끄기) 실행별 표와 [[c1c_expect]] 판정.
사용: python3 scripts/analysis/c1c_report.py experiments/c1c_cpu_nolock.toml <결과 폴더> [...]
- 종료 코드·[K1A]·tok/s·구간별 minflt/majflt·읽기는 n2_report.py의 parse_run을 그대로 쓴다(같은 정의)
- 이 스크립트가 더하는 것: TTFT(first_token − inference_start), 로드 시간, VmLck 최대·로드 뒤(안정 = 마지막 1/3 중앙값),
  RssFile 안정, cgroup(v2.4 Cg_* 열) memory.current·unevictable 최대와 oom_kill(meta cg_final 우선), 출력 바이트 비교(output_match.py와 같은 거르기)
- [[expect]](RssFile·RssAnon·ΔAvail·로드 시간·VmLck 최대)는 summarize.py가 판정한다
summarize.py 값이 아닌 열은 이 스크립트의 계산이다
"""
import csv, glob, json, os, re, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n2_report as n2
from output_match import cpu_text, first_diff
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

NAN = float('nan')

def extra(stem):
    v = dict(ttft=NAN, load=NAN, lck_peak=NAN, lck_steady=NAN, file_steady=NAN, cg_cur=NAN, cg_unev=NAN, oom_kill=NAN)
    txt = open(stem + '.log', errors='replace').read() if os.path.exists(stem + '.log') else ''
    hit = re.findall(r'PyTorchObserver\s*(\{.*\})', txt)
    if hit:
        j = json.loads(hit[-1])
        if j.get('first_token_ms') and j.get('inference_start_ms'):
            v['ttft'] = (j['first_token_ms'] - j['inference_start_ms']) / 1000
        if j.get('model_load_end_ms') and j.get('model_load_start_ms'):
            v['load'] = (j['model_load_end_ms'] - j['model_load_start_ms']) / 1000
    if os.path.exists(stem + '.csv'):
        rows = [r for r in csv.DictReader(open(stem + '.csv')) if r['Tag'] == 'RUN' and r.get('VmRSS_KiB')]
        if rows:
            f = lambda r, k: int(r[k]) / 1024 if r.get(k) not in (None, '') else NAN
            tail = rows[len(rows) * 2 // 3:]
            v['lck_peak'] = max(f(r, 'VmLck_KiB') for r in rows)
            v['lck_steady'] = st.median(f(r, 'VmLck_KiB') for r in tail)
            v['file_steady'] = st.median(f(r, 'RssFile_KiB') for r in tail)
            cur = [f(r, 'Cg_Current_KiB') for r in rows if r.get('Cg_Current_KiB')]
            unev = [f(r, 'Cg_Unevictable_KiB') for r in rows if r.get('Cg_Unevictable_KiB')]
            ok = [int(r['Cg_OomKill']) for r in rows if r.get('Cg_OomKill')]
            v['cg_cur'] = max(cur) if cur else NAN
            v['cg_unev'] = max(unev) if unev else NAN
            v['oom_kill'] = max(ok) if ok else NAN
    mp = stem + '.meta.json'
    if os.path.exists(mp):
        fin = (json.load(open(mp)).get('cg_final') or {})
        if fin.get('Cg_OomKill') not in (None, ''):
            v['oom_kill'] = fin['Cg_OomKill']
    return v

def collect(folders):
    runs, logs = {}, {}
    for d in folders:
        rt = os.path.join(d, 'runs.tsv')
        if not os.path.exists(rt):
            continue
        for r in csv.DictReader(open(rt), delimiter='\t'):
            stem = os.path.join(d, f"{r['condition']}_{r['tag']}")
            logs.setdefault(r['condition'], []).append(stem + '.log')
            if r['condition'] == 'control' or r['tag'] == 'w0':
                continue
            try:
                ex = int(r['exit'])
            except ValueError:
                ex = None
            v = n2.parse_run(stem, ex); v.update(extra(stem)); v['tag'] = r['tag']
            runs.setdefault(r['condition'], []).append(v)
    return runs, logs

def outputs(e, logs):
    res = []
    for ca in sorted(c for c in logs if c.startswith(e['prefix_a'])):
        cb = e['prefix_b'] + ca[len(e['prefix_a']):]
        if cb not in logs:
            continue
        a, b = cpu_text(logs[ca][-1]), cpu_text(logs[cb][-1])
        res.append((ca, cb, first_diff(a, b), len(a), len(b)))
    return res

def judge(e, runs, logs):
    k = e['kind']
    if k == 'ttft_pct':
        a, b = n2.m(runs.get(e['condition'], []), 'ttft'), n2.m(runs.get(e['ref'], []), 'ttft')
        v = 100 * (a - b) / b if b == b and b else NAN
        if v != v:
            return 'NA', 'nan'
        return ('OK' if e['min'] <= v <= e['max'] else 'OUT'), f'{v:.2f}'
    if k == 'output':
        res = outputs(e, logs)
        same = sum(1 for r in res if r[2] == -1)
        return ('OK' if same >= e['need'] else ('NA' if not res else 'OUT')), f'{same}/{len(res)}'
    return n2.judge(e, runs, {})

def main(toml_path, folders):
    exp = tomllib.loads(open(toml_path).read())
    runs, logs = collect(folders)
    f = lambda x: '' if not isinstance(x, (int, float)) or x != x else (f'{x:.2f}' if isinstance(x, float) and not float(x).is_integer() else f'{int(x)}')
    print('## 실행별 (워밍업·control 제외, MiB·초)\n')
    print('| 조건 | 태그 | 종료 | decision | 생성 | tok/s | TTFT | 로드 | VmLck 최대 | VmLck 안정 | RssFile 안정 | majflt 로드 | prefill | decode | 읽기 | cg current 최대 | cg unevictable 최대 | oom_kill |')
    print('|' + '---|' * 18)
    for c in sorted(runs):
        for r in runs[c]:
            print(f"| {c} | {r['tag']} | {r['exit']} | {r['decision']} | {f(r['gen'])} | {f(r['tok_s'])} | {f(r['ttft'])} | {f(r['load'])} | "
                  f"{f(r['lck_peak'])} | {f(r['lck_steady'])} | {f(r['file_steady'])} | {f(r['maj_load'])} | {f(r['maj_prefill'])} | {f(r['maj_decode'])} | "
                  f"{f(r['io_mib'])} | {f(r['cg_cur'])} | {f(r['cg_unev'])} | {f(r['oom_kill'])} |")
    for e in exp.get('c1c_expect', []):
        if e['kind'] == 'output':
            print('\n## 출력 비교 (바이트, 시간 줄 제외)\n\n| A | B | 결과 | 첫 차이 바이트 | 바이트 A / B |\n|---|---|---|---|---|')
            for ca, cb, d, la, lb in outputs(e, logs):
                print(f"| {ca} | {cb} | {'같음' if d == -1 else '다름'} | {'' if d == -1 else d} | {la} / {lb} |")
    print('\n## 예측 대조([[c1c_expect]])\n\n| id | 판정 | 값 | 내용 |\n|---|---|---|---|')
    for e in exp.get('c1c_expect', []):
        ok, val = judge(e, runs, logs)
        print(f"| {e['id']} | {ok} | {val} | {e['what']} |")

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
