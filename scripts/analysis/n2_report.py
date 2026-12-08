#!/usr/bin/env python3
"""N2(K1 + 요청 시 판정) 표와 [[n2_expect]] 판정.
사용: python3 scripts/analysis/n2_report.py experiments/n2_k1_admission.toml <결과 폴더> [...]
실행별(워밍업 제외): 종료 코드(runs.tsv exit), [K1A] 줄(decision, need_mib, avail_mib, new_max, check_us), prompt/생성 토큰,
decode tok/s((생성 − 1) / (끝 − 첫 토큰)), 구간별 minflt(로드 = model_load_start~end, prefill, decode), 디스크 읽기(MiB)
구간별 majflt(같은 구간, 12/02 사전 확인용), [K1A] 가용량 다섯 값(12/02 답신 §2-2: mem_max=cg_max_mib, mem_current=cg_current_mib,
  inactive_file=cg_reclaim_mib, memavailable=mem_available_mib, avail=avail_mib)
조건별: RssAnon 최대(summary_cond.tsv)
summarize.py 값이 아닌 열은 이 스크립트의 계산이다
"""
import csv, datetime as dt, glob, json, os, re, statistics as st, sys
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

K1A = re.compile(r'\[K1A\](.*)')

def utc(ms):
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).replace(tzinfo=None)

def parse_run(stem, exit_code):
    txt = open(stem + '.log', errors='replace').read() if os.path.exists(stem + '.log') else ''
    v = dict(exit=exit_code, decision='', need=float('nan'), avail=float('nan'), new_max='', check_us=float('nan'),
             prompt=float('nan'), gen=float('nan'), tok_s=float('nan'), flt_load=float('nan'), flt_prefill=float('nan'),
             flt_decode=float('nan'), io_mib=float('nan'), reads=float('nan'),
             maj_load=float('nan'), maj_prefill=float('nan'), maj_decode=float('nan'),
             cg_max=float('nan'), cg_cur=float('nan'), cg_recl=float('nan'), memavail=float('nan'))
    m = K1A.findall(txt)
    if m:
        kv = dict(re.findall(r'(\w+)=(\S+)', m[-1]))
        v['decision'] = kv.get('decision', '')
        for k, key in (('need', 'need_mib'), ('avail', 'avail_mib'), ('check_us', 'check_us'), ('cg_max', 'cg_max_mib'),
                       ('cg_cur', 'cg_current_mib'), ('cg_recl', 'cg_reclaim_mib'), ('memavail', 'mem_available_mib')):
            try:
                v[k] = float(kv.get(key, 'nan'))
            except ValueError:
                pass
        v['new_max'] = kv.get('new_max', '')
    if os.path.exists(stem + '_tok.tsv'):
        v['reads'] = sum(1 for l in open(stem + '_tok.tsv') if l.strip())
    hit = re.findall(r'PyTorchObserver\s*(\{.*\})', txt)
    j = json.loads(hit[-1]) if hit else None
    if j:
        v['prompt'], v['gen'] = j.get('prompt_tokens', float('nan')), j.get('generated_tokens', float('nan'))
        if j.get('first_token_ms') and j.get('inference_end_ms') and v['gen'] and v['gen'] > 1:
            d = (j['inference_end_ms'] - j['first_token_ms']) / 1000
            v['tok_s'] = (v['gen'] - 1) / d if d > 0 else float('nan')
    if os.path.exists(stem + '.csv'):
        rows = [r for r in csv.DictReader(open(stem + '.csv')) if r['Tag'] == 'RUN' and r.get('MinFlt')]
        if rows:
            v['io_mib'] = (int(rows[-1]['IoRead_KiB'] or 0) - int(rows[0]['IoRead_KiB'] or 0)) / 1024
            if j and j.get('model_load_start_ms'):
                ts = [dt.datetime.strptime(r['Timestamp'], '%Y-%m-%d %H:%M:%S.%f') for r in rows]
                off = next((h for h in range(-14, 15) if ts[0] <= utc(j['model_load_end_ms']) + dt.timedelta(hours=h) <= ts[-1]), None)
                if off is not None:
                    for col, pre in (('MinFlt', 'flt_'), ('MajFlt', 'maj_')):
                        if not rows[-1].get(col):
                            continue
                        def at(ms):
                            t = utc(ms) + dt.timedelta(hours=off)
                            k = max([i for i, x in enumerate(ts) if x <= t] or [0])
                            return int(rows[k][col] or 0)
                        a, b = at(j['model_load_start_ms']), at(j['model_load_end_ms'])
                        c, d = at(j['inference_start_ms']), at(j['first_token_ms'])
                        v[pre + 'load'], v[pre + 'prefill'] = b - a, d - c
                        v[pre + 'decode'] = int(rows[-1][col] or 0) - d
    return v

def collect(folders):
    runs, anon = {}, {}
    for d in folders:
        rt = os.path.join(d, 'runs.tsv')
        if not os.path.exists(rt):
            continue
        for r in csv.DictReader(open(rt), delimiter='\t'):
            if r['condition'] == 'control' or r['tag'] == 'w0':
                continue
            try:
                ex = int(r['exit'])
            except ValueError:
                ex = None
            runs.setdefault(r['condition'], []).append(parse_run(os.path.join(d, f"{r['condition']}_{r['tag']}"), ex))
        sp = os.path.join(d.replace(os.sep + 'runs' + os.sep, os.sep + 'summary' + os.sep), 'summary_cond.tsv')
        if os.path.exists(sp):
            for r in csv.DictReader(open(sp), delimiter='\t'):
                try:
                    anon[r['condition']] = float(r.get('anon_peak_kib_mean') or 'nan') / 1024
                except ValueError:
                    pass
    return runs, anon

def m(rs, k):
    xs = [r[k] for r in rs if isinstance(r[k], (int, float)) and r[k] == r[k]]
    return st.mean(xs) if xs else float('nan')

def judge(e, runs, anon):
    rs = runs.get(e['condition'], []); k = e['kind']
    if not rs:
        return 'NA', 'nan'
    if k in ('need', 'check_us'):
        v = m(rs, 'need' if k == 'need' else 'check_us')
    elif k == 'need_vs_rss':
        v = m(rs, 'need') - (anon.get(e['condition'], float('nan')) - anon.get(e['ref'], float('nan')))
    elif k == 'pct':
        a, b = m(rs, 'tok_s'), m(runs.get(e['ref'], []), 'tok_s'); v = 100 * (a - b) / b if b == b and b else float('nan')
    elif k == 'minflt':
        v = m(rs, 'flt_' + e['phase']) - m(runs.get(e['ref'], []), 'flt_' + e['phase'])
    elif k == 'majflt_per_token':
        v = m(rs, 'maj_' + e['phase']) / m(rs, 'gen')
    elif k == 'minflt_per_token':
        v = (m(rs, 'flt_' + e['phase']) - m(runs.get(e['ref'], []), 'flt_' + e['phase'])) / m(rs, 'gen')
    elif k in ('decision', 'exit'):
        exits = sorted({r['exit'] for r in rs}, key=str); decs = sorted({r['decision'] for r in rs})
        ok = all(r['exit'] == e['exit'] for r in rs) and (k == 'exit' or all(r['decision'] == e['decision'] for r in rs))
        if k == 'decision' and e['decision'] == 'cap':
            ok = ok and all(r['new_max'] not in ('', '64') for r in rs)
        if e['id'].endswith('midfail'):
            ok = ok and all(r['reads'] == r['reads'] and r['reads'] > 3 for r in rs)  # 생성 토큰 > 0 어림: 프롬프트 출력 몇 줄보다 많은 read
        extra = ''
        if 'io_min' in e:
            io = m(rs, 'io_mib'); ok = ok and io == io and io >= e['io_min']; extra = f', 읽기 {io:.0f} MiB'
        return ('OK' if ok else 'OUT'), f'exit {exits}, decision {decs}{extra}'
    else:
        return 'NA', '?'
    if v != v:
        return 'NA', 'nan'
    lo, hi = e.get('min'), e.get('max')
    return ('OK' if (lo is None or v >= lo) and (hi is None or v <= hi) else 'OUT'), f'{v:.2f}'

def main(toml_path, folders):
    exp = tomllib.loads(open(toml_path).read())
    runs, anon = collect(folders)
    f = lambda x: '' if not isinstance(x, (int, float)) or x != x else (f'{x:.2f}' if isinstance(x, float) and not float(x).is_integer() else f'{int(x)}')
    print('## 실행별 (워밍업 제외)\n\n| 조건 | 종료 | decision | need | avail | new_max | check_us | 프롬프트 | 생성 | tok/s | minflt 로드 | prefill | decode | majflt 로드 | prefill | decode | 읽기 MiB | stdout read 수 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for c in sorted(runs):
        for r in runs[c]:
            print(f"| {c} | {r['exit']} | {r['decision']} | {f(r['need'])} | {f(r['avail'])} | {r['new_max']} | {f(r['check_us'])} | {f(r['prompt'])} | {f(r['gen'])} | {f(r['tok_s'])} | {f(r['flt_load'])} | {f(r['flt_prefill'])} | {f(r['flt_decode'])} | {f(r['maj_load'])} | {f(r['maj_prefill'])} | {f(r['maj_decode'])} | {f(r['io_mib'])} | {f(r['reads'])} |")
    print('\n## [K1A] 판정 가용량 (MiB, 답신 §2-2 이름)\n\n| 조건 | mem_max | mem_current | inactive_file | memavailable | avail | need | decision |\n|---|---|---|---|---|---|---|---|')
    for c in sorted(runs):
        for r in runs[c]:
            if r['decision']:
                print(f"| {c} | {f(r['cg_max'])} | {f(r['cg_cur'])} | {f(r['cg_recl'])} | {f(r['memavail'])} | {f(r['avail'])} | {f(r['need'])} | {r['decision']} |")
    print('\n## RssAnon 최대(조건 평균, MiB)\n')
    print(', '.join(f'{c} {v:.1f}' for c, v in sorted(anon.items())))
    print('\n## 예측 대조([[n2_expect]])\n\n| id | 판정 | 값 | 내용 |\n|---|---|---|---|')
    for e in exp.get('n2_expect', []):
        ok, val = judge(e, runs, anon)
        print(f"| {e['id']} | {ok} | {val} | {e['what']} |")

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
