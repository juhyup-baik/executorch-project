#!/usr/bin/env python3
"""N6(CPU 대 NPU) 표와 [[ratio_expect]] 판정.
사용: python3 scripts/analysis/n6_report.py experiments/n6_cpu_vs_npu.toml <결과 폴더> [<결과 폴더> ...]
- 여러 폴더(재부팅 사이 묶음)를 합친다. 같은 조건이 여러 폴더에 있으면 실행을 모두 모은다
- 실행별 값(워밍업 w0 제외):
  decode_tok_s = (generated_tokens − 1) / (inference_end − first_token)   (로그 PyTorchObserver, 모든 러너 같은 정의)
  ttft_s       = first_token − inference_start
  cores_prefill / cores_decode = 그 구간 CpuTicks 증가 / clk_tck / 구간 길이 (memory_monitor v2.3 열, 시각 맞춤은 phase_split과 같은 방법)
  sys_busy_decode = 그 구간 시스템 CPU 사용률 % (SysCpuBusy / SysCpuTotal 증가)
- 메모리(조건 평균, summary_cond.tsv): dma_peak, anon_peak, file_steady, avail_drop_peak
summarize.py 값이 아닌 열(decode_tok_s, cores_*)은 이 스크립트의 계산이다
"""
import csv, datetime as dt, glob, json, os, re, statistics as st, sys
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 이하
    import tomli as tomllib

def obs(log):
    hit = re.findall(r'PyTorchObserver\s*(\{.*\})', open(log, errors='replace').read())
    return json.loads(hit[-1]) if hit else None

def csv_rows(path):
    rows = [r for r in csv.DictReader(open(path)) if r['Tag'] == 'RUN' and r.get('CpuTicks') not in (None, '')]
    ts = [dt.datetime.strptime(r['Timestamp'], '%Y-%m-%d %H:%M:%S.%f') for r in rows]
    return rows, ts

def utc(ms):
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).replace(tzinfo=None)

def at(rows, ts, t):
    k = max([i for i, x in enumerate(ts) if x <= t] or [0])
    return rows[k], ts[k]

def run_values(stem, clk):
    j = obs(stem + '.log')
    if not j:
        return None
    v = dict(prompt=int(j.get('prompt_tokens', 0)), gen=int(j.get('generated_tokens', 0)))
    v['ttft_s'] = (j['first_token_ms'] - j['inference_start_ms']) / 1000
    dec = (j['inference_end_ms'] - j['first_token_ms']) / 1000
    v['decode_tok_s'] = (v['gen'] - 1) / dec if dec > 0 and v['gen'] > 1 else float('nan')
    for k in ('cores_prefill', 'cores_decode', 'sys_busy_decode'):
        v[k] = float('nan')
    if os.path.exists(stem + '.csv'):
        rows, ts = csv_rows(stem + '.csv')
        if rows:
            off = next((h for h in range(-14, 15) if ts[0] <= utc(j['first_token_ms']) + dt.timedelta(hours=h) <= ts[-1]), None)
            if off is not None:
                T = lambda ms: utc(ms) + dt.timedelta(hours=off)
                for name, a, b in (('cores_prefill', j['inference_start_ms'], j['first_token_ms']),
                                   ('cores_decode', j['first_token_ms'], j['inference_end_ms'])):
                    (ra, ta), (rb, tb) = at(rows, ts, T(a)), at(rows, ts, T(b))
                    span = (tb - ta).total_seconds()
                    if span > 0.3:
                        v[name] = (int(rb['CpuTicks']) - int(ra['CpuTicks'])) / clk / span
                        if name == 'cores_decode' and rb.get('SysCpuTotal'):
                            dt_tot = int(rb['SysCpuTotal']) - int(ra['SysCpuTotal'])
                            if dt_tot > 0:
                                v['sys_busy_decode'] = 100 * (int(rb['SysCpuBusy']) - int(ra['SysCpuBusy'])) / dt_tot
    return v

def collect(folders):
    runs, mem = {}, {}
    for d in folders:
        for log in glob.glob(os.path.join(d, '*_r[0-9].log')):
            stem = log[:-4]; cond = os.path.basename(stem).rsplit('_', 1)[0]
            if cond == 'control':
                continue
            meta = stem + '.meta.json'
            clk = json.load(open(meta)).get('clk_tck', 100) if os.path.exists(meta) else 100
            v = run_values(stem, clk)
            if v:
                runs.setdefault(cond, []).append(v)
        sp = os.path.join(d.replace(os.sep + 'runs' + os.sep, os.sep + 'summary' + os.sep), 'summary_cond.tsv')
        if os.path.exists(sp):
            for r in csv.DictReader(open(sp), delimiter='\t'):
                f = lambda k: float(r.get(k + '_mean') or 'nan') / 1024
                mem[r['condition']] = dict(dma=f('dma_peak_kib'), anon=f('anon_peak_kib'), file=f('file_steady_kib'), avail=f('avail_drop_peak_kib'))
    return runs, mem

def mean_sd(xs):
    xs = [x for x in xs if x == x]
    if not xs:
        return float('nan'), float('nan')
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)

def agg(runs, cond, metric):
    return mean_sd([r[metric] for r in runs.get(cond, [])])[0]

def judge(e, runs, mem):
    k = e['kind']; n = e['num']['condition']
    if k == 'share':
        m = mem.get(n)
        if not m:
            return float('nan')
        tot = m['dma'] + m['anon'] + m['file']
        return 100 * m[e['part']] / tot if tot else float('nan')
    a = agg(runs, n, e['num']['metric'])
    if k == 'cores':
        return a
    b = agg(runs, e['den']['condition'], e['den']['metric'])
    return a / b if k == 'ratio' else 100 * (a - b) / b

def main(toml_path, folders):
    exp = tomllib.loads(open(toml_path).read())
    runs, mem = collect(folders)
    M = ['prompt', 'gen', 'ttft_s', 'decode_tok_s', 'cores_prefill', 'cores_decode', 'sys_busy_decode']
    print('## 조건별 (평균 ± 표준편차, 워밍업 제외)\n')
    print('| 조건 | n | ' + ' | '.join(M) + ' | DMA 최대 | RssAnon 최대 | RssFile 안정 | ΔAvail 최대 |')
    print('|---|---|' + '---|' * (len(M) + 4))
    for c in sorted(runs):
        cells = []
        for m in M:
            a, s = mean_sd([r[m] for r in runs[c]])
            cells.append(f'{a:.0f}' if m in ('prompt', 'gen') else f'{a:.2f} ± {s:.2f}')
        mm = mem.get(c, {})
        cells += [f"{mm.get(k, float('nan')):.1f}" for k in ('dma', 'anon', 'file', 'avail')]
        print(f'| {c} | {len(runs[c])} | ' + ' | '.join(cells) + ' |')
    gens = {c: sorted({r["gen"] for r in rs}) for c, rs in runs.items()}
    odd = {c: g for c, g in gens.items() if len(g) > 1}
    print('\n생성 토큰이 실행마다 다른 조건:', odd or '없음')
    print('\n## 예측 대조([[ratio_expect]])\n\n| id | 값 | 범위 | 판정 | 내용 |\n|---|---|---|---|---|')
    for e in exp.get('ratio_expect', []):
        v = judge(e, runs, mem)
        lo, hi = e.get('min'), e.get('max')
        ok = 'NA' if v != v else ('OK' if (lo is None or v >= lo) and (hi is None or v <= hi) else 'OUT')
        print(f"| {e['id']} | {v:.2f} | {'' if lo is None else lo} ~ {'' if hi is None else hi} | {ok} | {e['what']} |")

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
