#!/usr/bin/env python3
"""실험 결과 폴더 1개 → 요약 (맥에서 실행, Python 3.9 이상 + pandas)

    .venv/bin/python scripts/summarize.py results/runs/<폴더>

만드는 것: results/summary/<폴더>/
    summary.md         사람·에이전트가 읽는 요약 (MiB, 소수 1자리). 표준 출력에도 그대로 찍힘
    summary_runs.tsv   실행 1회 = 1줄 (KiB 원값)
    summary_cond.tsv   조건 1개 = 1줄 (평균, 표준편차, n)
    summary.json       예측 대조 결과와 자동 점검 (에이전트가 읽음)

이 파일의 지표 정의가 유일한 기준이다. 보고할 때 다른 정의로 다시 계산하지 않는다.

지표 정의 (모두 KiB, 실행 1회 기준)
  안정 구간          RUN 행 중 마지막 30% 시간 구간 (STEADY_FRAC)
  hwm               VmHWM 최댓값 = 커널이 기록한 RSS 최고점 (샘플링과 무관)
  rss_steady        안정 구간 VmRSS 중앙값   (anon_steady, file_steady도 같은 방식)
  anon_peak         RssAnon 샘플 최댓값 (100ms 샘플이라 짧은 피크는 놓칠 수 있음)
  dma_steady        안정 구간 DmaBuf 중앙값 - BASELINE DmaBuf   (dma_peak는 최댓값 기준)
  avail_drop_steady BASELINE MemAvailable - 안정 구간 MemAvailable 중앙값
  avail_drop_peak   BASELINE MemAvailable - RUN 중 MemAvailable 최솟값
  kernel_steady     안정 구간 (Slab + PageTables + KernelStack) 중앙값 - BASELINE 값
  combined_peak     (VmRSS + DmaBuf 증가분) 샘플 최댓값. DmaBuf는 읽은 값으로 앞을 채움
  unexplained       avail_drop_steady - dma_steady - rss_steady  
  after_dma         AFTER+1s DmaBuf - BASELINE DmaBuf (0이 아니면 종료 후 남은 것)
  after_avail       BASELINE MemAvailable - AFTER+1s MemAvailable
  lck_peak          VmLck 최댓값 = mlock으로 고정된 양 (v2.1 CSV부터)
  io_read           IoRead 최댓값 = 실행 중 저장장치에서 실제로 읽은 양(누적). 콜드 비용은 이것으로 본다
  majflt, minflt    페이지 폴트 누적 횟수(단위 없음). majflt는 미리 읽기 때문에 콜드 비용을 과소평가한다
  load_s, ttft_s    러너 로그 PyTorchObserver: 모델 로드 시간, 추론 시작부터 첫 토큰까지(초)
조건별 통계는 태그 r*(본 측정) 중 성공한 실행만 쓴다. w0(워밍업)와 실패한 실행은 뺀다.
스모크(s*)는 n=1이며 통계로 쓰지 않는다.
"""
import argparse
import json
import math
import os
import re
import sys

import pandas as pd

STEADY_FRAC = 0.3
CV_LIMIT = 0.05          # 반복 간 표준편차/평균이 이보다 크면 표시
CV_FLOOR_KIB = 1024      # 평균이 이보다 작은 지표는 편차 점검에서 제외
TEMP_MARGIN_C = 1.0      # 시작 온도가 기준을 이만큼 넘어야 표시(대기 루프를 나온 직후 다시 읽은 값이라 조금 높게 찍힘)
NAN = float('nan')

RUN_METRICS = ['hwm', 'rss_steady', 'anon_steady', 'file_steady', 'anon_peak', 'lck_peak', 'io_read',
               'dma_steady', 'dma_peak', 'dma_objs', 'avail_drop_steady', 'avail_drop_peak',
               'kernel_steady', 'combined_peak', 'unexplained', 'after_dma', 'after_avail']
EXTRA = ['duration_s', 'tokens_per_s', 'generated_tokens', 'output_bytes', 'load_s', 'ttft_s',
         'majflt', 'minflt']


def num(v):
    try:
        f = float(v)
        return f
    except (TypeError, ValueError):
        return NAN


def first_row(d, tag):
    r = d[d['Tag'] == tag]
    return r.iloc[0] if len(r) else None


def run_metrics(csv_path):
    """CSV 1개에서 지표를 계산한다. 열이 없거나 값이 없으면 NaN."""
    m = {'%s_kib' % k: NAN for k in RUN_METRICS if k != 'dma_objs'}
    m.update({'dma_objs': NAN, 'n_samples': 0, 'n_dma_samples': 0, 'zero_rows': 0,
              'majflt': NAN, 'minflt': NAN})
    d = pd.read_csv(csv_path)
    if 'Tag' not in d.columns:
        return m
    b = first_row(d, 'BASELINE')
    a1 = first_row(d, 'AFTER+1s')
    r = d[d['Tag'] == 'RUN']
    m['n_samples'] = len(r)
    if len(r) == 0 or b is None:
        return m
    t = r['Elapsed_s']
    t0, t1 = t.iloc[0], t.iloc[-1]
    s = r[t >= t1 - STEADY_FRAC * (t1 - t0)]
    m['zero_rows'] = int((r['VmRSS_KiB'] == 0).sum())

    m['hwm_kib'] = num(r['VmHWM_KiB'].max())
    m['rss_steady_kib'] = num(s['VmRSS_KiB'].median())
    m['anon_steady_kib'] = num(s['RssAnon_KiB'].median())
    m['file_steady_kib'] = num(s['RssFile_KiB'].median())
    m['anon_peak_kib'] = num(r['RssAnon_KiB'].max())
    for col, key in (('VmLck_KiB', 'lck_peak_kib'), ('IoRead_KiB', 'io_read_kib'),
                     ('MajFlt', 'majflt'), ('MinFlt', 'minflt')):
        if col in r.columns:
            m[key] = num(pd.to_numeric(r[col], errors='coerce').max())

    b_av = num(b['Sys_MemAvailable_KiB'])
    m['avail_drop_steady_kib'] = b_av - num(s['Sys_MemAvailable_KiB'].median())
    m['avail_drop_peak_kib'] = b_av - num(r['Sys_MemAvailable_KiB'].min())

    kcols = ['Sys_Slab_KiB', 'Sys_PageTables_KiB', 'Sys_KernelStack_KiB']
    if all(c in d.columns for c in kcols):
        m['kernel_steady_kib'] = sum(num(s[c].median()) - num(b[c]) for c in kcols)

    b_dma = num(b['DmaBuf_KiB'])
    dma = r['DmaBuf_KiB'].where(r['DmaBuf_KiB'] >= 0)   # 빈칸·읽기 실패(-1)는 NaN
    m['n_dma_samples'] = int(dma.notna().sum())
    if b_dma >= 0 and m['n_dma_samples'] > 0:
        delta = dma - b_dma
        sd = delta[s.index].dropna()
        m['dma_steady_kib'] = num(sd.median()) if len(sd) else num(delta.dropna().iloc[-1])
        m['dma_peak_kib'] = num(delta.max())
        objs = r['DmaBuf_Objects'].where(r['DmaBuf_Objects'] >= 0)
        m['dma_objs'] = num(objs.max()) - num(b['DmaBuf_Objects'])
        m['combined_peak_kib'] = num((r['VmRSS_KiB'] + delta.ffill().fillna(0)).max())
        m['unexplained_kib'] = m['avail_drop_steady_kib'] - m['dma_steady_kib'] - m['rss_steady_kib']
        if a1 is not None and num(a1['DmaBuf_KiB']) >= 0:
            m['after_dma_kib'] = num(a1['DmaBuf_KiB']) - b_dma
    if a1 is not None:
        m['after_avail_kib'] = b_av - num(a1['Sys_MemAvailable_KiB'])
    return m


def read_speed(run_dir, stem):
    """러너가 남긴 속도·토큰 정보(있을 때만). 형식을 모르면 비워 둔다."""
    out = {'tokens_per_s': NAN, 'generated_tokens': NAN, 'output_bytes': NAN, 'load_s': NAN, 'ttft_s': NAN}
    p = os.path.join(run_dir, stem + '_outputs.txt')
    if os.path.isfile(p):
        out['output_bytes'] = os.path.getsize(p)
    p = os.path.join(run_dir, stem + '_speed.txt')
    if os.path.isfile(p):
        try:
            out['tokens_per_s'] = float(open(p).read().strip())
        except ValueError:
            pass
    p = os.path.join(run_dir, stem + '.log')
    if os.path.isfile(p):
        txt = open(p, errors='replace').read()
        hit = re.findall(r'PyTorchObserver\s*(\{.*\})', txt)
        if hit:
            try:
                j = json.loads(hit[-1])
                if 'generated_tokens' in j:
                    out['generated_tokens'] = float(j['generated_tokens'])
                if j.get('model_load_end_ms') and j.get('model_load_start_ms'):
                    out['load_s'] = (j['model_load_end_ms'] - j['model_load_start_ms']) / 1000.0
                if j.get('first_token_ms') and j.get('inference_start_ms'):
                    out['ttft_s'] = (j['first_token_ms'] - j['inference_start_ms']) / 1000.0
                keys = ('generated_tokens', 'inference_end_ms', 'prompt_eval_end_ms')
                if math.isnan(out['tokens_per_s']) and all(k in j for k in keys):
                    dt = (j['inference_end_ms'] - j['prompt_eval_end_ms']) / 1000.0
                    if dt > 0:
                        out['tokens_per_s'] = j['generated_tokens'] / dt
            except ValueError:
                pass
    return out


def mib(v, signed=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '-'
    return ('%+.1f' if signed else '%.1f') % (v / 1024.0)


def mean_sd(vals):
    v = [x for x in vals if not math.isnan(x)]
    if not v:
        return NAN, NAN, 0
    s = pd.Series(v)
    return float(s.mean()), (float(s.std()) if len(v) > 1 else NAN), len(v)


def cell(mean, sd, n, unit_mib=True):
    if n == 0:
        return '-'
    if unit_mib:
        return '%s ± %s' % (mib(mean), mib(sd)) if n > 1 else mib(mean)
    return ('%.1f ± %.1f' % (mean, sd)) if n > 1 else ('%.1f' % mean)


def main():
    ap = argparse.ArgumentParser(description='실험 결과 폴더 요약')
    ap.add_argument('run_dir', help='results/runs/<폴더>')
    ap.add_argument('--out', default=None, help='출력 폴더 (기본: results/summary/<폴더>)')
    ap.add_argument('--brief', action='store_true', help='표준 출력에는 4줄 요지만(파일은 똑같이 만듦)')
    args = ap.parse_args()

    run_dir = os.path.normpath(args.run_dir)
    name = os.path.basename(run_dir)
    runs_tsv = os.path.join(run_dir, 'runs.tsv')
    if not os.path.isfile(runs_tsv):
        sys.exit('runs.tsv가 없습니다: %s' % run_dir)
    out_dir = args.out or os.path.join(os.path.dirname(os.path.dirname(run_dir)), 'summary', name)
    os.makedirs(out_dir, exist_ok=True)

    exp = {}
    p = os.path.join(run_dir, 'experiment.json')
    if os.path.isfile(p):
        exp = json.load(open(p, encoding='utf-8'))
    cool_to = NAN
    p = os.path.join(run_dir, 'board.toml')
    if os.path.isfile(p):
        hit = re.search(r'^\s*cool_to_c\s*=\s*([\d.]+)', open(p, encoding='utf-8').read(), re.M)
        cool_to = float(hit.group(1)) if hit else NAN
    state = '?'
    p = os.path.join(run_dir, 'progress.log')
    if os.path.isfile(p):
        hit = re.findall(r'종료: (\w+)', open(p, encoding='utf-8').read())
        state = hit[-1] if hit else '끝나지 않음'

    # ---- 실행별 ----
    runs = pd.read_csv(runs_tsv, sep='\t', dtype=str).fillna('')
    rows = []
    for _, r in runs.iterrows():
        stem = '%s_%s' % (r['condition'], r['tag'])
        ok = r['exit'] == '0' and r['timed_out'] == 'False'
        row = {'condition': r['condition'], 'tag': r['tag'], 'ok': ok, 'exit': r['exit'],
               'timed_out': r['timed_out'], 'duration_s': num(r['duration_s']),
               'temp_start_c': num(r['temp_start_c']), 'temp_end_c': num(r['temp_end_c'])}
        csv_path = os.path.join(run_dir, stem + '.csv')
        if os.path.isfile(csv_path):
            row.update(run_metrics(csv_path))
        row.update(read_speed(run_dir, stem))
        rows.append(row)
    R = pd.DataFrame(rows)
    if R.empty:  # [11/24] 실행이 하나도 기록되지 않은 폴더(시작 직후 실패)
        md = '# 요약: %s\n\n- 상태: %s · 기록된 실행 0회 (progress.log 확인)\n' % (name, state)
        open(os.path.join(out_dir, 'summary.md'), 'w', encoding='utf-8').write(md)
        json.dump({'run': name, 'state': state, 'smoke': bool(exp.get('smoke')), 'noise_avail_sd_kib': None,
                   'flags': ['실행 0회: 기록된 실행이 없음 → progress.log 확인'], 'expect': []},
                  open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(md if not args.brief else '요약 파일: %s\n상태: %s · 기록된 실행 0회' % (os.path.join(out_dir, 'summary.md'), state))
        return
    R.to_csv(os.path.join(out_dir, 'summary_runs.tsv'), sep='\t', index=False, float_format='%.3f')

    # ---- 조건별 ----
    metric_cols = [c for c in R.columns if c.endswith('_kib')] + ['dma_objs'] + EXTRA
    conds, cstats = [], {}
    for cname in list(dict.fromkeys(R['condition'])):
        g = R[(R['condition'] == cname) & R['ok'] & R['tag'].str.match(r'^[rs]\d+$')]
        st = {'condition': cname, 'n': len(g)}
        for c in metric_cols:
            if c in g.columns:
                st[c + '_mean'], st[c + '_sd'], st[c + '_n'] = mean_sd([num(x) for x in g[c]])
        conds.append(st)
        cstats[cname] = st
    C = pd.DataFrame(conds)
    C.to_csv(os.path.join(out_dir, 'summary_cond.tsv'), sep='\t', index=False, float_format='%.3f')

    # ---- 자동 점검 ----
    flags = []
    for _, r in R[~R['ok']].iterrows():
        flags.append('실패: %s_%s (exit=%s, timed_out=%s) → 해당 .log 끝부분 확인'
                     % (r['condition'], r['tag'], r['exit'], r['timed_out']))
    if 'zero_rows' in R.columns and R['zero_rows'].fillna(0).sum() > 0:
        flags.append('0행: VmRSS가 0인 RUN 행이 있음(좀비 0행 버그 재발 의심)')
    concurrent_conds = {c['name'] for c in exp.get('conditions', []) if int(c.get('concurrent', 1) or 1) > 1}
    noise = NAN
    if 'control' in cstats and cstats['control']['n'] > 1:
        noise = cstats['control'].get('avail_drop_steady_kib_sd', NAN)
    elif not exp.get('smoke'):
        flags.append('대조 없음: control 실행이 없어 측정 잡음을 계산할 수 없음')
    for _, r in R[R['ok'] & (R['output_bytes'] == 0)].iterrows():
        flags.append('빈 출력: %s_%s의 출력 파일이 0바이트' % (r['condition'], r['tag']))
    for st in conds:
        if st['condition'] == 'control' or st['n'] < 2:
            continue
        for k in ('hwm_kib', 'rss_steady_kib', 'dma_steady_kib'):
            mu, sd = st.get(k + '_mean', NAN), st.get(k + '_sd', NAN)
            if not math.isnan(mu) and not math.isnan(sd) and abs(mu) > CV_FLOOR_KIB and sd / abs(mu) > CV_LIMIT:
                flags.append('편차: %s의 %s 표준편차/평균 = %.1f%% (기준 %.0f%%)'
                             % (st['condition'], k, 100 * sd / abs(mu), 100 * CV_LIMIT))
        ad = st.get('after_dma_kib_mean', NAN)
        if st['condition'] in concurrent_conds:
            ad = NAN  # 동시 실행: 첫 프로세스가 끝난 뒤에도 추가 프로세스가 돌고 있어 잔량이 정상이다
        if not math.isnan(ad) and abs(ad) > 1024:
            flags.append('잔량: %s 종료 1초 뒤 DMA-BUF가 기준보다 %s MiB' % (st['condition'], mib(ad, True)))
    if not math.isnan(cool_to):
        hot = R[R['temp_start_c'] > cool_to + TEMP_MARGIN_C]
        for _, r in hot.iterrows():
            flags.append('온도: %s_%s가 %.1f°C에서 시작 (기준 %.1f°C + 여유 %.1f)'
                         % (r['condition'], r['tag'], r['temp_start_c'], cool_to, TEMP_MARGIN_C))
    if 'n_dma_samples' in R.columns:
        nd = R[(R['condition'] != 'control') & (R['n_dma_samples'].fillna(0) == 0)]
        if len(nd):
            flags.append('DMA-BUF: 값을 한 번도 못 읽은 실행 %d개 (sudo 규칙 확인)' % len(nd))

    # ---- 예측 대조 ----
    checks = []
    for e in exp.get('expect', []):
        key = e['metric'] + '_mean'
        a = cstats.get(e['condition'], {})
        val = a.get(key, NAN) if a.get('n', 0) else NAN
        if 'minus' in e:
            b = cstats.get(e['minus'], {})
            val = val - (b.get(key, NAN) if b.get('n', 0) else NAN)
        if math.isnan(val):
            verdict = 'NA'
        elif ('min' in e and val < e['min']) or ('max' in e and val > e['max']):
            verdict = 'OUT'
        else:
            verdict = 'OK'
        checks.append({'id': e['id'], 'what': e.get('what', ''), 'metric': e['metric'],
                       'condition': e['condition'], 'minus': e.get('minus'),
                       'min': e.get('min'), 'max': e.get('max'),
                       'value': None if math.isnan(val) else val, 'verdict': verdict,
                       'on_out': e.get('on_out', 'escalate')})

    json.dump({'run': name, 'state': state, 'smoke': bool(exp.get('smoke')),
               'noise_avail_sd_kib': None if math.isnan(noise) else noise,
               'flags': flags, 'expect': checks},
              open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    # ---- summary.md ----
    L = []
    L.append('# 요약: %s' % name)
    L.append('')
    L.append('- 실험: %s%s' % (exp.get('name', '(experiment.json 없음)'), ' **[스모크: 통계로 쓰지 말 것]**' if exp.get('smoke') else ''))
    L.append('- 상태: %s · 실행 %d회 중 성공 %d회' % (state, len(R), int(R['ok'].sum())))
    L.append('- 측정 잡음(control의 ΔAvail 표준편차): %s MiB' % mib(noise))
    L.append('')
    L.append('## 조건별 (MiB, 평균 ± 표준편차, w0 제외)')
    L.append('')
    head = ['조건', 'n', 'HWM', 'RSS 안정', 'Anon 안정', 'Anon 최대', 'File 안정', 'ΔDMA 안정',
            'ΔAvail 안정', 'ΔAvail 최대', '설명 안 됨', 'tok/s', '시간(s)']
    keys = ['hwm_kib', 'rss_steady_kib', 'anon_steady_kib', 'anon_peak_kib', 'file_steady_kib',
            'dma_steady_kib', 'avail_drop_steady_kib', 'avail_drop_peak_kib', 'unexplained_kib']
    L.append('| ' + ' | '.join(head) + ' |')
    L.append('|' + '---|' * len(head))
    for st in conds:
        cells = [st['condition'], str(st['n'])]
        for k in keys:
            cells.append(cell(st.get(k + '_mean', NAN), st.get(k + '_sd', NAN), st.get(k + '_n', 0)))
        for k in ('tokens_per_s', 'duration_s'):
            cells.append(cell(st.get(k + '_mean', NAN), st.get(k + '_sd', NAN), st.get(k + '_n', 0), False))
        L.append('| ' + ' | '.join(cells) + ' |')
    L.append('')
    L.append('## 로드·잠금·I/O (평균 ± 표준편차, w0 제외)')
    L.append('')
    L.append('| 조건 | VmLck 최대(MiB) | 디스크 읽기(MiB) | majflt | 로드(s) | TTFT(s) | 생성 토큰 |')
    L.append('|---|---|---|---|---|---|---|')
    for st in conds:
        cells = [st['condition']]
        for k in ('lck_peak_kib', 'io_read_kib'):
            cells.append(cell(st.get(k + '_mean', NAN), st.get(k + '_sd', NAN), st.get(k + '_n', 0)))
        for k in ('majflt', 'load_s', 'ttft_s', 'generated_tokens'):
            cells.append(cell(st.get(k + '_mean', NAN), st.get(k + '_sd', NAN), st.get(k + '_n', 0), False))
        L.append('| ' + ' | '.join(cells) + ' |')
    L.append('')
    L.append('## 예측 대조')
    L.append('')
    if checks:
        L.append('| id | 판정 | 값(MiB) | 범위(MiB) | 벗어나면 | 내용 |')
        L.append('|---|---|---|---|---|---|')
        for c in checks:
            unit = c['metric'].endswith('_kib')
            f = (lambda v: mib(float(v), True)) if unit else (lambda v: '%.1f' % v)
            rng = '%s ~ %s' % (f(c['min']) if c['min'] is not None else '', f(c['max']) if c['max'] is not None else '')
            L.append('| %s | **%s** | %s | %s | %s | %s |' % (
                c['id'], c['verdict'], f(c['value']) if c['value'] is not None else '-', rng, c['on_out'], c['what']))
    else:
        L.append('(이 실험에는 예측 항목이 없음)')
    L.append('')
    L.append('## 자동 점검')
    L.append('')
    L.extend(['- ' + f for f in flags] if flags else ['- 이상 없음'])
    L.append('')
    L.append('지표 정의는 scripts/summarize.py 머리말. 원값(KiB)은 summary_runs.tsv, summary_cond.tsv.')
    md = '\n'.join(L) + '\n'
    open(os.path.join(out_dir, 'summary.md'), 'w', encoding='utf-8').write(md)
    if args.brief:
        n_ok = sum(1 for c in checks if c['verdict'] == 'OK')
        rest = ''.join(' / %s %s(on_out=%s)' % (c['verdict'], c['id'], c['on_out']) for c in checks if c['verdict'] != 'OK')
        print('요약 파일: %s' % os.path.join(out_dir, 'summary.md'))
        print('상태: %s · 성공 %d/%d%s' % (state, int(R['ok'].sum()), len(R), ' · 스모크' if exp.get('smoke') else ''))
        print('예측: OK %d개%s' % (n_ok, rest))
        print('자동 점검: ' + ('; '.join(flags) if flags else '이상 없음'))
    else:
        print(md)
        print('저장: %s' % out_dir)


if __name__ == '__main__':
    main()
