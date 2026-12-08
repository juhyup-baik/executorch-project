#!/usr/bin/env python3
"""발표 그림 데이터·그림 + 보고서용 숫자 원천 한 파일.
사용(맥 저장소 루트): .venv/bin/python scripts/analysis/report_figs.py [--n1 <N1 결과 폴더 이름>]
출력: figures/report/*.png, figures/report/*.csv, docs/report/numbers.md
- 숫자는 results/summary/<폴더>/summary_cond.tsv(summarize.py)와 results/runs/<폴더>/*.log(PyTorchObserver 토큰 수)에서만 읽는다
- 디코드 구간 읽기는 scripts/analysis/phase_split.py와 같은 방법(이 스크립트의 계산)
"""
import csv, glob, json, os, re, sys
from collections import defaultdict
ROOT = os.getcwd()
SUM = os.path.join(ROOT, 'results', 'summary'); RUNS = os.path.join(ROOT, 'results', 'runs')
FIG = os.path.join(ROOT, 'figures', 'report'); DOC = os.path.join(ROOT, 'docs', 'report')
MiB = 1024.0

def cond_table(folder):
    p = os.path.join(SUM, folder, 'summary_cond.tsv')
    with open(p) as f:
        return {r['condition']: r for r in csv.DictReader(f, delimiter='\t')}

def val(folder, cond, metric):
    v = cond_table(folder)[cond].get(metric + '_mean', '')
    return float(v) if v not in ('', 'nan', 'NaN') else float('nan')

def tokens(folder, cond, tag='r1'):
    t = open(os.path.join(RUNS, folder, f'{cond}_{tag}.log'), errors='replace').read()
    j = json.loads(re.findall(r'PyTorchObserver\s*(\{.*\})', t)[-1])
    return int(j['prompt_tokens']), int(j['generated_tokens'])

# ---------------- K1 식 대 측정 ----------------
K1_LEN, K1_MAX, K1_TAIL, K1_PMAX = ('20261126_171113_cpu_1b_k1_len', '20261127_125608_cpu_1b_k1_maxprompt',
                                     '20261127_151431_cpu_1b_k1_tail', '20261128_015117_cpu_1b_k1_pmax')
K1_POINTS = [  # (폴더, K1 조건, 같은 폴더의 기준 짧은 실행 조건 또는 (폴더, 조건))
    (K1_LEN, 'k1_gen', 'k1_short'), (K1_LEN, 'k1_p120', 'k1_short'), (K1_LEN, 'k1_p380', 'k1_short'),
    (K1_MAX, 'k1_p1000', 'k1_short'), (K1_MAX, 'k1_p1950', 'k1_short'),
    (K1_TAIL, 'k1_tt', (K1_LEN, 'k1_short')), (K1_TAIL, 'k1_fill', (K1_LEN, 'k1_short')),
    (K1_PMAX, 'k1_pmax', 'k1_short')]

def k1_model(L, P):  # MiB. K1 필요량 식: min(L, 2047) × 104 KiB + P × 64 KiB
    return min(L, 2047) * 104 / MiB + P * 64 / MiB

def k1_rows():
    rows = []
    for folder, cond, ref in K1_POINTS:
        rf, rc = (folder, ref) if isinstance(ref, str) else ref
        meas = (val(folder, cond, 'anon_peak_kib') - val(rf, rc, 'anon_peak_kib')) / MiB
        L, G = tokens(folder, cond)
        base = cond.replace('k1_', 'base_')
        saving = (val(folder, cond, 'anon_peak_kib') - val(folder, base, 'anon_peak_kib')) / MiB if base in cond_table(folder) else float('nan')
        rows.append(dict(folder=folder, cond=cond, L=L, G=G, P=L + G, model=k1_model(L, L + G), measured=meas, saving=saving))
    return rows

# ---------------- 대화 수 대 메모리 (N1) ----------------
def n1_rows(folder):
    rows = []
    for line, pre in (('E0 프로세스 N개', 'p_'), ('M1′ (E0)', 'm_'), ('C1′ + M1′', 'cm_')):
        for n in range(1, 5):
            c = f'{pre}{n}'
            if c in cond_table(folder):
                rows.append(dict(line=line, N=n, avail_peak=val(folder, c, 'avail_drop_peak_kib') / MiB,
                                 dma_peak=val(folder, c, 'dma_peak_kib') / MiB, anon=val(folder, c, 'anon_steady_kib') / MiB,
                                 file=val(folder, c, 'file_steady_kib') / MiB))
    return rows

def n1_skips(folder):
    out = {}
    p = os.path.join(RUNS, folder, 'runs.tsv')
    if os.path.exists(p):
        for r in csv.DictReader(open(p), delimiter='\t'):
            if 'skipped' in (r.get('extra') or ''):
                out.setdefault(r['condition'], []).append(r['extra'])
    return out

# ---------------- S2 압박 읽기 ----------------
S2_FOLDER, C1P_FOLDER = '20261128_012834_npu_1b_s2_pressure', '20261128_024252_npu_1b_s2_pressure'

def phase(folder):
    sys.path.insert(0, os.path.join(ROOT, 'scripts', 'analysis'))
    import importlib, io, contextlib
    ps = importlib.import_module('phase_split')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ps.main(os.path.join(RUNS, folder))
    rows = {}
    for line in buf.getvalue().splitlines():
        m = re.match(r'\| (\S+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|', line)
        if m:
            rows[m.group(1)] = dict(load_read=float(m.group(4)), dec_read=float(m.group(6)))
    return rows

def s2_rows():
    rows = []
    for folder, conds in ((S2_FOLDER, ('s2_free', 's2_mem')), (C1P_FOLDER, ('s1_free', 's1_mem'))):
        ph = phase(folder)
        for c in conds:
            rows.append(dict(folder=folder, cond=c, tok_s=val(folder, c, 'tokens_per_s'), io_total=val(folder, c, 'io_read_kib') / MiB,
                             file=val(folder, c, 'file_steady_kib') / MiB, dec_read=ph.get(c, {}).get('dec_read', 0.0),
                             load_read=ph.get(c, {}).get('load_read', 0.0)))
    return rows

def write_csv(name, rows):
    if rows:
        with open(os.path.join(FIG, name), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def figs(k1, n1, s2):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['AppleGothic', 'NanumGothic', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
    # 1) K1
    fig, ax = plt.subplots(figsize=(5, 4.5))
    xs = [r['model'] for r in k1]; ys = [r['measured'] for r in k1]
    ax.plot([0, max(xs + ys) * 1.05], [0, max(xs + ys) * 1.05], color='gray', lw=1, ls='--', label='y = x')
    ax.scatter(xs, ys, zorder=3)
    for r in k1:
        ax.annotate(f"L{r['L']}+G{r['G']}", (r['model'], r['measured']), fontsize=7, xytext=(4, -10), textcoords='offset points')
    ax.set_xlabel('식: min(L,2047)×104 KiB + P×64 KiB (MiB)'); ax.set_ylabel('측정: K1 RssAnon 증가 (MiB)')
    ax.set_title('K1 (CPU 1B, 8k 창): 식 대 측정'); ax.legend(loc='upper left'); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'k1_model_vs_measured.png'), dpi=200); plt.close(fig)
    # 2) N1
    if n1:
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        for line in dict.fromkeys(r['line'] for r in n1):
            pts = [(r['N'], r['avail_peak']) for r in n1 if r['line'] == line]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', label=line)
        ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel('유지하는 대화 수 N'); ax.set_ylabel('시스템 ΔMemAvailable 최대 (MiB)')
        ax.set_title('대화 수 대 메모리 (NPU 1B kv 256)'); ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'conversations_vs_memory.png'), dpi=200); plt.close(fig)
    # 3) S2
    fig, ax = plt.subplots(figsize=(5.5, 4))
    labels = [r['cond'].replace('s1', 'C1′').replace('s2', 'S2') for r in s2]
    ax.bar(labels, [r['io_total'] for r in s2]); ax.set_yscale('symlog', linthresh=10)
    for i, r in enumerate(s2):
        ax.annotate(f"{r['io_total']:,.0f} MiB\n{r['tok_s']:.2f} tok/s", (i, max(r['io_total'], 1)), ha='center', fontsize=7, xytext=(0, 3), textcoords='offset points')
    ax.set_ylabel('실행 1회 디스크 읽기 (MiB, 로그 눈금)'); ax.set_title('압박(MemAvailable 약 300 MiB)에서 디스크 읽기')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 's2_pressure_reads.png'), dpi=200); plt.close(fig)

# ---------------- 보고서용 숫자 원천 ----------------
NUMBERS = [  # (구역, 설명, 폴더, 조건, 지표, 빼는 조건 또는 None, 단위)
    ('C1′', 'S1 − S0 ΔDMA 안정', '20261124_220721_npu_1b_placement', 's1', 'dma_steady_kib', 's0', 'MiB'),
    ('C1′', 'S1 − S0 ΔAvail 안정', '20261124_220721_npu_1b_placement', 's1', 'avail_drop_steady_kib', 's0', 'MiB'),
    ('C1′', 'S1 − S0 RssFile 안정', '20261124_220721_npu_1b_placement', 's1', 'file_steady_kib', 's0', 'MiB'),
    ('C1′', 'S1 RssFile 안정(절대값)', '20261124_220721_npu_1b_placement', 's1', 'file_steady_kib', None, 'MiB'),
    ('C1′', 'S1 − S0 tok/s', '20261124_220721_npu_1b_placement', 's1', 'tokens_per_s', 's0', 'tok/s'),
    ('C1′', '198토큰 TTFT C1′ − E0 (웜)', '20261127_183508_npu_1b_c1p_ttft', 'c1p_warm', 'ttft_s', 'e0_warm', 's'),
    ('C1′', '198토큰 TTFT C1′ − E0 (콜드)', '20261127_183508_npu_1b_c1p_ttft', 'c1p_cold', 'ttft_s', 'e0_cold', 's'),
    ('C1′', '콜드 로드 C1′ − E0', '20261127_183508_npu_1b_c1p_ttft', 'c1p_cold', 'load_s', 'e0_cold', 's'),
    ('S2', 'S2 − S1 ΔDMA 안정', '20261127_074305_npu_1b_placement', 's2', 'dma_steady_kib', 's1', 'MiB'),
    ('S2', 'S2 − S1 RssFile 안정', '20261127_074305_npu_1b_placement', 's2', 'file_steady_kib', 's1', 'MiB'),
    ('S2', 'S2 − S1 ΔAvail 안정', '20261127_074305_npu_1b_placement', 's2', 'avail_drop_steady_kib', 's1', 'MiB'),
    ('S2', 'S2 tok/s', '20261127_074305_npu_1b_placement', 's2', 'tokens_per_s', None, 'tok/s'),
    ('S2', 'S0 tok/s', '20261127_074305_npu_1b_placement', 's0', 'tokens_per_s', None, 'tok/s'),
    ('S2', '압박 S2 실행 1회 디스크 읽기', S2_FOLDER, 's2_mem', 'io_read_kib', None, 'MiB'),
    ('M1′', 'kv 256 대화 2 − 1 RssAnon', '20261124_214247_npu_1b_m1', 's2_m1', 'anon_steady_kib', 's1', 'MiB'),
    ('M1′', 'kv 256 대화 2 − 1 ΔDMA', '20261124_214247_npu_1b_m1', 's2_m1', 'dma_steady_kib', 's1', 'MiB'),
    ('M1′', 'kv 256 프로세스 2개 − 대화 2개 ΔAvail', '20261124_214247_npu_1b_m1', 's2_proc', 'avail_drop_steady_kib', 's2_m1', 'MiB'),
    ('M1′', 'kv 2048 대화 2 − 1 RssAnon', '20261127_181908_npu_1b_m1_2048', 's2_m1', 'anon_steady_kib', 's1', 'MiB'),
    ('M1′', '다시 읽기 kv 기록 198토큰 TTFT', '20261124_151754_npu_1b_reprefill', 'h200', 'ttft_s', None, 's'),
    ('M1′', '다시 읽기 hybrid 기록 198토큰 TTFT', '20261126_181813_npu_1b_reprefill_hyb', 'h200', 'ttft_s', None, 's'),
    ('K1', '8k 프롬프트 1 + 생성 33 절감(RssAnon 안정)', '20261125_051033_cpu_1b_k1', 'k1_8k', 'anon_steady_kib', 'base_8k', 'MiB'),
    ('K1', '4k 같은 조건 절감', '20261125_051033_cpu_1b_k1', 'k1_4k', 'anon_steady_kib', 'base_4k', 'MiB'),
    ('K1', '2k 같은 조건 절감', '20261125_051033_cpu_1b_k1', 'k1_2k', 'anon_steady_kib', 'base_2k', 'MiB'),
    ('K1', '8k tok/s K1 − 기존', '20261125_051033_cpu_1b_k1', 'k1_8k', 'tokens_per_s', 'base_8k', 'tok/s'),
    ('K1', '8k 창 채움(32 + 7,899) 절감(RssAnon 최대)', K1_TAIL, 'k1_fill', 'anon_peak_kib', 'base_fill', 'MiB'),
    ('F8', '압박 tok/s C1′ − E0', '20261126_225651_npu_1b_pressure', 'c1p_mem', 'tokens_per_s', 'e0_mem', 'tok/s'),
    ('F8', '휘젓기 + CPU 분리 tok/s C1′ − E0', '20261127_221958_npu_1b_pressure_churnpin', 'c1p_churnpin', 'tokens_per_s', 'e0_churnpin', 'tok/s'),
]

def fmt(v, unit):
    return f'{v:,.2f}' if unit in ('tok/s', 's') else f'{v:,.1f}'

def numbers_md(k1, n1, n1_folder, s2):
    L = ['# 보고서용 숫자 원천 (자동 생성: scripts/analysis/report_figs.py)', '',
         '숫자는 `results/summary/<폴더>/summary_cond.tsv`(조건별 평균)에서 읽었다. 손으로 고치지 말고 스크립트를 다시 돌린다.', '',
         '| 구역 | 항목 | 값 | 단위 | 폴더 | 조건 |', '|---|---|---|---|---|---|']
    for sec, desc, folder, c, m, minus, unit in NUMBERS:
        try:
            v = val(folder, c, m)
            if minus:
                v -= val(folder, minus, m)
            if m.endswith('_kib'):
                v /= MiB
            L.append(f'| {sec} | {desc} | {fmt(v, unit)} | {unit} | `{folder}` | {c}{" − " + minus if minus else ""} |')
        except (KeyError, FileNotFoundError) as e:
            L.append(f'| {sec} | {desc} | (없음: {e}) | | `{folder}` | {c} |')
    L += ['', '## K1 식 대 측정 (8k 창, RssAnon 최대, 짧은 실행 대비)', '', '| 조건 | L | G | P | 식 | 측정 | 차이 | 절감(K1 − 기존) | 폴더 |', '|---|---|---|---|---|---|---|---|---|']
    for r in k1:
        L.append(f"| {r['cond']} | {r['L']} | {r['G']} | {r['P']} | {r['model']:.1f} | {r['measured']:.1f} | {r['measured'] - r['model']:+.1f} | {r['saving']:.1f} | `{r['folder']}` |")
    L += ['', '## S2 압박 (디코드 구간 읽기는 phase_split 방법, 이 스크립트의 계산)', '', '| 조건 | tok/s | 실행 1회 읽기 MiB | 로드~첫 토큰 읽기 | 디코드 읽기 | RssFile 안정 | 폴더 |', '|---|---|---|---|---|---|---|']
    for r in s2:
        L.append(f"| {r['cond']} | {r['tok_s']:.2f} | {r['io_total']:,.1f} | {r['load_read']:,.1f} | {r['dec_read']:,.2f} | {r['file']:.1f} | `{r['folder']}` |")
    if n1:
        L += ['', f'## 대화 수 대 메모리 (N1, `{n1_folder}`)', '', '| 선 | N | ΔAvail 최대 | ΔDMA 최대 | RssAnon 안정 | RssFile 안정 |', '|---|---|---|---|---|---|']
        for r in n1:
            L.append(f"| {r['line']} | {r['N']} | {r['avail_peak']:.1f} | {r['dma_peak']:.1f} | {r['anon']:.1f} | {r['file']:.1f} |")
        sk = n1_skips(n1_folder)
        if sk:
            L += ['', '생략된 프로세스(runs.tsv extra): ' + '; '.join(f'{k}: {", ".join(v)}' for k, v in sk.items())]
    else:
        L += ['', '## 대화 수 대 메모리 (N1): 아직 없음 — N1 측정 뒤 `--n1 <폴더>`로 다시 돌린다']
    return '\n'.join(L) + '\n'

def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(DOC, exist_ok=True)
    a = sys.argv[1:]; n1_folder = a[a.index('--n1') + 1] if '--n1' in a else None
    k1 = k1_rows(); s2 = s2_rows(); n1 = n1_rows(n1_folder) if n1_folder else []
    write_csv('k1_model_vs_measured.csv', k1); write_csv('s2_pressure_reads.csv', s2); write_csv('conversations_vs_memory.csv', n1)
    figs(k1, n1, s2)
    open(os.path.join(DOC, 'numbers.md'), 'w').write(numbers_md(k1, n1, n1_folder, s2))
    print('그림:', sorted(os.listdir(FIG))); print('숫자:', os.path.join('docs', 'report', 'numbers.md'))

if __name__ == '__main__':
    main()
