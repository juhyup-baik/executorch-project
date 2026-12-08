#!/usr/bin/env python3
"""토큰별 시간(꼬리 지연) 계산. tok_time.sh가 남긴 <실행>_tok.tsv + 로그의 PyTorchObserver를 쓴다.
사용: python3 scripts/analysis/token_latency.py results/runs/<폴더> [--bin 1024]
- 첫 토큰 시각(first_token_ms) 뒤의 read 사이 간격 = 토큰 하나 시간으로 본다(read 한 번 = 토큰 하나. 개수는 n_reads로 확인)
- 출력: 조건별 p50/p95/p99/최대(ms), read 수, 새 생성 토큰 수(seq_len − prompt_tokens 추정은 하지 않고 read 수만)
- --bin N: 위치(프롬프트 토큰 + i) N개 단위로 p50/p95를 따로(긴 대화에서 문맥 길이별 변화)
summarize.py 값이 아니므로 보고에는 '이 스크립트의 계산'으로 적는다
"""
import glob, json, os, re, sys
from collections import defaultdict

def pct(v, q):
    v = sorted(v); k = (len(v) - 1) * q; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

def main(run_dir, binsz=0):
    per = defaultdict(list); bins = defaultdict(lambda: defaultdict(list))
    for rec in sorted(glob.glob(os.path.join(run_dir, '*_tok.tsv'))):
        stem = rec[:-len('_tok.tsv')]; name = os.path.basename(stem)
        cond = name.rsplit('_', 1)[0]
        log = stem + '.log'
        if not os.path.exists(log):
            continue
        hit = re.findall(r'PyTorchObserver\s*(\{.*\})', open(log, errors='replace').read())
        if not hit:
            continue
        j = json.loads(hit[-1]); ft = j['first_token_ms'] * 1_000_000; pt = int(j.get('prompt_tokens', 0))
        ts = [int(l.split('\t')[0]) for l in open(rec) if l.strip()]
        after = [t for t in ts if t >= ft - 5_000_000]  # 첫 토큰 read는 first_token_ms 직후(5 ms 여유)
        if len(after) < 3:
            continue
        gaps = [(b - a) / 1e6 for a, b in zip(after, after[1:])]
        per[cond].append(dict(n=len(after), p50=pct(gaps, .5), p95=pct(gaps, .95), p99=pct(gaps, .99), mx=max(gaps)))
        if binsz:
            for i, g in enumerate(gaps):
                bins[cond][(pt + i + 1) // binsz].append(g)
    print('| 조건 | 실행 수 | read 수(평균) | p50 ms | p95 ms | p99 ms | 최대 ms | p99/p50 |')
    print('|---|---|---|---|---|---|---|---|')
    for c, rs in per.items():
        m = lambda k: sum(r[k] for r in rs) / len(rs)
        print(f'| {c} | {len(rs)} | {m("n"):.0f} | {m("p50"):.1f} | {m("p95"):.1f} | {m("p99"):.1f} | {m("mx"):.1f} | {m("p99")/m("p50"):.2f} |')
    if binsz:
        print(f'\n위치 {binsz}개 단위(모든 실행 합침)\n\n| 조건 | 위치 구간 | n | p50 ms | p95 ms |\n|---|---|---|---|---|')
        for c, bs in bins.items():
            for b in sorted(bs):
                g = bs[b]
                if len(g) >= 20:
                    print(f'| {c} | {b*binsz}~{(b+1)*binsz-1} | {len(g)} | {pct(g,.5):.1f} | {pct(g,.95):.1f} |')

if __name__ == '__main__':
    a = sys.argv[1:]; b = 0
    if '--bin' in a:
        i = a.index('--bin'); b = int(a[i + 1]); del a[i:i + 2]
    main(a[0], b)
