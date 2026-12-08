#!/usr/bin/env python3
"""두 조건의 출력이 바이트까지 같은지, 다르면 처음 어디서 갈리는지.
사용:
  NPU(M1′ 대화 N개, <조건>_<태그>_outputs.txt.s<k>):  python3 scripts/analysis/output_match.py npu <폴더> <조건A> <조건B> [--tag r1]
  CPU(llama_main, 로그에서 시간 줄을 뺀 나머지):        python3 scripts/analysis/output_match.py cpu <폴더> <접두A> <접두B> [--tag r1]
    CPU 조건 이름은 <접두>NN(예: base_q01, k1_q01). 시간 정보 줄(I 00:00:00 ...)과 PyTorchObserver 줄은 뺀다
- 출력: 항목별 같음/다름, 첫 차이 바이트 위치, 첫 차이 단어 위치(공백 단위), 바이트 수. 마지막 줄에 같음 n/N
- 토큰 ID가 아니라 바이트 비교다(러너가 토큰 ID를 내지 않음). 바이트가 같으면 같은 문장이다
"""
import glob, os, re, sys

# [11/27 수정] ExecuTorch 로그(I 00:00:00.000 ...)와 absl/glog 형식(E0000 00:00:1795...  pid re2.cc:...) 둘 다 시간 줄로 뺀다
TIME_LINE = re.compile(r'^[IWEF](\d{4})? \d{2}:\d{2}[:.]\d|PyTorchObserver')

def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1

def words_before(a, i):
    return len(a[:i].split())

def cpu_text(path):
    return ''.join(l for l in open(path, errors='replace') if not TIME_LINE.search(l)).encode()

def main(mode, d, ca, cb, tag='r1'):
    pairs = []
    if mode == 'npu':
        for fa in sorted(glob.glob(os.path.join(d, f'{ca}_{tag}_outputs.txt.s*')), key=lambda p: int(p.rsplit('.s', 1)[1])):
            k = fa.rsplit('.s', 1)[1]
            fb = os.path.join(d, f'{cb}_{tag}_outputs.txt.s{k}')
            if os.path.exists(fb):
                pairs.append((f's{k}', open(fa, 'rb').read(), open(fb, 'rb').read()))
    else:
        for fa in sorted(glob.glob(os.path.join(d, f'{ca}[0-9][0-9]_{tag}.log'))):
            k = os.path.basename(fa)[len(ca):len(ca) + 2]
            fb = os.path.join(d, f'{cb}{k}_{tag}.log')
            if os.path.exists(fb):
                pairs.append((f'q{k}', cpu_text(fa), cpu_text(fb)))
    same = 0
    print(f'| 항목 | 결과 | 첫 차이 바이트 | 첫 차이 단어 | 바이트 {ca} / {cb} |\n|---|---|---|---|---|')
    for name, a, b in pairs:
        i = first_diff(a, b)
        if i < 0:
            same += 1; print(f'| {name} | 같음 | | | {len(a)} / {len(b)} |')
        else:
            print(f'| {name} | 다름 | {i} | {words_before(a.decode(errors="replace"), i)} | {len(a)} / {len(b)} |')
    print(f'\n같음 {same}/{len(pairs)}')

if __name__ == '__main__':
    a = sys.argv[1:]; tag = 'r1'
    if '--tag' in a:
        i = a.index('--tag'); tag = a[i + 1]; del a[i:i + 2]
    main(a[0], a[1], a[2], a[3], tag)
