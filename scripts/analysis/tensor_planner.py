#!/usr/bin/env python3
"""활성 텐서 배치 분석: ExecuTorch 메모리 플래너의 개선 여지 (2026-11-24)

    python scripts/analysis/tensor_planner.py --selftest            # torch 없이 계산 함수만 검증
    python scripts/analysis/tensor_planner.py --model mv2 --delegate none
    python scripts/analysis/tensor_planner.py --model stories110m --delegate xnnpack --prefill 128
    python scripts/analysis/tensor_planner.py --all                  # 분석 조건 전부

결과: results/tensor_analysis/<모델>_<위임>_p<prefill>/
    summary.json   이 조건의 한 줄(아래 지표)
    tensors.tsv    플래너가 배치한 텐서 전부(수명, 크기, 오프셋, 종류)
    trace.json     ExecuTorch activation_memory_profiler 그림 파일(chrome://tracing 또는 Perfetto로 열기)
results/tensor_analysis/table.md  조건별 표(실행할 때마다 다시 만듦)

지표 정의 (바이트, 메모리 영역 mem_id별로 계산한 뒤 합산)
  naive      MemoryPlanningAlgorithmSuite(algo_list=[naive])로 다시 계획한 크기(재사용 없음)
  current    기본 설정(algo_list=[greedy], ExecuTorch ff2930f memory_planning.py:1157)의 non_const_buffer_sizes
  gbso       같은 텐서·같은 수명으로 "크기 큰 순 + 가장 낮은 빈 오프셋" 배치(Pisarchyk & Lee 2020, Greedy by Size
             for Offset Calculation)를 이 스크립트가 다시 계산한 크기 = 실제로 달성 가능한 대안 1개
  lower      시점별로 살아 있는 텐서들이 차지하는 바이트의 최댓값(배치와 무관한 이론 하한)
             - 별칭(view, storage_base)은 같은 바이트를 공유하므로 "살아 있는 바이트 구간의 합집합"으로 센다
  headroom   current - lower (그 영역에서 어떤 배치 알고리즘으로도 더 줄일 수 없는 선 위의 양)
  여지 %      headroom / current
텐서 종류: activation(중간 텐서) / input / output / mutable_buffer(KV cache 등, 끝까지 살아 있음)
          activation_only 지표는 mutable_buffer를 뺀 영역 사용량으로 다시 계산한 값(하한·gbso만; current는 분리 불가)
가중치·상수(const)는 플래너 대상이 아니라 제외된다.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_ROOT = os.path.join(REPO, 'results', 'tensor_analysis')
MiB = 1024.0 * 1024.0


# ---------------------------------------------------------------- 순수 계산 (torch 없이 검증)
def live_bytes_peak(tensors):
    """시점별 살아 있는 바이트의 최댓값과 그 시점.
    tensors: dict 목록 {start, end, size, offset(없으면 None)}. 수명은 [start, end] 닫힌 구간(ExecuTorch와 같음).
    offset이 있으면 같은 바이트를 가리키는 별칭을 한 번만 센다(구간 합집합). 없으면 단순 합."""
    if not tensors:
        return 0, None
    events = sorted({t['start'] for t in tensors} | {t['end'] for t in tensors})
    best, best_t = -1, None
    for t in events:
        live = [x for x in tensors if x['start'] <= t <= x['end'] and x['size'] > 0]
        if all(x.get('offset') is not None for x in live):
            ivs = sorted((x['offset'], x['offset'] + x['size']) for x in live)
            total, cur_s, cur_e = 0, None, None
            for s, e in ivs:
                if cur_e is None or s > cur_e:
                    if cur_e is not None:
                        total += cur_e - cur_s
                    cur_s, cur_e = s, e
                else:
                    cur_e = max(cur_e, e)
            if cur_e is not None:
                total += cur_e - cur_s
        else:
            total = sum(x['size'] for x in live)
        if total > best:
            best, best_t = total, t
    return best, best_t


def gbso(tensors):
    """Greedy by Size for Offset Calculation (Pisarchyk & Lee 2020).
    크기 큰 순으로, 수명이 겹치는 이미 배치된 텐서들 사이의 가장 낮은 빈 자리(맞는 첫 틈)에 놓는다.
    반환: (필요한 전체 크기, {이름: 오프셋})"""
    placed = []  # (offset, size, start, end, name)
    out = {}
    for t in sorted(tensors, key=lambda x: (-x['size'], x['start'], x['name'])):
        if t['size'] <= 0:
            out[t['name']] = 0
            continue
        busy = sorted((o, o + s) for o, s, a, b, _ in placed if not (b < t['start'] or a > t['end']))
        off = 0
        for s, e in busy:
            if off + t['size'] <= s:
                break
            off = max(off, e)
        placed.append((off, t['size'], t['start'], t['end'], t['name']))
        out[t['name']] = off
    total = max((o + s for o, s, *_ in placed), default=0)
    return total, out


def check_no_overlap(tensors, offsets):
    """배치 검증: 수명이 겹치는 두 텐서의 바이트가 겹치면 그 쌍을 돌려준다(없으면 None)."""
    ts = [t for t in tensors if t['size'] > 0]
    for i in range(len(ts)):
        a = ts[i]
        for b in ts[i + 1:]:
            if a['end'] < b['start'] or b['end'] < a['start']:
                continue
            oa, ob = offsets[a['name']], offsets[b['name']]
            if oa < ob + b['size'] and ob < oa + a['size']:
                return a['name'], b['name']
    return None


def selftest():
    T = lambda n, s, e, z, o=None: {'name': n, 'start': s, 'end': e, 'size': z, 'offset': o}
    # 1) 겹치지 않는 셋: 하한 = 가장 큰 것
    a = [T('a', 0, 1, 10), T('b', 2, 3, 7), T('c', 4, 5, 3)]
    assert live_bytes_peak(a) == (10, 0), live_bytes_peak(a)
    assert gbso(a)[0] == 10
    # 2) 모두 동시에 살아 있음: 하한 = 합
    b = [T('a', 0, 5, 4), T('b', 0, 5, 6), T('c', 0, 5, 2)]
    assert live_bytes_peak(b)[0] == 12 and gbso(b)[0] == 12
    # 3) 별칭: 같은 오프셋·크기 → 한 번만 셈
    c = [T('a', 0, 3, 8, 0), T('a_view', 1, 2, 8, 0), T('b', 2, 4, 4, 8)]
    assert live_bytes_peak(c)[0] == 12, live_bytes_peak(c)
    # 4) 조각난 틈에 들어가기: gbso가 하한 달성
    d = [T('big', 0, 1, 10), T('m1', 0, 4, 4), T('m2', 2, 4, 6), T('s', 3, 4, 3)]
    lb, _ = live_bytes_peak(d)
    tot, off = gbso(d)
    assert check_no_overlap(d, off) is None
    assert lb == 14 and tot == 14, (lb, tot, off)
    # 5) 배치 검증기가 겹침을 잡는지
    assert check_no_overlap([T('x', 0, 2, 4), T('y', 1, 3, 4)], {'x': 0, 'y': 2}) == ('x', 'y')
    # 6) 손계산 예제(있으면): results/tensor_analysis/handcalc.json
    hc = os.path.join(OUT_ROOT, 'handcalc.json')
    if os.path.isfile(hc):
        spec = json.load(open(hc, encoding='utf-8'))
        ts = [T(x['name'], x['start'], x['end'], x['size']) for x in spec['tensors']]
        lb = live_bytes_peak(ts)[0]
        tot = gbso(ts)[0]
        print('손계산 예제: 하한 %d (기대 %s), gbso %d (기대 %s)' % (lb, spec.get('expect_lower'), tot, spec.get('expect_gbso')))
    print('selftest 통과')


# ---------------------------------------------------------------- 모델
def build_model(name, prefill, use_kv):
    import torch
    if name == 'mv2':
        try:
            from torchvision.models import mobilenet_v2
            m = mobilenet_v2(weights=None).eval()
        except Exception:
            from executorch.examples.models.mobilenet_v2 import MV2Model
            m = MV2Model(use_real_weights=False).get_eager_model().eval()
        return m, (torch.randn(1, 3, 224, 224),), 'random weights (값은 메모리 배치와 무관)'
    from executorch.examples.models.llama.llama_transformer import construct_transformer
    from executorch.examples.models.llama.model_args import ModelArgs
    if name == 'stories110m':
        args = dict(dim=768, n_layers=12, n_heads=12, vocab_size=32000, multiple_of=32, max_seq_len=1024,
                    max_context_len=1024)
    elif name == 'llama1b':
        args = dict(dim=2048, n_layers=16, n_heads=32, n_kv_heads=8, vocab_size=128256, multiple_of=256,
                    ffn_dim_multiplier=1.5, norm_eps=1e-5, rope_theta=500000.0, max_seq_len=2048,
                    max_context_len=2048)
    else:
        raise SystemExit('모델 이름: mv2 / stories110m / llama1b')
    margs = ModelArgs(use_kv_cache=use_kv, **args)
    m = construct_transformer(margs).eval()
    tokens = torch.zeros((1, prefill), dtype=torch.long)
    if use_kv:
        inputs = (tokens, {'input_pos': torch.tensor([0], dtype=torch.long)})
    else:
        inputs = (tokens,)
    return m, inputs, 'random weights, ModelArgs=%s, use_kv_cache=%s' % (args, use_kv)


def lower(model, inputs, delegate, algo):
    """export → edge(→ XNNPACK) → to_executorch. algo: 'default' 또는 'naive'"""
    import torch
    from executorch.exir import ExecutorchBackendConfig, to_edge, to_edge_transform_and_lower
    from executorch.exir.memory_planning import MemoryPlanningAlgorithmSuite, naive
    from executorch.exir.passes import MemoryPlanningPass
    ep = torch.export.export(model, inputs, strict=False)
    if delegate == 'xnnpack':
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
        edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    else:
        edge = to_edge(ep)
    if algo == 'naive':
        cfg = ExecutorchBackendConfig(memory_planning_pass=MemoryPlanningPass(
            memory_planning_algo=MemoryPlanningAlgorithmSuite(algo_list=[naive])))
    else:
        cfg = ExecutorchBackendConfig()
    return edge.to_executorch(cfg)


def collect(prog):
    """계획이 끝난 프로그램에서 플래너가 배치한 텐서(const 제외)를 모은다."""
    ep = prog.exported_program()
    gm = ep.graph_module
    sig = ep.graph_signature
    buf_names = set(getattr(sig, 'inputs_to_buffers', {}) or {})
    user_in = set(getattr(sig, 'user_inputs', []) or [])
    out_node = [n for n in gm.graph.nodes if n.op == 'output']
    out_specs = set()
    if out_node:
        import torch.utils._pytree as pytree
        for a in pytree.tree_flatten(out_node[0].args)[0]:
            s = getattr(a, 'meta', {}).get('spec') if hasattr(a, 'meta') else None
            if s is not None:
                out_specs.add(id(s))
    nodes = list(gm.graph.nodes)
    seen = {}
    for idx, n in enumerate(nodes):
        spec = n.meta.get('spec')
        specs = spec if isinstance(spec, (list, tuple)) else [spec]
        for s in specs:
            if s is None or not hasattr(s, 'mem_id') or getattr(s, 'const', False):
                continue
            if s.mem_id is None or s.mem_offset is None or s.lifetime[0] is None:
                continue
            if id(s) in seen:
                continue
            if n.op == 'placeholder':
                kind = 'mutable_buffer' if n.name in buf_names else ('input' if n.name in user_in else 'input')
            elif id(s) in out_specs:
                kind = 'output'
            else:
                kind = 'activation'
            seen[id(s)] = {'name': '%s#%d' % (n.name, len(seen)), 'node': n.name, 'op': str(n.target),
                           'start': int(s.lifetime[0]), 'end': int(s.lifetime[1]),
                           'size': int(s.allocated_memory), 'offset': int(s.mem_offset),
                           'mem_id': int(s.mem_id), 'alias': getattr(s, 'storage_base', None) is not None,
                           'shape': list(s.shape), 'dtype': str(s.dtype), 'kind': kind}
    ts = list(seen.values())
    # [11/24 수정] 별칭 보강: view 복사본(et_view 등)은 storage_base 없이 원본과 같은 자리를 쓴다.
    # 같은 mem_id·같은 오프셋에서 수명이 겹치는 텐서는 큰 것(같으면 먼저 생긴 것) 하나만 원본으로 두고 나머지를 별칭으로 표시한다.
    groups = defaultdict(list)
    for t in ts:
        groups[(t['mem_id'], t['offset'])].append(t)
    for g in groups.values():
        g.sort(key=lambda x: (-x['size'], x['start']))
        for i, t in enumerate(g):
            if not t['alias'] and any(not (o['end'] < t['start'] or t['end'] < o['start']) and not o['alias']
                                      for o in g[:i]):
                t['alias'] = True
    bufsizes = list(gm.meta.get('non_const_buffer_sizes', []))
    return ts, bufsizes, nodes


def analyze_region(ts):
    roots = [t for t in ts if not t['alias']]
    lb, t_peak = live_bytes_peak(ts)
    g_total, g_off = gbso(roots)
    bad = check_no_overlap(roots, g_off)
    if bad:
        raise RuntimeError('gbso 배치 검증 실패: %s' % (bad,))
    return lb, t_peak, g_total


def run_case(model_name, delegate, prefill, use_kv, out_root):
    try:
        from importlib.metadata import version as _v
        et_version = _v('executorch')
    except Exception:
        et_version = '?'
    tag = '%s_%s_p%s%s' % (model_name, delegate, prefill if model_name != 'mv2' else '-', '' if use_kv else '_nokv')
    out = os.path.join(out_root, tag)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    model, inputs, note = build_model(model_name, prefill, use_kv)
    prog = lower(model, inputs, delegate, 'default')
    ts, bufsizes, nodes = collect(prog)
    naive_sizes = collect(lower(model, inputs, delegate, 'naive'))[1]

    regions = sorted({t['mem_id'] for t in ts})
    row = {'model': model_name, 'delegate': delegate, 'prefill': prefill if model_name != 'mv2' else None,
           'use_kv_cache': use_kv, 'note': note,
           'executorch': et_version, 'regions': {}}
    tot = defaultdict(int)
    for mid in regions:
        r = [t for t in ts if t['mem_id'] == mid]
        lb, t_peak, g = analyze_region(r)
        act = [t for t in r if t['kind'] != 'mutable_buffer']
        lb_a, _, g_a = analyze_region(act) if act else (0, None, 0)
        cur = bufsizes[mid] if mid < len(bufsizes) else 0
        nv = naive_sizes[mid] if mid < len(naive_sizes) else 0
        # 추출 점검: ExecuTorch가 정한 배치를 우리가 읽은 수명·오프셋으로 다시 검사한다.
        # 겹침이 있거나 하한 > 현재면 추출(수명·별칭 처리)이 플래너와 다르다는 뜻 → 숫자를 믿지 말 것
        roots = [t for t in r if not t['alias']]
        bad = check_no_overlap(roots, {t['name']: t['offset'] for t in roots})
        if bad:
            row.setdefault('extract_warning', []).append('mem_id %d: 플래너 배치에서 겹침 %s' % (mid, bad))
        if lb > cur:
            row.setdefault('extract_warning', []).append('mem_id %d: 하한 %d > 현재 %d' % (mid, lb, cur))
        live = sorted([t for t in r if t['start'] <= (t_peak if t_peak is not None else -1) <= t['end']],
                      key=lambda x: -x['size'])[:5]
        row['regions'][mid] = {
            'naive': nv, 'current': cur, 'gbso': g, 'lower': lb,
            'mutable_buffer_bytes': sum(t['size'] for t in r if t['kind'] == 'mutable_buffer'),
            'activation_only_lower': lb_a, 'activation_only_gbso': g_a,
            'n_tensors': len(r),
            'peak_node_index': t_peak,
            'peak_node': nodes[t_peak].name if t_peak is not None and t_peak < len(nodes) else None,
            'peak_top5': [{'node': t['node'], 'shape': t['shape'], 'dtype': t['dtype'], 'MiB': round(t['size'] / MiB, 3),
                           'kind': t['kind']} for t in live]}
        for k in ('naive', 'current', 'gbso', 'lower', 'mutable_buffer_bytes', 'activation_only_lower',
                  'activation_only_gbso'):
            tot[k] += row['regions'][mid][k]
    row['total'] = dict(tot)
    cur = tot['current']
    row['headroom_bytes'] = cur - tot['lower']
    row['headroom_pct'] = round(100.0 * row['headroom_bytes'] / cur, 2) if cur else None
    row['gbso_saving_bytes'] = cur - tot['gbso']
    row['seconds'] = round(time.time() - t0, 1)

    with open(os.path.join(out, 'tensors.tsv'), 'w', encoding='utf-8') as f:
        f.write('name\tnode\top\tkind\tmem_id\tstart\tend\tsize\toffset\talias\tdtype\tshape\n')
        for t in sorted(ts, key=lambda x: (x['mem_id'], x['start'], -x['size'])):
            f.write('\t'.join(str(t[k]) for k in ('name', 'node', 'op', 'kind', 'mem_id', 'start', 'end', 'size',
                                                   'offset', 'alias', 'dtype', 'shape')) + '\n')
    json.dump(row, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    try:
        from executorch.util.activation_memory_profiler import generate_memory_trace
        generate_memory_trace(prog, os.path.join(out, 'trace.json'), enable_memory_offsets=True)  # [11/24] ExecutorchProgramManager를 받는다
    except Exception as e:  # 그림은 부가 기능
        row['trace_error'] = repr(e)
        json.dump(row, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return row


def write_table(out_root):
    rows = []
    for d in sorted(os.listdir(out_root)):
        p = os.path.join(out_root, d, 'summary.json')
        if os.path.isfile(p):
            rows.append(json.load(open(p, encoding='utf-8')))
    f = lambda b: '%.2f' % (b / MiB)
    L = ['# 활성 텐서 배치: 플래너 개선 여지', '',
         '정의는 scripts/analysis/tensor_planner.py 머리말. 값은 MiB(모든 메모리 영역 합). '
         '여지 = 현재 − 하한. gbso = 같은 텐서로 크기순 최저 오프셋 배치를 실제로 해 본 크기.', '',
         '| 모델 | 위임 | prefill | KV | naive | 현재(greedy) | gbso | 하한 | 여지 MiB | 여지 % | KV 버퍼 | 활성만 하한 | 활성만 gbso | peak 노드 |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        t = r['total']
        peak = '; '.join('%s:%s' % (k, v['peak_node']) for k, v in r['regions'].items())
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            r['model'], r['delegate'], r['prefill'] if r['prefill'] is not None else '-',
            '예' if r.get('use_kv_cache') else '아니오', f(t['naive']), f(t['current']), f(t['gbso']), f(t['lower']),
            f(r['headroom_bytes']), r['headroom_pct'], f(t['mutable_buffer_bytes']),
            f(t['activation_only_lower']), f(t['activation_only_gbso']), peak))
    L += ['', 'ExecuTorch 버전: ' + ', '.join(sorted({r.get('executorch', '?') for r in rows}))]
    open(os.path.join(out_root, 'table.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


CASES = [('mv2', 'none', 0), ('mv2', 'xnnpack', 0)] + \
        [('stories110m', d, p) for d in ('none', 'xnnpack') for p in (1, 128, 512)] + \
        [('llama1b', 'xnnpack', p) for p in (1, 128, 512)]


def main():
    ap = argparse.ArgumentParser(description='ExecuTorch 메모리 플래너 개선 여지 분석')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--model', choices=['mv2', 'stories110m', 'llama1b'])
    ap.add_argument('--delegate', choices=['none', 'xnnpack'], default='none')
    ap.add_argument('--prefill', type=int, default=1)
    ap.add_argument('--no-kv', action='store_true', help='KV cache 없이 export(KV 버전이 실패할 때)')
    ap.add_argument('--all', action='store_true', help='CASES 전부, 실패한 것은 건너뛰고 기록')
    ap.add_argument('--skip-1b', action='store_true', help='--all에서 llama1b 제외')
    ap.add_argument('--out', default=OUT_ROOT)
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    os.makedirs(a.out, exist_ok=True)
    cases = CASES if a.all else [(a.model, a.delegate, a.prefill)]
    if a.all and a.skip_1b:
        cases = [c for c in cases if c[0] != 'llama1b']
    fails = []
    for m, d, p in cases:
        if m is None:
            ap.error('--model 또는 --all')
        print('=== %s / %s / prefill %s' % (m, d, p), flush=True)
        try:
            r = run_case(m, d, p, not a.no_kv and m != 'mv2', a.out)
        except Exception as e:
            if m != 'mv2' and not a.no_kv:
                print('KV 버전 실패(%r) → KV 없이 다시' % (e,), flush=True)
                import traceback
                with open(os.path.join(a.out, 'kv_failures.txt'), 'a', encoding='utf-8') as kf:  # [11/24] KV 실패 원인 기록
                    kf.write('=== %s / %s / prefill %s\n%s\n' % (m, d, p, traceback.format_exc()))
                try:
                    r = run_case(m, d, p, False, a.out)
                except Exception as e2:
                    fails.append((m, d, p, repr(e2)))
                    print('실패: %r' % (e2,), flush=True)
                    continue
            else:
                fails.append((m, d, p, repr(e)))
                print('실패: %r' % (e,), flush=True)
                continue
        print('  현재 %.2f / gbso %.2f / 하한 %.2f MiB, 여지 %s%% (%.1fs)' % (
            r['total']['current'] / MiB, r['total']['gbso'] / MiB, r['total']['lower'] / MiB, r['headroom_pct'],
            r['seconds']), flush=True)
    write_table(a.out)
    if fails:
        open(os.path.join(a.out, 'failures.txt'), 'w', encoding='utf-8').write(
            '\n'.join('%s\t%s\t%s\t%s' % f for f in fails) + '\n')
        print('실패 %d건: %s' % (len(fails), os.path.join(a.out, 'failures.txt')))


if __name__ == '__main__':
    main()
