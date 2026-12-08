"""메모리 측정 CSV → 그림(PNG). 위: RssFile/RssAnon 쌓은 면적, 아래: MemAvailable(+DMA-BUF)

사용 예 (bash 변수는 ${w}로 감쌀 것. {$w}로 쓰면 파일명에 '{2k}'가 그대로 들어간다):
    for w in 2k 4k 8k; do python3 scripts/memory_graph.py results/et_${w}.csv -o figures/; done

v2 (2026-11-16): memory_monitor v2 CSV(열 이름 *_KiB, Tag/Elapsed_s/DmaBuf 열)와
11/15 이전 CSV(*_kB)를 모두 읽음. 시스템 스냅샷 행(BASELINE/AFTER)은 프로세스 그래프에서 제외.
축 단위를 MB → MiB로 정정(1024로 나누므로 MiB가 맞다).
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd


def resolve_output_path(csv_path, out_arg):
    """-o가 없으면 CSV 옆에, 폴더면 폴더/<csv이름>.png, 이미지 경로면 그대로."""
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    if not out_arg:
        return os.path.join(os.path.dirname(os.path.abspath(csv_path)), f'{base_name}.png')
    _, ext = os.path.splitext(out_arg)
    if ext.lower() in ['.png', '.pdf', '.svg', '.jpg', '.jpeg']:
        os.makedirs(os.path.dirname(os.path.abspath(out_arg)), exist_ok=True)
        return out_arg
    os.makedirs(out_arg, exist_ok=True)
    return os.path.join(out_arg, f'{base_name}.png')


def main():
    parser = argparse.ArgumentParser(description='메모리 측정 CSV를 그림으로 저장합니다.')
    parser.add_argument('csv_path', help='입력 CSV 경로')
    parser.add_argument('-o', '--output', default=None, help='저장 폴더 또는 이미지 경로')
    args = parser.parse_args()

    if not os.path.isfile(args.csv_path):
        sys.exit(f"[Error] CSV 파일을 찾을 수 없습니다: '{args.csv_path}'")
    df = pd.read_csv(args.csv_path)
    if df.empty:
        sys.exit('[Error] CSV 파일에 데이터가 비어 있습니다.')

    unit = '_KiB' if 'VmRSS_KiB' in df.columns else '_kB'  # 11/15 이전 CSV는 _kB

    # 시간축: v2는 Elapsed_s, 예전 CSV는 Timestamp 차이
    if 'Elapsed_s' in df.columns:
        t_all = df['Elapsed_s']
    else:
        ts = pd.to_datetime(df['Timestamp'])
        t_all = (ts - ts.iloc[0]).dt.total_seconds()

    # 프로세스 행만 골라냄 (BASELINE/AFTER 스냅샷 제외)
    if 'Tag' in df.columns:
        is_run = df['Tag'] == 'RUN'
    elif 'PID' in df.columns:
        is_run = df['PID'] != 0
    else:
        is_run = pd.Series(True, index=df.index)
    d, t = df[is_run], t_all[is_run]

    mib = lambda s: s / 1024.0
    rss_file, rss_anon = mib(d[f'RssFile{unit}']), mib(d[f'RssAnon{unit}'])
    vm_rss = mib(d[f'VmRSS{unit}'])
    vm_hwm = mib(d[f'VmHWM{unit}']) if f'VmHWM{unit}' in d.columns else None
    avail = mib(df[f'Sys_MemAvailable{unit}'])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={'height_ratios': [2.2, 1]})
    base_title = os.path.splitext(os.path.basename(args.csv_path))[0]
    fig.suptitle(f'Memory Usage Profile ({base_title})', fontsize=14, fontweight='bold')

    ax1.stackplot(t, rss_file, rss_anon,
                  labels=['RssFile (file-backed, e.g. mmap)', 'RssAnon (anonymous: heap etc.)'],
                  colors=['#4C72B0', '#DD8452'], alpha=0.8)
    ax1.plot(t, vm_rss, color='#222222', linewidth=1.2, label='VmRSS')
    if vm_hwm is not None:
        ax1.plot(t, vm_hwm, color='#C44E52', linestyle='--', linewidth=1.5,
                 label=f'VmHWM (peak {vm_hwm.max():.1f} MiB)')
    ax1.set_ylabel('Process memory (MiB)', fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper left', frameon=True)

    ax2.plot(t_all, avail, color='#55A868', linewidth=1.8,
             label=f'MemAvailable (min {avail.min():.1f} MiB)')
    ax2.set_xlabel('Elapsed time (s)', fontsize=11)
    ax2.set_ylabel('System available (MiB)', fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='upper left', frameon=True)

    if 'DmaBuf_KiB' in df.columns:  # 읽은 샘플만(빈칸·실패(-1) 제외)
        dma = df['DmaBuf_KiB']
        ok = dma.notna() & (dma >= 0)
        if ok.any():
            ax2b = ax2.twinx()
            ax2b.plot(t_all[ok], mib(dma[ok]), color='#8172B2', marker='.', linewidth=1.0,
                      label='DMA-BUF total (system)')
            ax2b.set_ylabel('DMA-BUF (MiB)', fontsize=11)
            ax2b.legend(loc='upper right', frameon=True)

    plt.tight_layout()
    out_path = resolve_output_path(args.csv_path, args.output)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f'[완료] {os.path.abspath(out_path)}')


if __name__ == '__main__':
    main()
