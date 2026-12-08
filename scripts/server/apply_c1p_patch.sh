#!/bin/bash
# C1′/S1/S2 (11/24) 서버 패치: --skip_embedding_delegate, --skip_lm_head_delegate 플래그 추가
# 변환은 소스의 llama.py를 실행하지만 그 안의 import는 site-packages 사본을 쓴다 → 두 곳 모두에 적용
# 사용: bash apply_c1p_patch.sh check | apply | revert
# 플래그를 주지 않으면 기존 변환과 동작이 같다(기존 .pte 재현에 영향 없음)
set -eo pipefail
P=${P:-/data/$USER/thesis/patches/c1p_skip_embedding.diff}
SRC=/data/$USER/et_qnn/executorch
SP=/data/$USER/anaconda3/envs/et_qnn/lib/python3.12/site-packages/executorch
# 패치가 건드리는 파일 목록은 패치에서 읽는다(11/27: backends/ 파일이 든 패치도 쓰기 위해)
FILES=$(grep "^+++ b/" "$P" | sed "s#^+++ b/##")
MODE=${1:-check}

echo "### 소스와 site-packages 사본이 같은지 (다르면 적용 결과가 다를 수 있음)"
for f in $FILES; do
  if cmp -s "$SRC/$f" "$SP/$f"; then echo "same  $f"; else echo "DIFF  $f"; fi
done

case "$MODE" in
  check)
    for D in "$SRC" "$SP"; do echo "### dry-run: $D"; patch -p1 --dry-run -d "$D" < "$P"; done ;;
  apply)
    for D in "$SRC" "$SP"; do patch -p1 --dry-run -d "$D" < "$P" > /dev/null; done
    for D in "$SRC" "$SP"; do echo "### apply: $D"; patch -p1 --no-backup-if-mismatch -d "$D" < "$P"; done
    # 로그인 노드 python은 libstdc++가 맞지 않아 import 검사가 실패한다(11/24) → 파일 grep으로 확인
    for D in "$SRC" "$SP"; do echo "helpers in $D: $(grep -c '_thesis_' "$D/examples/qualcomm/oss_scripts/llama/wrappers/llm_wrappers.py")"; done ;;
  revert)
    for D in "$SRC" "$SP"; do echo "### revert: $D"; patch -p1 -R --no-backup-if-mismatch -d "$D" < "$P"; done ;;
  *) echo "사용: $0 check|apply|revert"; exit 1 ;;
esac
