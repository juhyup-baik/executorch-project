# C1′ 확인 (11/27): NPU 입력 경계의 양자화 파라미터 vs E0 임베딩 출력의 양자화 파라미터
# - E0: QNN 양자화기의 Embedding 규칙(htp_rules.py:585-610)은 SDK < 2.48에서 표에 활성값 설정(16비트, 텐서 하나에 눈금 하나)을
#       붙이고 출력은 표와 같은 눈금을 공유한다(SharedQuantizationSpec((weight, node))). 그래서 E0 임베딩 출력 눈금 = 표 전체의
#       min/max로 정한 16비트 눈금이다 → 체크포인트 표에서 직접 계산한다(MinMax, uint16, 0 포함)
# - C1′: .pte에서 QNN 컨텍스트를 꺼내 qnn-context-binary-utility로 JSON을 만들고, 그래프 입력 중 마지막 차원이 hidden(2048)인
#       텐서의 quantizeParams를 출력한다
# 사용(컨테이너 안): python c1p_qparams.py <c1p.pte> <consolidated.00.pth> <out_dir>
import json, os, subprocess, sys, glob
import torch

pte, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)

# ---- E0 쪽: 표 전체 min/max → uint16 비대칭 눈금 (torchao MinMax 방식: 범위에 0을 포함) ----
try:
    sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
except Exception as e:  # 오래된 형식이면 mmap 없이
    print("[E0 계산] mmap 로드 실패, 일반 로드:", e)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
w = sd["tok_embeddings.weight"].float()
mn, mx = min(w.min().item(), 0.0), max(w.max().item(), 0.0)
qmin, qmax = 0, 65535
scale = (mx - mn) / (qmax - qmin)
zp = int(qmin - round(mn / scale))
print(f"[E0 계산] tok_embeddings {tuple(w.shape)} {sd['tok_embeddings.weight'].dtype}: min={mn:.8g} max={mx:.8g} -> scale={scale:.10g} zero_point={zp} (uint16)")
print(f"[E0 계산] QNN offset 표기(= -zero_point) = {-zp}")

# ---- C1′ 쪽: 컨텍스트 꺼내기 → JSON ----
from executorch.backends.qualcomm.utils.utils import dump_context_from_pte
bins = dump_context_from_pte(pte, out)
print("[C1′] context files:", bins)
util = os.path.join(os.environ["QNN_SDK_ROOT"], "bin", "x86_64-linux-clang", "qnn-context-binary-utility")

def walk(o, path=""):
    if isinstance(o, dict):
        if "quantizeParams" in o and ("name" in o or "id" in o):
            yield path, o
        for k, v in o.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, f"{path}[{i}]")

for b in bins:
    js = b + ".json"
    r = subprocess.run([util, "--context_binary", b, "--json_file", js], capture_output=True, text=True)
    if r.returncode != 0:
        print("[C1′] utility 실패:", r.returncode, r.stdout[-2000:], r.stderr[-2000:]); continue
    data = json.load(open(js))
    for path, t in walk(data):
        if "graphInputs" not in path:
            continue
        dims = t.get("dimensions") or t.get("dims") or []
        if dims and dims[-1] == w.shape[1]:
            print(f"[C1′ 입력] {path} name={t.get('name')} dims={dims} dataType={t.get('dataType')} quantizeParams={json.dumps(t['quantizeParams'])}")
    print("[C1′] 전체 JSON:", js)
