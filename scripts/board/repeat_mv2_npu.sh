#!/bin/bash
# MV2 NPU 반복 측정: warm-up 1회(제외) + 본 측정 N회 + 대조(sleep) 3회
set -e
cd ~/my_project/npu_run/mv2

export QNN_SDK_ROOT=$HOME/my_project/QNN_2.37/qairt/2.37.0.250724
R=$HOME/my_project/executorch/build-qnn/examples_qualcomm/executor_runner/qnn_executor_runner
MON=$HOME/thesis/scripts/memory_monitor.py
LDP=$HOME/my_project/qnn_shim:$QNN_SDK_ROOT/lib/aarch64-ubuntu-gcc9.4:$HOME/my_project/executorch/build-qnn/lib
ADSP=$QNN_SDK_ROOT/lib/hexagon-v68/unsigned
N=5
REST=30

H=$(git -C ~/my_project/scripts rev-parse --short HEAD 2>/dev/null || echo nogit)
OUT=results_$(date +%m%d_%H%M)_${H}
mkdir -p $OUT
echo "script_commit=$H  N=$N  rest=${REST}s  iteration=10000  interval=0.2" > $OUT/meta.txt

maxtemp() { cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1; }

# 1) 대조: 측정 도구만 돌 때의 잡음
for i in 1 2 3; do
  sleep $REST
  echo "control_$i temp=$(maxtemp)" >> $OUT/meta.txt
  python3 $MON -o $OUT/control_$i.csv -i 0.2 sleep 15 > $OUT/control_$i.log 2>&1
done

# 2) 본 측정 (run0 = warm-up, 통계 제외)
for i in $(seq 0 $N); do
  sleep $REST
  echo "run_$i temp=$(maxtemp)" >> $OUT/meta.txt
  python3 $MON -o $OUT/run_$i.csv -i 0.2 \
    env LD_LIBRARY_PATH=$LDP ADSP_LIBRARY_PATH=$ADSP \
    $R -model_path mv2_qnn.pte -input_list_path input_list.txt \
       -output_folder_path outputs -iteration 10000 \
    > $OUT/run_$i.log 2>&1
done

echo "done: $OUT"
cat $OUT/meta.txt