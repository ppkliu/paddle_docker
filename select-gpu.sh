#!/bin/bash
# select-gpu.sh — 容器啟動時自動挑選最合適的 GPU（記憶體 + 利用率加權）
# 邏輯:
#   1. nvidia-smi 查詢每張卡的 memory.used / utilization（多次採樣取平均）
#   2. 分數 = W_MEM × (mem_used/mem_total) + W_UTIL × (util/100)，挑最低分
#      - 記憶體項防 OOM，利用率項防算力爭用
#      - PADDLE_GPU_WEIGHT_UTIL=0 → 純記憶體規則（舊行為）
#   3. 設 CUDA_VISIBLE_DEVICES 後 exec 原始指令
#
# 裝置（OCR_DEVICE）:
#   auto（預設）→ 有 GPU 就用 GPU；沒有 GPU、GPU 測試失敗、或之後使用中出錯，都自動改用 CPU
#   gpu          → 一定要用 GPU，有問題就報錯，不會退回 CPU
#   cpu          → 一定用 CPU，不碰 GPU
# 覆寫:
#   PADDLE_GPU_INDEX=2  → 強制用指定卡，跳過自動挑選
#   PADDLE_GPU_ALL=1    → 不限制，暴露所有卡給 Paddle
set -euo pipefail

# 以 CPU 執行。GPU 版 Paddle 一載入就需要驅動的 libcuda.so.1，沒有 GPU 的主機上沒有這個檔案，
# 所以改用 NVIDIA 官方的 stub（空殼，只滿足連結）。它不在預設搜尋路徑，GPU 模式一定用真的驅動。
run_on_cpu() {
  export OCR_DEVICE=cpu CUDA_VISIBLE_DEVICES=-1
  export LD_LIBRARY_PATH="/opt/cuda-stub${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  exec "$@"
}

# 實際在 GPU 上跑一次矩陣乘法與卷積。放在獨立程序裡：驅動不合時 Paddle 可能直接 abort，
# 這種錯誤在服務程序內攔不住，會變成容器反覆重啟。
gpu_works() {
  timeout 180 python3 - >/tmp/gpu-probe.log 2>&1 <<'EOF'
import paddle
paddle.set_device("gpu:0")
x = paddle.ones([1, 3, 32, 32])
y = paddle.nn.functional.conv2d(x, paddle.ones([4, 3, 3, 3]))
assert float(paddle.matmul(y, y, transpose_y=True).sum()) > 0
EOF
}

# 挑好卡之後從這裡啟動
run_on_gpu() {
  if [[ "${OCR_GPU_FALLBACK:-0}" == 1 ]] && ! gpu_works; then
    if grep -qiE 'out of memory|ResourceExhausted' /tmp/gpu-probe.log; then
      # 只是 VRAM 暫時被佔滿：交給服務處理，它會先用 CPU，之後再試 GPU
      echo "[select-gpu] ⚠️  GPU 測試時 VRAM 不足，由服務決定是否先用 CPU"
    else
      OCR_GPU_PROBE_ERROR=$(grep -v '^ *$' /tmp/gpu-probe.log | tail -n 1 | cut -c1-300 || true)
      export OCR_GPU_PROBE_ERROR="${OCR_GPU_PROBE_ERROR:-GPU 測試逾時或異常結束}"
      echo "[select-gpu] ⚠️  GPU 測試失敗，改用 CPU（會慢數倍），修好後需重啟容器。原因：$OCR_GPU_PROBE_ERROR"
      run_on_cpu "$@"
    fi
  fi
  exec "$@"
}

gpu_available() {
  command -v nvidia-smi &>/dev/null && nvidia-smi -L 2>/dev/null | grep -q '^GPU '
}

case "${OCR_DEVICE:=auto}" in
  cpu)
    echo "[select-gpu] OCR_DEVICE=cpu，使用 CPU"
    run_on_cpu "$@"
    ;;
  gpu)
    if ! gpu_available; then
      echo "[select-gpu] ERROR: OCR_DEVICE=gpu，但容器內偵測不到 GPU（檢查驅動、nvidia-container-toolkit、--gpus）" >&2
      exit 1
    fi
    ;;
  auto)
    if ! gpu_available; then
      echo "[select-gpu] ⚠️  偵測不到 GPU，改用 CPU（會慢數倍；要禁止退回請設 OCR_DEVICE=gpu）"
      run_on_cpu "$@"
    fi
    export OCR_GPU_FALLBACK=1
    ;;
  *)
    echo "[select-gpu] ERROR: OCR_DEVICE 只能是 auto、gpu 或 cpu，目前是 '${OCR_DEVICE}'" >&2
    exit 1
    ;;
esac
export OCR_DEVICE=gpu

# 強制指定卡
if [[ -n "${PADDLE_GPU_INDEX:-}" ]]; then
  echo "[select-gpu] 使用指定 GPU: ${PADDLE_GPU_INDEX}"
  export CUDA_VISIBLE_DEVICES="${PADDLE_GPU_INDEX}"
  run_on_gpu "$@"
fi

# 不限制（暴露所有卡）
if [[ "${PADDLE_GPU_ALL:-0}" == "1" ]]; then
  echo "[select-gpu] PADDLE_GPU_ALL=1，暴露所有 GPU"
  run_on_gpu "$@"
fi

# 加權參數（可被環境變數覆寫）
# 預設 50/50：怕 OOM 調高 MEM（如 70/30），怕慢調高 UTIL（如 30/70）
# UTIL=0 → 純記憶體規則（舊行為）
W_MEM="${PADDLE_GPU_WEIGHT_MEM:-50}"
W_UTIL="${PADDLE_GPU_WEIGHT_UTIL:-50}"
SAMPLES="${PADDLE_GPU_SAMPLES:-3}"   # 採樣次數（util 是 1 秒快照，取平均降噪）

# 查詢所有 GPU（採樣 SAMPLES 次，util 取平均）
declare -A MEM_USED MEM_TOTAL UTIL_SUM
declare -A IDX_LIST
for (( s=0; s<SAMPLES; s++ )); do
  while IFS=',' read -r idx mem_used mem_total util; do
    idx=${idx// /}; mem_used=${mem_used// /}; mem_total=${mem_total// /}; util=${util// /}
    [[ -z "$idx" ]] && continue
    # MIG 模式或部分卡會回報 [N/A]，非數字一律當 0，避免算術錯誤讓 set -e 終止容器
    [[ "$mem_used" =~ ^[0-9]+$ ]] || mem_used=0
    [[ "$mem_total" =~ ^[0-9]+$ ]] || mem_total=0
    [[ "$util" =~ ^[0-9]+$ ]] || util=0
    IDX_LIST[$idx]=1
    MEM_USED[$idx]=$mem_used
    MEM_TOTAL[$idx]=$mem_total
    UTIL_SUM[$idx]=$(( ${UTIL_SUM[$idx]:-0} + util ))
  done < <(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits 2>/dev/null || true)
  (( s < SAMPLES - 1 )) && sleep 1
done

if [[ ${#IDX_LIST[@]} -eq 0 ]]; then
  echo "[select-gpu] 未偵測到 GPU，直接執行"
  run_on_gpu "$@"
fi

echo "[select-gpu] 偵測到 ${#IDX_LIST[@]} 張 GPU（採樣 ${SAMPLES} 次，權重 mem=${W_MEM}/util=${W_UTIL}）:"
BEST_IDX=""
BEST_SCORE=""
for idx in $(printf '%s\n' "${!IDX_LIST[@]}" | sort -n); do
  mem_used=${MEM_USED[$idx]}
  mem_total=${MEM_TOTAL[$idx]}
  util=$(( UTIL_SUM[$idx] / SAMPLES ))
  # 分數 = W_MEM × mem% + W_UTIL × util%（純整數運算，×100 避免浮點）
  mem_pct=$(( mem_total > 0 ? mem_used * 100 / mem_total : 0 ))
  score=$(( W_MEM * mem_pct + W_UTIL * util ))
  echo "[select-gpu]   GPU ${idx}: mem ${mem_used}/${mem_total} MiB (${mem_pct}%), util ${util}%, score ${score}"
  if [[ -z "$BEST_SCORE" || "$score" -lt "$BEST_SCORE" ]]; then
    BEST_SCORE=$score
    BEST_IDX=$idx
  fi
done

if [[ -z "$BEST_IDX" ]]; then
  echo "[select-gpu] 挑選失敗，直接執行（Paddle 預設 GPU 0）"
  run_on_gpu "$@"
fi

# 警告：若挑中的卡記憶體接近滿
BEST_TOTAL=${MEM_TOTAL[$BEST_IDX]}
if [[ "$BEST_TOTAL" -gt 0 ]]; then
  PCT=$(( ${MEM_USED[$BEST_IDX]} * 100 / BEST_TOTAL ))
  if [[ $PCT -ge 90 ]]; then
    echo "[select-gpu] ⚠️  警告: GPU ${BEST_IDX} 已用 ${PCT}% 記憶體，可能 OOM"
  fi
fi

echo "[select-gpu] ✓ 挑選 GPU ${BEST_IDX}（score ${BEST_SCORE}）"
export CUDA_VISIBLE_DEVICES="${BEST_IDX}"

run_on_gpu "$@"
