#!/bin/bash
# select-gpu.sh — 容器啟動時自動挑選最合適的 GPU（記憶體 + 利用率加權）
# 邏輯:
#   1. nvidia-smi 查詢每張卡的 memory.used / utilization（多次採樣取平均）
#   2. 分數 = W_MEM × (mem_used/mem_total) + W_UTIL × (util/100)，挑最低分
#      - 記憶體項防 OOM，利用率項防算力爭用
#      - PADDLE_GPU_WEIGHT_UTIL=0 → 純記憶體規則（舊行為）
#   3. 設 CUDA_VISIBLE_DEVICES 後 exec 原始指令
# 覆寫:
#   PADDLE_GPU_INDEX=2  → 強制用指定卡，跳過自動挑選
#   PADDLE_GPU_ALL=1    → 不限制，暴露所有卡給 Paddle
set -euo pipefail

# 無 nvidia-smi（CPU 模式 / 未掛 GPU）→ 直接執行
if ! command -v nvidia-smi &>/dev/null; then
  echo "[select-gpu] nvidia-smi 不可用，跳過 GPU 挑選"
  exec "$@"
fi

# 強制指定卡
if [[ -n "${PADDLE_GPU_INDEX:-}" ]]; then
  echo "[select-gpu] 使用指定 GPU: ${PADDLE_GPU_INDEX}"
  export CUDA_VISIBLE_DEVICES="${PADDLE_GPU_INDEX}"
  exec "$@"
fi

# 不限制（暴露所有卡）
if [[ "${PADDLE_GPU_ALL:-0}" == "1" ]]; then
  echo "[select-gpu] PADDLE_GPU_ALL=1，暴露所有 GPU"
  exec "$@"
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
  exec "$@"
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
  exec "$@"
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

exec "$@"
