#!/usr/bin/env bash
# paddleocr-deploy.sh — 在內網機部署 PaddleOCR（不需要連外網）
# 把這支腳本、paddleocr-offline-*.tar.gz、SHA256SUMS 放在同一個目錄後執行：
#   ./paddleocr-deploy.sh check      # 只檢查，不改任何東西
#   ./paddleocr-deploy.sh deploy     # 檢查 → 確認 → 載入 → 啟動 → 實測；失敗自動還原（-y 不詢問）
#   ./paddleocr-deploy.sh rollback   # 換回上一版
#   ./paddleocr-deploy.sh test       # 重新實測文字與表格辨識
#   ./paddleocr-deploy.sh status | logs | stop | start（改完 .env 用 start 生效）
# 環境變數：
#   OCR_HOME=/opt/AgentWiki/shared/paddleocr   # 設定（.env）與資料的位置
#   OCR_USE=auto|gpu|cpu                       # 預設 auto：GPU 能用就用，否則 CPU（慢約 10 倍）
#   OCR_CONTAINER=paddleocr                    # 容器名稱
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OCR_HOME="${OCR_HOME:-/opt/AgentWiki/shared/paddleocr}"
NAME="${OCR_CONTAINER:-paddleocr}"
USE="${OCR_USE:-auto}"
STATE="$OCR_HOME/state"          # current / previous 映像
YES=0
die() { echo "✗ $*" >&2; exit 1; }
state() { cat "$STATE/$1" 2>/dev/null || true; }
port() { local p; p=$(sed -nE 's/^PADDLEOCR_PORT=([0-9]+).*/\1/p' "$OCR_HOME/.env" 2>/dev/null | tail -1); echo "${p:-${PADDLEOCR_PORT:-8866}}"; }
compose() { docker compose -p "$NAME-offline" --project-directory "$OCR_HOME" -f "$OCR_HOME/compose.yml" "$@"; }

find_package() {
  local found=("$HERE"/paddleocr-offline-*.tar.gz)
  [[ -f "${found[0]}" ]] || die "這個目錄沒有 paddleocr-offline-*.tar.gz"
  [[ ${#found[@]} -eq 1 ]] || die "這個目錄有多個映像包，只留要部署的那一個"
  TAR="${found[0]}"
  local id; id="$(basename "$TAR" .tar.gz)"; id="${id#paddleocr-offline-}"
  IMAGE="paddleocr-offline:$id"
}

check() {
  local bad=0 owner root free gpu
  [[ "$(uname -m)" == x86_64 ]] || { echo "✗ 只支援 x86_64，這台是 $(uname -m)"; bad=1; }
  docker info >/dev/null 2>&1 || die "無法使用 docker（沒有啟動，或這個帳號沒有權限）"
  docker compose version >/dev/null 2>&1 || die "沒有 docker compose 外掛"
  echo "✓ docker $(docker version -f '{{.Server.Version}}')，compose $(docker compose version --short)"
  echo "  驗證檔案完整性..."
  (cd "$HERE" && sha256sum -c --quiet SHA256SUMS) && echo "✓ 檔案完整" || { echo "✗ 檔案損壞，請用 binary 模式重新上傳"; bad=1; }

  local d="$OCR_HOME"; while [[ ! -e "$d" ]]; do d="$(dirname "$d")"; done
  [[ -w "$d" ]] && echo "✓ 可以寫入 $d" || { echo "✗ 沒有寫入權限：$d（用 OCR_HOME 換位置，或請管理者建立目錄）"; bad=1; }

  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "✓ 映像已載入過：$IMAGE"
  else
    root="$(docker info -f '{{.DockerRootDir}}')"
    free="$(df -BG --output=avail "$root" 2>/dev/null | tail -1 | tr -dc 0-9 || true)"
    if [[ -z "$free" ]]; then echo "⚠ 無法得知 $root 的剩餘空間，需要約 10 GB"
    elif [[ "$free" -lt 10 ]]; then echo "✗ $root 剩 ${free} GB，需要約 10 GB"; bad=1
    else echo "✓ $root 剩 ${free} GB"; fi
  fi
  free="$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
  [[ "$free" -ge 6 ]] && echo "✓ 可用記憶體 ${free} GB" || echo "⚠ 可用記憶體只有 ${free} GB，表格辨識可能不足"

  gpu="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -4 || true)"
  if [[ "$USE" == cpu ]]; then echo "✓ 指定使用 CPU"
  elif [[ -n "$gpu" ]]; then echo "✓ GPU：$gpu"
  elif [[ "$USE" == gpu ]]; then echo "✗ 指定使用 GPU，但偵測不到"; bad=1
  else echo "⚠ 偵測不到 GPU，會用 CPU（慢約 10 倍）"; fi

  # 容器不存在時 docker inspect 仍會印出空行，所以看結束碼，不能接在輸出後面
  owner="$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$NAME" 2>/dev/null)" || owner=-
  if [[ "$owner" != - && "$owner" != "$NAME-offline" ]]; then
    echo "✗ 已經有不是這支腳本建立的容器 ${NAME}（專案 ${owner:-無}），請先停止並移除它，或用 OCR_CONTAINER 換名稱"; bad=1
  elif [[ "$owner" == - ]] && command -v ss >/dev/null && ss -ltnH | awk '{print $4}' | grep -qE ":$(port)$"; then
    echo "✗ port $(port) 已被使用。換 port：PADDLEOCR_PORT=<port> $0 deploy（已有 .env 時改 .env）"; bad=1
  else
    echo "✓ port $(port)、容器名稱 $NAME 可用"
  fi
  echo "  位置：$OCR_HOME；版本：$(state current | grep . || echo 尚未安裝) → $IMAGE"
  [[ $bad -eq 0 ]] || die "檢查沒有通過，沒有做任何變更"
}

gpu_usable() {   # gpu_usable <映像>
  case "$USE" in
    cpu) return 1 ;;
    auto|gpu) ;;
    *) die "OCR_USE 只能是 auto、gpu、cpu" ;;
  esac
  docker run --rm --gpus all --entrypoint nvidia-smi "$1" -L 2>/dev/null | grep -q '^GPU ' && return 0
  [[ "$USE" != gpu ]] || die "容器內用不到 GPU，檢查驅動與 nvidia-container-toolkit"
  return 1
}

write_env() {   # 第一次：從映像產生並建立金鑰；之後：只補上新增的參數，不改既有的值
  local tpl line key; tpl="$(docker run --rm --network none --entrypoint cat "$1" /app/offline/env.offline)"
  if [[ ! -f "$OCR_HOME/.env" ]]; then
    key="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
    (umask 077; sed -E -e "s/^OCR_API_KEY=.*/OCR_API_KEY=$key/" -e "s/^PADDLEOCR_PORT=.*/PADDLEOCR_PORT=${PADDLEOCR_PORT:-8866}/" <<<"$tpl" > "$OCR_HOME/.env")
    echo "✓ 已建立 $OCR_HOME/.env，並產生 API 金鑰"
    return
  fi
  while IFS= read -r line; do
    [[ "$line" =~ ^([A-Z][A-Z0-9_]*)= ]] || continue
    grep -q "^${BASH_REMATCH[1]}=" "$OCR_HOME/.env" && continue
    [[ -z "$(tail -c1 "$OCR_HOME/.env")" ]] || echo >> "$OCR_HOME/.env"
    echo "$line" >> "$OCR_HOME/.env"; echo "  .env 補上 $line"
  done <<<"$tpl"
}

up() {   # up <映像>
  local gpu="" device=cpu
  if gpu_usable "$1"; then
    device=auto
    gpu='    deploy: {resources: {reservations: {devices: [{driver: nvidia, count: all, capabilities: [gpu]}]}}}'
  else
    echo "  使用 CPU"
  fi
  cat > "$OCR_HOME/compose.yml" <<YML
# 由 paddleocr-deploy.sh 產生，每次啟動都會覆寫；設定請改 .env
services:
  paddleocr:
    image: $1
    pull_policy: never
    container_name: $NAME
    init: true
    restart: unless-stopped
    ports: ["$(port):8866"]
    env_file: [.env]
    environment:
      OCR_DEVICE: $device
      PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK: "True"
    volumes: ["./data:/app/data"]
    logging: {driver: json-file, options: {max-size: 50m, max-file: "3"}}
$gpu
YML
  compose up -d --force-recreate
}

smoke() {
  local i
  echo "  等待服務啟動..."
  for i in $(seq 150); do
    docker exec "$NAME" curl -fsS http://127.0.0.1:8866/health >/dev/null 2>&1 && break
    [[ $i -lt 150 ]] || { docker logs --tail 40 "$NAME"; echo "✗ 5 分鐘內沒有啟動"; return 1; }
    sleep 2
  done
  docker exec "$NAME" python3 /app/offline/smoke.py
}

deploy() {
  local old answer
  find_package; check
  if [[ $YES -eq 0 ]]; then
    read -rp "要部署嗎？（y/N）：" answer || answer=""
    [[ "$answer" == [yY] ]] || die "已取消，沒有做任何變更"
  fi
  mkdir -p "$OCR_HOME/data" "$STATE"
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "載入映像（數分鐘）..."; docker load -i "$TAR"
    docker image inspect "$IMAGE" >/dev/null 2>&1 || die "載入後找不到 $IMAGE"
  fi
  write_env "$IMAGE"
  old="$(state current)"
  if up "$IMAGE" && smoke; then
    [[ -z "$old" || "$old" == "$IMAGE" ]] || echo "$old" > "$STATE/previous"
    echo "$IMAGE" > "$STATE/current"
    echo ""
    echo "✓ 部署完成：$IMAGE，port $(port)"
    echo "  kb-stack 後台「PDF 品質」分頁 → PaddleOCR 服務設定：同一台主機填 http://host.docker.internal:$(port)"
    echo "  API 金鑰：grep OCR_API_KEY $OCR_HOME/.env"
    return
  fi
  if [[ -n "$old" ]]; then
    echo "✗ 新版驗證失敗，還原 $old"
    up "$old" && smoke && die "已還原到 $old"
    die "還原也失敗，看 docker logs $NAME"
  fi
  docker logs --tail 40 "$NAME" 2>&1 || true
  compose down || true
  die "部署失敗，容器已移除；設定保留在 $OCR_HOME"
}

rollback() {
  local prev cur; prev="$(state previous)"; cur="$(state current)"
  [[ -n "$prev" ]] || die "沒有上一版可以換回"
  docker image inspect "$prev" >/dev/null 2>&1 || die "映像 $prev 已不在這台主機"
  up "$prev" && smoke || die "換回 $prev 後驗證失敗，看 docker logs $NAME"
  echo "$cur" > "$STATE/previous"; echo "$prev" > "$STATE/current"
  echo "✓ 已換回 $prev"
}

installed() { [[ -n "$(state current)" ]] || die "還沒部署（$OCR_HOME）"; }

CMD="${1:-}"; [[ "${2:-}" != -y ]] || YES=1
case "$CMD" in
  check) find_package; check; echo "✓ 可以部署" ;;
  deploy) deploy ;;
  rollback) installed; rollback ;;
  test) installed; smoke ;;
  start) installed; up "$(state current)"; smoke ;;
  stop) installed; compose down ;;
  logs) installed; docker logs -f --tail 100 "$NAME" ;;
  status) installed; echo "版本：$(state current)（上一版：$(state previous | grep . || echo 無)）"; compose ps; docker exec "$NAME" curl -fsS http://127.0.0.1:8866/status; echo ;;
  *) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
