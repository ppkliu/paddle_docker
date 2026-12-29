#!/usr/bin/env bash
# run.sh — 啟動 / 停止 / 查看 PaddleOCR 容器
# 用法:
#   ./run.sh start            # 啟動
#   ./run.sh stop             # 停止
#   ./run.sh restart          # 重啟（會重新挑選 GPU）
#   ./run.sh logs             # 追蹤 log
#   ./run.sh status           # 狀態
#   ./run.sh test [檔案]      # 發送 OCR 測試請求；不給檔案時在容器內產生一份測試 PDF
#   ./run.sh test-layout      # 送一張小表格圖做版面辨識，檢查回傳的表格；第一次會下載模型（約 850 MB）
#   ./run.sh ocr <檔案>       # OCR 指定的 PDF / 圖片，輸出完整 JSON（文字、分數、座標）
# 環境變數:
#   OCR_DEVICE=cpu            # 強制用 CPU（預設 auto：有 GPU 就用 GPU，不能用時改用 CPU）
#   OCR_VISUALIZE=1           # 回應附上視覺化圖片（預設不附，10 頁 PDF 可達約 28 MB）
set -euo pipefail
CALLER_PWD="$PWD"             # 相對路徑的檔案參數以呼叫時的目錄為準
cd "$(dirname "$0")"

# 新版加了參數時，舊的 .env 不會有：啟動前補上預設值，並提醒過時的值
case "${1:-start}" in
  start|restart) ./sync-env.sh --quiet || echo "⚠️  無法檢查 .env，照原本的設定啟動" ;;
esac

CALLER_DEVICE="${OCR_DEVICE:-}"   # 命令列指定的裝置優先於 .env
if [[ -f .env ]]; then
  set -a; source .env; set +a
fi
export OCR_DEVICE="${CALLER_DEVICE:-${OCR_DEVICE:-auto}}"

# compose 預設要求 GPU，用 CPU 時要疊加 docker-compose.cpu.yml，否則容器無法建立
COMPOSE=(docker compose)
USE_CPU=0
use_cpu() {
  USE_CPU=1
  COMPOSE=(docker compose -f docker-compose.yml -f docker-compose.cpu.yml)
}
# auto 時，容器若因 GPU 相關原因無法建立（例如沒裝 nvidia-container-toolkit），改用 CPU 再試一次
compose_up() {
  local log rc=0
  log=$(mktemp)
  "${COMPOSE[@]}" up -d 2>&1 | tee "$log" || rc=$?
  if [[ $rc -ne 0 && "$OCR_DEVICE" == auto && $USE_CPU -eq 0 ]] && grep -qiE 'nvidia|gpu|cdi' "$log"; then
    echo "⚠️  無法以 GPU 啟動容器，改用 CPU（會慢數倍）"
    use_cpu
    rc=0
    "${COMPOSE[@]}" up -d || rc=$?
  fi
  rm -f "$log"
  return "$rc"
}
select_device() {
  case "$OCR_DEVICE" in
    cpu) use_cpu ;;
    auto)
      if ! nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then
        echo "host 偵測不到 GPU，改用 CPU（會慢數倍）"
        use_cpu
      fi
      ;;
    *) echo "ERROR: OCR_DEVICE 只能是 auto 或 cpu，目前是 '${OCR_DEVICE}'" >&2; exit 1 ;;
  esac
}

PORT="${PADDLEOCR_PORT:-8866}"
URL="http://localhost:${PORT}"

# 把檔案包成 PaddleX serving 的 JSON 請求：{"file": base64, "fileType": 0=PDF / 1=圖片}
# 用 --data @檔案，避免大檔 base64 超過命令列長度上限
post_file() {  # post_file <檔案> [附加的 JSON 欄位，例如 ,"layout":true]
  local file="$1" extra="${2:-}" ftype req rc=0 visualize=false
  [[ "$file" == /* ]] || file="${CALLER_PWD}/${file}"
  [[ "${OCR_VISUALIZE:-0}" == 1 ]] && visualize=true
  [[ -f "$file" ]] || { echo "找不到檔案: $file" >&2; return 1; }
  case "${file,,}" in
    *.pdf) ftype=0 ;;
    *)     ftype=1 ;;
  esac
  req=$(mktemp)
  printf '{"fileType":%d,"visualize":%s%s,"file":"' "$ftype" "$visualize" "$extra" > "$req"
  base64 -w0 "$file" >> "$req"
  printf '"}' >> "$req"
  # 金鑰用設定檔傳給 curl，不會出現在程序列表
  curl -fsS -X POST "${URL}/ocr" -H 'Content-Type: application/json' --data-binary "@${req}" \
    -K <([[ -z "${OCR_API_KEY:-}" ]] || printf 'header = "Authorization: Bearer %s"\n' "$OCR_API_KEY") || rc=$?
  rm -f "$req"
  return "$rc"
}

# 只印出每頁辨識到的文字
summarize() {
  python3 -c '
import json, sys
d = json.load(sys.stdin)
pages = d["result"]["ocrResults"]
print(f"頁數: {len(pages)}")
for i, p in enumerate(pages, 1):
    texts = p["prunedResult"].get("rec_texts", [])
    print(f"--- 第 {i} 頁（{len(texts)} 行）")
    for t in texts:
        print("  " + t)
'
}

case "${1:-start}" in
  start)
    select_device
    mkdir -p data "${PADDLEOCR_MODELS_DIR:-./models}"
    compose_up
    echo "PaddleOCR 已啟動 (port ${PORT})；第一次啟動要下載模型，用 ./run.sh logs 觀察"
    ;;
  stop)
    docker compose down
    echo "PaddleOCR 已停止"
    ;;
  restart)
    select_device
    docker compose down
    compose_up
    echo "PaddleOCR 已重啟"
    ;;
  logs)
    docker compose logs -f paddleocr
    ;;
  status)
    docker compose ps
    echo ""
    if curl -fsS "${URL}/health" 2>/dev/null; then
      echo ""
      echo "✓ Health check passed"
      echo "裝置: $(curl -fsS "${URL}/status" 2>/dev/null || echo 未知)"
    else
      echo "✗ Health check failed (服務可能仍在啟動或下載模型中)"
    fi
    ;;
  test)
    echo "=== 測試 PaddleOCR API（${URL}/ocr）==="
    TEST_FILE="${2:-}"
    if [[ -z "$TEST_FILE" ]]; then
      # 容器內有 Pillow，用它產生 2 頁測試 PDF，host 不需要裝 Python 套件
      TEST_FILE="${PWD}/data/paddleocr_test.pdf"
      mkdir -p data
      docker exec paddleocr python3 -c '
from PIL import Image, ImageDraw, ImageFont
pages = []
for text in ("Hello PaddleOCR page 1", "PDF OCR test page 2"):
    img = Image.new("RGB", (1200, 400), "white")
    d = ImageDraw.Draw(img)
    d.text((60, 150), text, fill="black", font=ImageFont.load_default(size=64))
    pages.append(img)
pages[0].save("/app/data/paddleocr_test.pdf", save_all=True, append_images=pages[1:])
'
      echo "已產生測試 PDF: ${TEST_FILE}"
    fi
    post_file "$TEST_FILE" | summarize
    ;;
  test-layout)
    echo "=== 測試版面與表格辨識（${URL}/ocr）==="
    STATUS=$(curl -fsS "${URL}/status") || { echo "✗ 服務沒有回應，請先 ./run.sh start" >&2; exit 1; }
    if [[ "$STATUS" != *'"layout"'* ]]; then
      echo "✗ 沒有開啟版面辨識。開啟：./sync-env.sh --set OCR_LAYOUT=1 && ./run.sh restart" >&2
      exit 1
    fi
    TEST_FILE="${PWD}/data/paddleocr_table.png"
    mkdir -p data
    docker exec paddleocr python3 -c '
from PIL import Image, ImageDraw, ImageFont
img = Image.new("RGB", (420, 200), "white")
d = ImageDraw.Draw(img)
for r, row in enumerate((("Pin", "Name"), ("1", "VDD"), ("2", "SCL"))):
    for c, text in enumerate(row):
        x, y = 20 + c * 190, 15 + r * 56
        d.rectangle([x, y, x + 190, y + 56], outline="black", width=2)
        d.text((x + 20, y + 12), text, fill="black", font=ImageFont.load_default(size=26))
img.save("/app/data/paddleocr_table.png")
'
    SECONDS=0
    RESPONSE=$(post_file "$TEST_FILE" ',"layout":true,"useCache":false') || {
      echo "✗ 請求失敗（${SECONDS} 秒）。401 = OCR_API_KEY 不對；其他錯誤看 docker logs --tail 50 paddleocr" >&2; exit 1; }
    echo "耗時 ${SECONDS} 秒（第一次含下載與載入模型）"
    python3 -c '
import json, re, sys
want = [["Pin", "Name"], ["1", "VDD"], ["2", "SCL"]]
markdown = json.load(sys.stdin)["result"]["ocrResults"][0].get("markdown") or ""
rows = [[re.sub("<[^>]+>", "", c).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
        for r in re.findall(r"<tr[^>]*>(.*?)</tr>", markdown, re.S)]
for row in rows:
    print("  | " + " | ".join(row) + " |")
if rows != want:
    sys.exit(f"✗ 表格和預期不同，預期 {want}，回傳的 markdown：{markdown[:500]!r}")
print("✓ 表格的列、欄與文字都正確")
' <<<"$RESPONSE"
    ;;
  ocr)
    [[ -n "${2:-}" ]] || { echo "Usage: $0 ocr <file.pdf|image>"; exit 1; }
    post_file "$2"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|logs|status|test [file]|test-layout|ocr <file>}"
    exit 1
    ;;
esac
