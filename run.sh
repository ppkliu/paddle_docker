#!/usr/bin/env bash
# run.sh — 啟動 / 停止 / 查看 PaddleOCR 容器
# 用法:
#   ./run.sh start            # 啟動
#   ./run.sh stop             # 停止
#   ./run.sh restart          # 重啟（會重新挑選 GPU）
#   ./run.sh logs             # 追蹤 log
#   ./run.sh status           # 狀態
#   ./run.sh test [檔案]      # 發送 OCR 測試請求；不給檔案時在容器內產生一份測試 PDF
#   ./run.sh ocr <檔案>       # OCR 指定的 PDF / 圖片，輸出完整 JSON（文字、分數、座標）
# 環境變數:
#   OCR_VISUALIZE=1           # 回應附上視覺化圖片（預設不附，10 頁 PDF 可達約 28 MB）
set -euo pipefail
CALLER_PWD="$PWD"             # 相對路徑的檔案參數以呼叫時的目錄為準
cd "$(dirname "$0")"

if [[ -f .env ]]; then
  set -a; source .env; set +a
fi

PORT="${PADDLEOCR_PORT:-8866}"
URL="http://localhost:${PORT}"

# 把檔案包成 PaddleX serving 的 JSON 請求：{"file": base64, "fileType": 0=PDF / 1=圖片}
# 用 --data @檔案，避免大檔 base64 超過命令列長度上限
post_file() {
  local file="$1" ftype req rc=0 visualize=false
  [[ "$file" == /* ]] || file="${CALLER_PWD}/${file}"
  [[ "${OCR_VISUALIZE:-0}" == 1 ]] && visualize=true
  [[ -f "$file" ]] || { echo "找不到檔案: $file" >&2; return 1; }
  case "${file,,}" in
    *.pdf) ftype=0 ;;
    *)     ftype=1 ;;
  esac
  req=$(mktemp)
  printf '{"fileType":%d,"visualize":%s,"file":"' "$ftype" "$visualize" > "$req"
  base64 -w0 "$file" >> "$req"
  printf '"}' >> "$req"
  curl -fsS -X POST "${URL}/ocr" -H 'Content-Type: application/json' --data-binary "@${req}" || rc=$?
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
    mkdir -p data "${PADDLEOCR_MODELS_DIR:-./models}"
    docker compose up -d
    echo "PaddleOCR 已啟動 (port ${PORT})；第一次啟動要下載模型，用 ./run.sh logs 觀察"
    ;;
  stop)
    docker compose down
    echo "PaddleOCR 已停止"
    ;;
  restart)
    docker compose down
    docker compose up -d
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
  ocr)
    [[ -n "${2:-}" ]] || { echo "Usage: $0 ocr <file.pdf|image>"; exit 1; }
    post_file "$2"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|logs|status|test [file]|ocr <file>}"
    exit 1
    ;;
esac
