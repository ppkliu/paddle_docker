#!/usr/bin/env bash
# check-server.sh — 在伺服器上驗收：品質、速度、RAM、VRAM，以及 VRAM 不足時會不會改用 CPU
# 用法（先 ./run.sh start）：
#   ./check-server.sh          # 品質與效能，約 3–5 分鐘。不改任何設定
#   ./check-server.sh --oom    # 再加上「VRAM 不足」測試，約 3 分鐘
# 報告寫到 data/server-check-<時間>.md（不含主機名稱與 IP），可以直接貼回來分析。
#
# --oom 會另開兩個暫時容器，把服務所在那張 GPU 的 VRAM 幾乎佔滿約 1 分鐘，結束後移除。
# 那張卡上有其他程式時會拒絕執行，以免害它們失敗；確定可以時設 FORCE=1。
set -euo pipefail
cd "$(dirname "$0")"

OOM=0
case "${1:-}" in
  "") ;;
  --oom) OOM=1 ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
CALLER_KEY="${OCR_API_KEY:-}"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export OCR_API_KEY="${CALLER_KEY:-${OCR_API_KEY:-}}"

URL="http://localhost:${PADDLEOCR_PORT:-8866}"
STAMP=$(date +%Y%m%d-%H%M%S)
REPORT="data/server-check-${STAMP}.md"
PDF="data/check-dense10.pdf"
TEST=paddleocr-oomtest HOG=paddleocr-oomhog
TMP=$(mktemp -d)
FAILED=0
cleanup() { rm -rf "$TMP"; [[ $OOM -eq 0 ]] || docker rm -f "$TEST" "$HOG" >/dev/null 2>&1 || true; }
trap cleanup EXIT

say() { echo "$*" | tee -a "$REPORT"; }
result() {  # result <0=通過> <說明>
  if [[ $1 -eq 0 ]]; then say "- ✓ $2"; else say "- ✗ $2"; FAILED=1; fi
}
block() { { echo '```'; cat; echo '```'; } | tee -a "$REPORT"; }
field() { python3 -c 'import json,sys; print(json.load(sys.stdin).get(sys.argv[1]))' "$1"; }

mkdir -p data
curl -fsS "${URL}/health" >/dev/null || { echo "服務沒有回應，請先 ./run.sh start" >&2; exit 1; }

say "# 伺服器驗收 ${STAMP}"
say ""
say "- 核心：$(uname -r)，CPU $(nproc) 執行緒，RAM $(free -g | awk '/^Mem/{print $2}') GiB"
say "- GPU：$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | paste -sd'；' || echo 無)"
say ""
say "## 服務"
DEVICE=$(curl -fsS "${URL}/status" | field device)
[[ "$DEVICE" == gpu* ]] && rc=0 || rc=1
result $rc "使用的裝置：${DEVICE}"
docker run --rm -e OCR_DEVICE=cpu -v "$PWD:/repo:ro" paddleocr:latest \
  python3 -B -m unittest discover -s /repo/tests/server >"$TMP/unit" 2>&1 && rc=0 || rc=1
result $rc "單元測試：$(grep -E '^Ran' "$TMP/unit" || echo 無法執行)"

say ""
say "## 品質（內建測試集）"
python3 tests/zh/eval_ocr.py --url "$URL" --max-cer 0.05 >"$TMP/eval" 2>&1 && rc=0 || rc=1
result $rc "$(tail -1 "$TMP/eval")"

say ""
say "## 速度與記憶體（10 頁、每頁 30 行）"
docker exec paddleocr python3 -c '
from PIL import Image, ImageDraw, ImageFont
font, pages = ImageFont.load_default(size=40), []
for p in range(10):
    img = Image.new("RGB", (1654, 2339), "white")
    d = ImageDraw.Draw(img)
    for n in range(30):
        d.text((100, 100 + 70 * n), f"Page {p + 1} line {n + 1:02}: the quick brown fox jumps 0123456789", "black", font)
    pages.append(img)
pages[0].save("/app/'"$PDF"'", save_all=True, append_images=pages[1:], resolution=200)
'
python3 tests/perf/bench.py "$PDF" --url "$URL" -c 1 2 -n 10 \
  --options '{"useTextLayer": false, "useCache": false}' --json "data/server-check-${STAMP}.json" \
  >"$TMP/bench" 2>&1 && rc=0 || rc=1
block <"$TMP/bench"
result $rc "所有請求成功、文字一致、沒有改用 CPU"

if [[ $OOM -eq 1 ]]; then
  say ""
  say "## VRAM 不足時改用 CPU"
  GPU=$(docker logs paddleocr 2>&1 | grep -oE '挑選 GPU [0-9]+' | tail -1 | grep -oE '[0-9]+$' || echo "${PADDLE_GPU_INDEX:-0}")
  # 本服務自己的程序不算。驅動回報的可能是主機的 PID，也可能是容器內的 PID
  OWN=$(docker top paddleocr -eo pid | tail -n +2 | tr -d ' '; docker exec paddleocr sh -c 'ls /proc' | grep -E '^[0-9]+$')
  OTHERS=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -E '^[0-9]+$' | grep -vxF "$OWN" || true)
  if grep -qi microsoft /proc/version; then
    result 1 "略過：WSL 的 VRAM 不足時會借用系統 RAM，測不出來，還可能拖垮主機。請在原生 Linux 上執行"
  elif [[ -n "$OTHERS" && "${FORCE:-0}" != 1 ]]; then
    result 1 "略過：GPU ${GPU} 上還有其他程式（PID $(echo "$OTHERS" | paste -sd,)）。確定可以時設 FORCE=1"
  else
    docker run -d --init --name "$TEST" --gpus all -p 127.0.0.1::8866 \
      -v "$(realpath "${PADDLEOCR_MODELS_DIR:-./models}"):/models" -v "$PWD/config:/app/config:ro" \
      -e PADDLE_GPU_INDEX="$GPU" -e OCR_GPU_RETRY_SECONDS=10 paddleocr:latest >/dev/null
    TURL="http://$(docker port "$TEST" 8866 | head -1)"
    for _ in $(seq 90); do curl -fsS "${TURL}/health" >/dev/null 2>&1 && break; sleep 2; done
    { printf '{"fileType":0,"visualize":false,"useCache":false,"useTextLayer":false,"file":"'; base64 -w0 "$PDF"; printf '"}'; } >"$TMP/req"
    send() { curl -sS -m 900 -X POST "${TURL}/ocr" -H 'Content-Type: application/json' --data-binary "@$TMP/req" >"$TMP/$1" || true; }
    texts() { python3 -c 'import json,sys; print([p["prunedResult"]["rec_texts"] for p in json.load(open(sys.argv[1]))["result"]["ocrResults"]])' "$TMP/$1" 2>/dev/null; }
    send before
    docker run -d --init --name "$HOG" --gpus all -e PADDLE_GPU_INDEX="$GPU" paddleocr:latest python3 -c '
import paddle, time
held, size = [], 512
while size >= 16:  # 一直拿到連 16 MB 都拿不到為止
    try:
        held.append(paddle.zeros([size, 1 << 18], dtype="float32"))
    except Exception:
        size //= 2
print("full", flush=True)
time.sleep(600)' >/dev/null
    for _ in $(seq 60); do docker logs "$HOG" 2>&1 | grep -q '^full' && break; sleep 1; done
    say "- 佔用後 GPU ${GPU}：$(nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv,noheader)"
    send during
    curl -sS "${TURL}/status" >"$TMP/status" || echo '{}' >"$TMP/status"
    if [[ "$(field fallbackCount <"$TMP/status")" -gt 0 ]] 2>/dev/null; then
      result 0 "已改用 CPU：$(field lastGpuError <"$TMP/status" | cut -c1-160)"
    else
      result 1 "沒有改用 CPU"
    fi
    [[ -n "$(texts before)" && "$(texts before | wc -c)" -eq "$(texts during | wc -c)" ]] && rc=0 || rc=1
    result $rc "VRAM 不足時，請求仍完整回傳 10 頁"
    docker rm -f "$HOG" >/dev/null
    sleep 12
    send after
    [[ "$(curl -sS "${TURL}/status" | field device)" == gpu* ]] && rc=0 || rc=1
    result $rc "VRAM 釋放後回到 GPU"
    [[ "$(docker inspect -f '{{.State.Running}} {{.RestartCount}}' "$TEST")" == "true 0" ]] && rc=0 || rc=1
    result $rc "過程中服務沒有中止"
  fi
fi

echo ""
echo "報告：${REPORT}"
exit $FAILED
