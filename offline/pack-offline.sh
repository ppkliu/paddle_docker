#!/usr/bin/env bash
# pack-offline.sh — 打包內網用的 PaddleOCR 映像（內含模型）
# 用法: ./offline/pack-offline.sh      # 產物在 dist/<版本>/
#   SKIP_SMOKE=1                       # 不做斷網實測（不建議）
#   SMOKE_DEVICE=cpu                   # 實測用 CPU（預設有 GPU 就用 GPU）
# 以現有的 paddleocr:latest 為底，不重新下載套件。server/ 等有改過就要先 ./build.sh。
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=paddleocr:latest
ID="$(date +%Y%m%d)-$(git rev-parse --short HEAD)"
IMAGE="paddleocr-offline:${ID}"
OUT="dist/${ID}"
TEST="paddleocr-packtest-$$"
TMP=$(mktemp -d)
trap 'docker rm -f "$TEST" >/dev/null 2>&1 || true; rm -rf "$TMP"' EXIT
die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== 1/5 檢查 ==="
docker image inspect "$BASE" >/dev/null 2>&1 || die "沒有 ${BASE}，先執行 ./build.sh"
[[ -z "$(git status --porcelain -- server config select-gpu.sh Dockerfile .env.example)" ]] || die "有未提交的程式修改，版本無法對應"
# 映像裡的程式要和目前的原始碼相同
docker create --name "$TEST" "$BASE" >/dev/null
docker cp -q "$TEST:/app" "$TMP/app"; docker cp -q "$TEST:/usr/local/bin/select-gpu.sh" "$TMP/"
docker rm "$TEST" >/dev/null
diff -rq -x __pycache__ server "$TMP/app/server" && diff -rq config "$TMP/app/config" && diff -q select-gpu.sh "$TMP/select-gpu.sh" \
  || die "${BASE} 和目前的原始碼不同，先執行 ./build.sh"
# 服務會用到的模型都要在，而且不能是下載到一半的
for m in PP-LCNet_x1_0_doc_ori PP-LCNet_x1_0_textline_ori PP-OCRv6_medium_det PP-OCRv6_medium_rec \
         PP-DocLayout_plus-L PP-DocBlockLayout PP-LCNet_x1_0_table_cls SLANeXt_wired SLANet_plus \
         RT-DETR-L_wired_table_cell_det RT-DETR-L_wireless_table_cell_det; do
  [[ -s "models/official_models/$m/inference.pdiparams" ]] || die "缺少模型 ${m}：先 ./run.sh start && ./run.sh test && ./run.sh test-layout"
done
echo "✓ 映像與原始碼一致，模型齊全"

echo "=== 2/5 建置 ${IMAGE} ==="
# 執行期設定：去掉只有建置才用的參數與模型目錄，關閉連外檢查
sed -e '/^# 服務埠/,$!d' .env.example | sed -E \
  -e '/^PADDLEOCR_MODELS_DIR=/d' -e '/^# 模型快取目錄/d' \
  -e 's/^(PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=).*/\1True/' > "$TMP/env.offline"
for k in PADDLEOCR_PORT OCR_API_KEY OCR_LAYOUT PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True; do
  grep -q "^$k" "$TMP/env.offline" || die ".env.example 的格式變了，產生的設定缺少 $k"
done
mkdir "$TMP/meta"; mv "$TMP/env.offline" "$TMP/meta/"
docker build -f offline/Dockerfile --build-context "meta=$TMP/meta" --build-arg "BASE_IMAGE=$BASE" \
  --label "paddleocr.offline.id=${ID}" --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" -t "$IMAGE" .

echo "=== 3/5 斷網實測 ==="
if [[ "${SKIP_SMOKE:-0}" == 1 ]]; then
  echo "略過（SKIP_SMOKE=1）"
else
  GPU=()
  [[ "${SMOKE_DEVICE:-auto}" == cpu ]] || ! nvidia-smi -L >/dev/null 2>&1 || GPU=(--gpus all)
  docker run -d --init --network none "${GPU[@]}" --name "$TEST" "$IMAGE" >/dev/null
  for i in $(seq 150); do
    docker exec "$TEST" curl -fsS http://127.0.0.1:8866/health >/dev/null 2>&1 && break
    [[ $i -lt 150 ]] || { docker logs --tail 40 "$TEST"; die "服務沒有啟動"; }
    sleep 2
  done
  docker exec "$TEST" python3 /app/offline/smoke.py || { docker logs --tail 40 "$TEST"; die "斷網實測失敗，沒有產生包"; }
  docker rm -f "$TEST" >/dev/null
fi

echo "=== 4/5 匯出 ==="
mkdir -p "$OUT"
TAR="paddleocr-offline-${ID}.tar.gz"
if command -v pigz >/dev/null; then GZ=(pigz -6); else GZ=(gzip -6); fi
docker save "$IMAGE" | "${GZ[@]}" > "$OUT/$TAR.part"
mv "$OUT/$TAR.part" "$OUT/$TAR"
install -m 755 offline/paddleocr-deploy.sh "$OUT/"
(cd "$OUT" && sha256sum "$TAR" paddleocr-deploy.sh > SHA256SUMS)

echo "=== 5/5 驗證產物 ==="
(cd "$OUT" && sha256sum -c SHA256SUMS)
tar -xzOf "$OUT/$TAR" manifest.json | grep -qF "\"$IMAGE\"" || die "包裡沒有 $IMAGE"
echo ""
echo "完成：$(realpath "$OUT")"
ls -lh "$OUT"
