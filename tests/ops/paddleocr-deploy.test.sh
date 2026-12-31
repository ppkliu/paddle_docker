#!/usr/bin/env bash
# offline/paddleocr-deploy.sh 的測試：在暫存目錄執行，docker 是假的
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; echo "$out" | tail -15; fails=$((fails + 1)); fi; }

mkdir -p "$T/bin" "$T/fake"
cat > "$T/bin/docker" <<'SH'
#!/usr/bin/env bash
F="$FAKE"; echo "$*" >> "$F/calls"
case "$*" in
  "info -f"*) echo / ;;
  "version -f"*) echo 29.0 ;;
  "compose version"*) echo 2.40 ;;
  "image inspect "*) grep -qxF "$3" "$F/images" ;;
  "load -i "*) id="$(basename "$3" .tar.gz)"; echo "paddleocr-offline:${id#paddleocr-offline-}" >> "$F/images" ;;
  "inspect -f"*) [[ -f "$F/owner" ]] && cat "$F/owner" || { echo; exit 1; } ;;
  *"--entrypoint nvidia-smi"*) [[ -f "$F/gpu" ]] && echo "GPU 0: fake" ;;
  *"env.offline") printf '# 服務埠\nPADDLEOCR_PORT=8866\nOCR_API_KEY=\nOCR_LAYOUT=1\n' ;;
  "exec "*smoke.py) img="$(sed -n 's/^    image: //p' "$OCR_HOME/compose.yml")"; ! grep -qxF "$img" "$F/broken" ;;
esac
SH
printf '#!/bin/sh\nexit 1\n' > "$T/bin/nvidia-smi"; printf '#!/bin/sh\n' > "$T/bin/ss"
chmod +x "$T/bin/"*
export PATH="$T/bin:$PATH" FAKE="$T/fake" OCR_HOME="$T/home"
: > "$FAKE/images"; : > "$FAKE/broken"
pkg() {
  mkdir -p "$T/$1"; cp "$ROOT/offline/paddleocr-deploy.sh" "$T/$1/"; echo "$1" > "$T/$1/paddleocr-offline-$1.tar.gz"
  (cd "$T/$1" && sha256sum ./*.tar.gz paddleocr-deploy.sh > SHA256SUMS)
}
run() { local d="$1"; shift; out=$("$T/$d/paddleocr-deploy.sh" "$@" 2>&1 </dev/null); rc=$?; }
pkg v1; pkg v2; pkg v3; pkg bad; echo x >> "$T/bad/paddleocr-offline-bad.tar.gz"

run v1 check
ok "check 通過且不寫任何東西" '[[ $rc -eq 0 && ! -e "$OCR_HOME" ]]'
run bad deploy -y
ok "檔案損壞時不部署" '[[ $rc -ne 0 && ! -e "$OCR_HOME" ]] && ! grep -q "^load" "$FAKE/calls"'
run v1 deploy
ok "沒有確認就不部署" '[[ $rc -ne 0 && ! -e "$OCR_HOME" ]]'
echo other > "$FAKE/owner"; run v1 deploy -y; rm "$FAKE/owner"
ok "不動別人建立的同名容器" '[[ $rc -ne 0 && ! -e "$OCR_HOME" ]]'

run v1 deploy -y
KEY=$(sed -n 's/^OCR_API_KEY=//p' "$OCR_HOME/.env")
ok "第一次部署成功" '[[ $rc -eq 0 && "$(cat "$OCR_HOME/state/current")" == paddleocr-offline:v1 ]]'
ok "產生金鑰、權限 600、不顯示" '[[ ${#KEY} -eq 64 && "$(stat -c %a "$OCR_HOME/.env")" == 600 ]] && ! grep -q "$KEY" <<<"$out"'
ok "沒有 GPU 時用 CPU" 'grep -q "OCR_DEVICE: cpu" "$OCR_HOME/compose.yml" && ! grep -q nvidia "$OCR_HOME/compose.yml"'

sed -i '/^OCR_LAYOUT=/d' "$OCR_HOME/.env"; touch "$FAKE/gpu"; echo paddleocr-offline > "$FAKE/owner"
run v2 deploy -y
ok "更新時保留金鑰並補上新參數" '[[ $rc -eq 0 ]] && grep -qx "OCR_API_KEY=$KEY" "$OCR_HOME/.env" && grep -qx "OCR_LAYOUT=1" "$OCR_HOME/.env"'
ok "有 GPU 時要求 GPU" 'grep -q "OCR_DEVICE: auto" "$OCR_HOME/compose.yml" && grep -q nvidia "$OCR_HOME/compose.yml"'

echo paddleocr-offline:v3 > "$FAKE/broken"; run v3 deploy -y
ok "新版驗證失敗時自動還原" '[[ $rc -ne 0 && "$(cat "$OCR_HOME/state/current")" == paddleocr-offline:v2 ]] && grep -q "image: paddleocr-offline:v2" "$OCR_HOME/compose.yml"'
run v2 rollback
ok "rollback 換回上一版" '[[ $rc -eq 0 && "$(cat "$OCR_HOME/state/current")" == paddleocr-offline:v1 && "$(cat "$OCR_HOME/state/previous")" == paddleocr-offline:v2 ]]'

[[ $fails -eq 0 ]] && echo "全部通過" || { echo "$fails 項失敗"; exit 1; }
