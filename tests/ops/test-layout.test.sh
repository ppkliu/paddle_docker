#!/usr/bin/env bash
# run.sh test-layout 的測試：在暫存目錄執行，docker 是假的，OCR 服務是本機的假 HTTP 服務
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
T=$(mktemp -d); trap 'kill "${PID:-}" 2>/dev/null; rm -rf "$T"' EXIT
fails=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }

mkdir -p "$T/bin" "$T/w/data"; cp "$ROOT/run.sh" "$T/w/"; cd "$T/w"
printf '#!/bin/sh\nprintf png > "%s/w/data/paddleocr_table.png"\n' "$T" > "$T/bin/docker"; chmod +x "$T/bin/docker"
export PATH="$T/bin:$PATH"
cat > "$T/server.py" <<'PY'
import http.server, json, pathlib, sys
t = pathlib.Path(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, code, body):
        self.send_response(code); self.end_headers(); self.wfile.write(body.encode())
    def do_GET(self): self.reply(200, (t / "status").read_text())
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        (t / "request").write_bytes(body)
        if self.headers.get("Authorization") != "Bearer s3cret-value": return self.reply(401, "{}")
        page = {"markdown": (t / "markdown").read_text()}
        self.reply(200, json.dumps({"result": {"ocrResults": [page]}}))
s = http.server.HTTPServer(("127.0.0.1", 0), H)
(t / "port").write_text(str(s.server_port)); s.serve_forever()
PY
python3 "$T/server.py" "$T" & PID=$!
for _ in $(seq 50); do [[ -s "$T/port" ]] && break; sleep 0.1; done
settings() { printf 'PADDLEOCR_PORT=%s\nOCR_API_KEY=%s\n' "$(cat "$T/port")" "$1" > .env; }
run() { out=$(./run.sh test-layout 2>&1); rc=$?; }
GOOD='<table><tr><td>Pin</td><td>Name</td></tr><tr><td>1</td><td>VDD</td></tr><tr><td>2</td><td>SCL</td></tr></table>'

settings s3cret-value; echo '{"layout":{}}' > "$T/status"; echo "$GOOD" > "$T/markdown"; run
ok "表格正確時通過" '[[ $rc -eq 0 ]] && grep -q "| 1 | VDD |" <<<"$out" && grep -q "✓" <<<"$out"'
ok "請求帶版面辨識並略過快取" 'python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not(d[\"layout\"] is True and d[\"useCache\"] is False and d[\"fileType\"]==1))" "$T/request"'
ok "金鑰不顯示" '! grep -q s3cret <<<"$out"'

echo 'Pin Name 1 VDD 2 SCL' > "$T/markdown"; run
ok "只有文字、沒有表格時失敗" '[[ $rc -ne 0 ]] && grep -q "表格和預期不同" <<<"$out"'
echo "${GOOD/VDD/VOD}" > "$T/markdown"; run
ok "儲存格文字不對時失敗" '[[ $rc -ne 0 ]]'

settings wrong; echo "$GOOD" > "$T/markdown"; run
ok "金鑰不對時失敗並說明" '[[ $rc -ne 0 ]] && grep -q "OCR_API_KEY 不對" <<<"$out"'
settings s3cret-value; echo '{"device":"gpu:0"}' > "$T/status"; : > "$T/request"; run
ok "沒開版面辨識時不送請求，並說明怎麼開" '[[ $rc -ne 0 && ! -s "$T/request" ]] && grep -q "set OCR_LAYOUT=1" <<<"$out"'

echo; [[ $fails -eq 0 ]] && echo "全部通過" || { echo "$fails 項失敗"; exit 1; }
