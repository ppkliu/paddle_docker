#!/usr/bin/env bash
# sync-env.sh 與 run.sh 的整合測試：在暫存目錄執行，docker 與 nvidia-smi 是假的
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
fresh() { rm -rf "$T/w"; mkdir -p "$T/w"; cp "$ROOT"/{sync-env.sh,run.sh,.env.example,docker-compose.yml} "$T/w/"; cd "$T/w"; }

fresh; out=$(./sync-env.sh); rc=$?
ok "沒有 .env 時不建立檔案" '[[ $rc -eq 0 && ! -e .env ]]'

fresh; printf 'PADDLEOCR_PORT=9000\n# OCR_JOBS=0\nOCR_API_KEY=s3cret-value' > .env; chmod 600 .env; cp .env before
out=$(./sync-env.sh -n); rc=$?
ok "-n 不寫入，結束碼 1" '[[ $rc -eq 1 ]] && cmp -s .env before && ! ls .env.bak-* 2>/dev/null'
out=$(./sync-env.sh); rc=$?
ok "原有內容一字不動，最後一行沒有換行也不會接壞" '[[ $rc -eq 0 ]] && [[ "$(head -c "$(stat -c %s before)" .env)" == "$(cat before)" ]] && grep -qx "OCR_API_KEY=s3cret-value" .env'
ok "補齊所有參數，註解掉的也算缺少" '[[ -z "$(comm -23 <(grep -oE "^[A-Z_]+=" .env.example | sort) <(grep -oE "^[A-Z_]+=" .env | sort))" ]] && grep -qx "OCR_JOBS=1" .env'
ok "自訂的 port 保留，金鑰不顯示" 'grep -qx "PADDLEOCR_PORT=9000" .env && ! grep -q s3cret <<<"$out"'
ok "有備份，權限不變" 'cmp -s before .env.bak-* && [[ $(stat -c %a .env) == 600 && $(stat -c %a .env.bak-*) == 600 ]]'
cp .env after; out=$(./sync-env.sh --quiet); rc=$?
ok "再跑一次沒有動作也沒有輸出" '[[ $rc -eq 0 && -z "$out" ]] && cmp -s .env after'

fresh; sed 's/^OCR_LAYOUT=1/OCR_LAYOUT=0/' .env.example > .env
out=$(./sync-env.sh)
ok "舊值只提醒，不自動更改" 'grep -q "set OCR_LAYOUT=1" <<<"$out" && grep -qx "OCR_LAYOUT=0" .env'
out=$(./sync-env.sh -n); rc=$?
ok "-n 遇到舊值時結束碼 1" '[[ $rc -eq 1 ]]'
out=$(./sync-env.sh --set OCR_LAYOUT=1); rc=$?
ok "--set 改掉舊值，只動那一行" '[[ $rc -eq 0 ]] && cmp -s .env .env.example && ! grep -q "⚠️" <<<"$out"'
ok "--set 拒絕不認得的參數與特殊字元" '! ./sync-env.sh --set NOPE=1 2>/dev/null && ! ./sync-env.sh --set "OCR_API_KEY=\$(id)" 2>/dev/null && cmp -s .env .env.example'

fresh; mkdir shared; sed '/^OCR_JOBS=/d' .env.example > shared/env; ln -s shared/env .env
./sync-env.sh >/dev/null; ./sync-env.sh --set OCR_CACHE_MB=0 >/dev/null
ok ".env 是 symlink 時寫到實體檔" '[[ -L .env ]] && grep -qx "OCR_JOBS=1" shared/env && grep -qx "OCR_CACHE_MB=0" shared/env'

fresh; printf 'OCR_LAYOUT=0\r\n' > .env; out=$(./sync-env.sh --quiet)
ok "Windows 換行也認得舊值" 'grep -q "OCR_LAYOUT=0" <<<"$out"'

ok "範本與 docker-compose.yml 的預設值一致（補上去不會改變行為）" '
  bad=0; while IFS= read -r m; do k=${m%%:-*}; v=${m#*:-}
    [[ "$(grep -m1 "^$k=" "$ROOT/.env.example" | cut -d= -f2-)" == "$v" ]] || { echo "  $k"; bad=1; }
  done < <(grep -oE "\\$\{[A-Z_]+:-[^}]*" "$ROOT/docker-compose.yml" | sed "s/^..//"); [[ $bad -eq 0 ]]'

mkdir -p "$T/bin"; printf '#!/bin/sh\necho "docker $*" >> "$LOG"; env | grep ^OCR_JOBS= >> "$LOG"; exit 0\n' > "$T/bin/docker"
printf '#!/bin/sh\necho "GPU 0: fake"\n' > "$T/bin/nvidia-smi"; chmod +x "$T"/bin/*
export LOG="$T/log" PATH="$T/bin:$PATH"
fresh; echo 'OCR_LAYOUT=0' > .env; : > "$LOG"; out=$(./run.sh restart 2>&1); rc=$?
ok "run.sh restart 先補參數再啟動，並提醒舊值" '[[ $rc -eq 0 ]] && grep -qx "OCR_JOBS=1" "$LOG" && grep -q "compose up -d" "$LOG" && grep -q "set OCR_LAYOUT=1" <<<"$out"'
fresh; echo 'OCR_LAYOUT=0' > .env; ./run.sh logs >/dev/null 2>&1
ok "其他子命令不動 .env" '[[ $(cat .env) == "OCR_LAYOUT=0" ]]'
fresh; echo 'OCR_LAYOUT=1' > .env; printf '#!/bin/sh\nexit 3\n' > sync-env.sh; : > "$LOG"; out=$(./run.sh start 2>&1); rc=$?
ok "檢查失敗不擋啟動" '[[ $rc -eq 0 ]] && grep -q "compose up -d" "$LOG" && grep -q "檢查 .env" <<<"$out"'

echo; [[ $fails -eq 0 ]] && echo "全部通過" || { echo "$fails 項失敗"; exit 1; }
