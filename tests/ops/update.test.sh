#!/usr/bin/env bash
# check-update.sh 與 update.sh 的測試：在暫存目錄用本機的 repo 代替 GitHub
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export GIT_CONFIG_GLOBAL=/dev/null GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
fails=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi; }
push() { mkdir -p "$(dirname "$T/dev/$1")"; echo "$2" >>"$T/dev/$1"; git -C "$T/dev" add -A; git -C "$T/dev" commit -qm "$3"; git -C "$T/dev" push -q origin main; }
fresh() {
  cd "$T" && rm -rf hub dev srv
  git init -q --bare -b main "$T/hub"; git clone -q "$T/hub" "$T/dev" 2>/dev/null; git -C "$T/dev" checkout -q -B main
  cp "$ROOT"/{check-update.sh,update.sh} "$T/dev/"; push README.md one "first"
  git clone -q "$T/hub" "$T/srv"; cd "$T/srv" || exit 1
}
head_of() { git -C "$1" rev-parse HEAD; }

fresh; out=$(./update.sh <<<y); rc=$?
ok "已經是最新時不動作" '[[ $rc -eq 0 ]] && grep -q "已經是最新" <<<"$out"'
push docs/a.md x "docs: a"; before=$(head_of .); out=$(./check-update.sh); rc=$?
ok "check-update.sh 只列出，不更新" '[[ $rc -eq 0 && $(head_of .) == "$before" && -z "$(git status --porcelain)" ]] && grep -q "docs: a" <<<"$out"'
./update.sh </dev/null >/dev/null 2>&1; rc=$?
ok "沒有輸入 y 就不更新" '[[ $rc -eq 1 && $(head_of .) == "$before" ]]'
printf '#!/bin/sh\ntouch "%s/hooked"\n' "$T" >.git/hooks/post-merge; chmod +x .git/hooks/post-merge
echo secret >.env; out=$(./update.sh <<<y); rc=$?
ok "更新到最新，不執行 hook，不動 .env" '[[ $rc -eq 0 && $(head_of .) == $(head_of "$T/dev") && ! -e "$T/hooked" && $(cat .env) == secret ]]'
ok "只改文件時不要求 build" '! grep -q "build.sh" <<<"$out"'
push server/app.py x "feat: server"; push update.sh "# 變更" "chore: self"; out=$(./update.sh <<<y); rc=$?
ok "映像內容變更時提示 build；更新到自己也正常結束" '[[ $rc -eq 0 ]] && grep -q "build.sh" <<<"$out" && tail -1 update.sh | grep -q 變更'

push config/OCR.yaml x "feat: config"; out=$(./update.sh <<<y)
ok "只改 config 時提示重啟，不要求 build" 'grep -q "run.sh restart" <<<"$out" && ! grep -q "build.sh" <<<"$out"'

push README.md two "docs: two"; echo local >>README.md; before=$(head_of .); out=$(./update.sh 2>&1 <<<y); rc=$?
ok "有未提交的修改時不更新" '[[ $rc -eq 1 && $(head_of .) == "$before" ]] && grep -qx local README.md'
git commit -qam "local"; before=$(head_of .); out=$(./update.sh 2>&1 <<<y); rc=$?
ok "本機有自己的 commit 時不合併" '[[ $rc -eq 1 && $(head_of .) == "$before" ]]'
fresh; git checkout -qb other; ./update.sh >/dev/null 2>&1; rc=$?
ok "不在 main 時停下來" '[[ $rc -eq 1 ]]'
fresh; git remote set-url origin "$T/none"; out=$(./update.sh 2>&1 <<<y); rc=$?
ok "連不到時說明" '[[ $rc -eq 1 ]] && grep -q "連不到 GitHub" <<<"$out"'
fresh; ./update.sh x >/dev/null 2>&1; a=$?; ./check-update.sh x >/dev/null 2>&1; b=$?
ok "不接受參數" '[[ $a -eq 2 && $b -eq 2 ]]'

[[ $fails -eq 0 ]] && echo "全部通過" || { echo "$fails 項失敗"; exit 1; }
