#!/usr/bin/env bash
# check-update.sh — 只查 GitHub 有沒有新的 commit，不更動任何程式檔案
# 用法: ./check-update.sh
#
# 可以登記給 agent 使用。真正更新用 ./update.sh，由擁有者看過內容後自己執行，不要登記。
set -euo pipefail

main() {
  cd "$(dirname "$0")"
  [[ $# -eq 0 ]] || { echo "ERROR: 這支腳本不接受參數" >&2; exit 2; }

  # 沒有人能輸入帳號密碼，要立刻失敗而不是一直等
  export GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="ssh -o BatchMode=yes"
  [[ "$(git symbolic-ref --short -q HEAD)" == main ]] || { echo "ERROR: 目前不在 main" >&2; exit 1; }
  timeout 120 git -c core.hooksPath=/dev/null fetch --quiet origin main ||
    { echo "ERROR: 連不到 GitHub，或這個帳號沒有讀取權限" >&2; exit 1; }
  local old new changed
  old=$(git rev-parse HEAD) new=$(git rev-parse FETCH_HEAD)
  if [[ "$old" == "$new" ]]; then
    echo "已經是最新：$(git log -1 --format='%h %s')"
    return
  fi
  git merge-base --is-ancestor "$old" "$new" ||
    { echo "ERROR: 本機的 commit 和 GitHub 不同，請由擁有者處理" >&2; exit 1; }

  echo "目前 ${old:0:7}，GitHub 是 ${new:0:7}。新的 commit："
  git --no-pager log --format='  %h %an %s' "$old..$new"
  echo "變更的檔案："
  git --no-pager diff --stat "$old" "$new"
  changed=$(git diff --name-only "$old" "$new")
  if grep -qE '^(Dockerfile|\.dockerignore|select-gpu\.sh|server/)' <<<"$changed"; then
    echo "映像的內容有變更：更新後要 ./build.sh，再 ./run.sh restart 才會生效"
  elif grep -qE '^(docker-compose.*\.yml|\.env\.example|config/)' <<<"$changed"; then
    echo "啟動設定有變更：更新後要 ./run.sh restart 才會生效"
  fi
}

main "$@"; exit
