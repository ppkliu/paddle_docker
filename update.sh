#!/usr/bin/env bash
# update.sh — 從 GitHub 更新程式碼，只接受直接往前的更新。由擁有者自己執行
# 用法: ./update.sh        # 先列出新的 commit，輸入 y 才更新
#
# 不要登記給 agent：新的程式碼會以擁有者的身分執行。agent 用 ./check-update.sh 查詢就好。
# 有未提交的修改、本機有自己的 commit、或不在 main 時停下來，不合併也不覆蓋。
# 不會 build 或重啟服務。.env、data/、models/ 不在版控，不受影響。
set -euo pipefail

main() {
  cd "$(dirname "$0")"
  [[ $# -eq 0 ]] || { echo "ERROR: 這支腳本不接受參數" >&2; exit 2; }
  ./check-update.sh
  local old new answer
  old=$(git rev-parse HEAD) new=$(git rev-parse FETCH_HEAD)
  [[ "$old" != "$new" ]] || return 0

  if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    git status --short --untracked-files=no >&2
    echo "ERROR: 有未提交的修改，沒有更新" >&2
    exit 1
  fi
  echo "看完整內容：git diff ${old:0:7} ${new:0:7}"
  read -rp "要更新嗎？（y/N）：" answer || answer=''
  [[ "$answer" == [yY] ]] || { echo "沒有更新"; exit 1; }
  git -c core.hooksPath=/dev/null merge --quiet --ff-only "$new"
  echo "已更新：${old:0:7} → ${new:0:7}"
}

# 全部讀進來才執行：更新時這個檔案自己也可能被換掉
main "$@"; exit
