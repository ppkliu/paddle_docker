#!/usr/bin/env bash
# sync-env.sh — 檢查 .env，把 .env.example 有而 .env 沒有的參數補上預設值
# 用法:
#   ./sync-env.sh                      # 檢查並補上
#   ./sync-env.sh -n                   # 只檢查，不寫入；有缺少的參數或舊值時結束碼是 1
#   ./sync-env.sh --set OCR_LAYOUT=1   # 修改已經存在的值（可重複）
#   ./sync-env.sh --quiet              # 沒事就不輸出（run.sh start / restart 會自動執行）
#
# 已經存在的值不會自動更動，只會提醒：分不出是舊版留下的，還是刻意設定的。
# 寫入前備份成 .env.bak-<時間>。改完要 ./run.sh restart 才會生效。
set -euo pipefail
cd "$(dirname "$0")"

ENV_FILE=.env
EXAMPLE=.env.example
DRY=0 QUIET=0
SETS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--dry-run) DRY=1 ;;
    --quiet) QUIET=1 ;;
    --set) [[ $# -ge 2 ]] || { echo "ERROR: --set 後面要接 參數=值" >&2; exit 2; }; SETS+=("$2"); shift ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "ERROR: 不認得的參數 $1（用 --help 看用法）" >&2; exit 2 ;;
  esac
  shift
done

[[ -f "$EXAMPLE" ]] || { echo "ERROR: 找不到 $EXAMPLE" >&2; exit 2; }
if [[ ! -f "$ENV_FILE" ]]; then
  [[ $QUIET -eq 1 ]] && exit 0   # 沒有 .env 時全部用 docker-compose.yml 的預設值
  echo "沒有 .env，目前全部使用預設值。要自訂時：cp .env.example .env"
  [[ ${#SETS[@]} -eq 0 ]] && exit 0 || exit 2
fi

# 註解掉的參數（# KEY=）不算；同一個參數寫兩次時，後面的有效
keys_of() { sed -nE 's/^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=.*/\2/p' "$1" | sort -u; }
value_of() { sed -nE "s/^[[:space:]]*(export[[:space:]]+)?$2=(.*)/\2/p" "$1" | tail -1 | sed -E 's/\r$//; s/[[:space:]]+#.*$//; s/[[:space:]]+$//; s/^"(.*)"$/\1/; s/^'\''(.*)'\''$/\1/'; }
has() { keys_of "$1" | grep -qx "$2"; }

BACKUP=""
backup() {
  [[ -z "$BACKUP" ]] || return 0
  BACKUP=".env.bak-$(date +%Y%m%d-%H%M%S)"
  cp -pL "$ENV_FILE" "$BACKUP"
}

# ── 修改指定的值 ──
for item in "${SETS[@]}"; do
  key="${item%%=*}" value="${item#*=}"
  if [[ "$item" != *=* ]] || ! has "$EXAMPLE" "$key"; then
    echo "ERROR: --set 要寫成 參數=值，而且參數要在 $EXAMPLE 裡：$item" >&2; exit 2
  fi
  # .env 會被 run.sh 以 shell 讀取，特殊字元請自己編輯並加上引號
  [[ "$value" =~ ^[A-Za-z0-9_./:@%+,-]*$ ]] || { echo "ERROR: $key 的值含有特殊字元，請直接編輯 .env" >&2; exit 2; }
done
for item in "${SETS[@]}"; do
  key="${item%%=*}" value="${item#*=}"
  has "$ENV_FILE" "$key" && [[ "$(value_of "$ENV_FILE" "$key")" == "$value" ]] && continue
  if [[ $DRY -eq 1 ]]; then echo "會設定 $key"; continue; fi
  backup
  if has "$ENV_FILE" "$key"; then
    changed=$(sed -E "s|^([[:space:]]*(export[[:space:]]+)?$key=).*|\1$value|" "$ENV_FILE")
    printf '%s\n' "$changed" > "$ENV_FILE"   # 寫回原檔，保留權限與 symlink
  else
    [[ -z "$(tail -c1 "$ENV_FILE")" ]] || echo >> "$ENV_FILE"
    printf '%s=%s\n' "$key" "$value" >> "$ENV_FILE"
  fi
  echo "已設定 $key"
done

# ── 補上缺少的參數 ──
mapfile -t missing < <(comm -23 <(keys_of "$EXAMPLE") <(keys_of "$ENV_FILE"))
if [[ ${#missing[@]} -gt 0 ]]; then
  [[ $DRY -eq 1 ]] && echo ".env 缺少 ${#missing[@]} 個參數：" || echo ".env 缺少 ${#missing[@]} 個參數，已補上預設值："
  add=""
  for key in "${missing[@]}"; do
    line=$(grep -m1 -E "^$key=" "$EXAMPLE")
    echo "  $line"
    add+="$line"$'\n'
  done
  if [[ $DRY -eq 0 ]]; then
    backup
    [[ -z "$(tail -c1 "$ENV_FILE")" ]] || echo >> "$ENV_FILE"   # 最後一行沒有換行時，不能接在後面
    printf '\n# sync-env.sh 於 %s 補上的預設值，說明見 .env.example\n%s' "$(date +%F)" "$add" >> "$ENV_FILE"
  fi
fi

# ── 提醒舊值 ──
stale=0
if [[ "$(value_of "$ENV_FILE" OCR_LAYOUT)" == 0 ]]; then
  stale=1
  echo "⚠️  OCR_LAYOUT=0：不會輸出表格、標題與圖片，Wiki 匯入也不會出現「用 OCR 轉換」。"
  echo "    這是舊版的預設值，現在預設是 1。要開啟：./sync-env.sh --set OCR_LAYOUT=1"
elif [[ "$(value_of "$ENV_FILE" INSTALL_LAYOUT)" == 0 && "$(value_of "$ENV_FILE" OCR_LAYOUT)" == 1 ]]; then
  stale=1
  echo "⚠️  INSTALL_LAYOUT=0 但 OCR_LAYOUT=1：映像若沒有安裝版面辨識套件，服務會無法啟動。"
fi

if [[ $QUIET -eq 0 ]]; then
  first=1
  for key in $(comm -12 <(keys_of "$EXAMPLE") <(keys_of "$ENV_FILE")); do
    now=$(value_of "$ENV_FILE" "$key") std=$(value_of "$EXAMPLE" "$key")
    [[ "$now" == "$std" ]] && continue
    [[ $first -eq 1 ]] && { echo "和預設值不同的參數（不會更動）："; first=0; }
    case "$key" in
      *KEY|*WEBHOOK) echo "  $key：已自訂，內容不顯示" ;;
      *) echo "  $key=$now（預設 ${std:-空白}）" ;;
    esac
  done
  [[ ${#missing[@]} -eq 0 ]] && echo "✓ 沒有缺少的參數"
fi
if [[ -n "$BACKUP" ]]; then
  echo "原本的 .env 備份在 $BACKUP"
  [[ $QUIET -eq 1 ]] || echo "執行 ./run.sh restart 後生效"
fi
if [[ $DRY -eq 1 && ( ${#missing[@]} -gt 0 || $stale -eq 1 ) ]]; then exit 1; fi
