# docs

專案入口說明在根目錄的 [../README.md](../README.md)。這裡放其他文件，依用途分類：

| 分類 | 文件 | 內容 |
|------|------|------|
| `analysis/` 設定審查 | [OCR_SERVICE_READINESS.md](analysis/OCR_SERVICE_READINESS.md) | 目前 Docker 設定能否啟動 PDF OCR 服務：阻斷問題、修正方式 |
| `ops/` 維運程序 | [DRIVER_UPGRADE_CUDA13.md](ops/DRIVER_UPGRADE_CUDA13.md) | GPU 主機 NVIDIA driver 升級到 580（CUDA 13）的升級與回退步驟 |
| `reports/` 執行紀錄 | [verify-env.result.txt](reports/verify-env.result.txt) | `verify-env.sh` 某次的輸出。該主機無外網，結果不能當作驗證依據 |

建置與執行用的檔案（`Dockerfile`、`docker-compose.yml`、`.env.example`、`*.sh`）留在根目錄。
它們是 build context 或被路徑引用，搬走會讓建置失敗。
