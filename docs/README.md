# docs

專案入口說明在根目錄的 [../README.md](../README.md)。這裡放其他文件，依用途分類：

| 分類 | 文件 | 內容 |
|------|------|------|
| 根目錄 | [TODOLIST.md](TODOLIST.md) | 待辦清單與目前進度 |
| `usage/` 使用方式 | [API_USAGE.md](usage/API_USAGE.md) | `run.sh` 指令、`/ocr` 請求與回應格式、curl / Python 範例、效能參數、常見錯誤 |
| | [ZH_TESTING.md](usage/ZH_TESTING.md) | 中文測試資料放哪裡、現有測試集、評估指令與目前結果 |
| | [QUALITY_PERF_TESTING.md](usage/QUALITY_PERF_TESTING.md) | 轉檔品質與效能怎麼測、門檻、結果怎麼判讀 |
| `ops/` 維運程序 | [REMOTE_DEPLOY.md](ops/REMOTE_DEPLOY.md) | 遠端 GPU 主機的第一次部署、更新重建、離線搬運、回退、已知陷阱 |
| | [REMOTE_TEST.md](ops/REMOTE_TEST.md) | 部署或更新後怎麼測：驗收、大檔、文字來源、表格、速度 |
| | [DRIVER_UPGRADE_CUDA13.md](ops/DRIVER_UPGRADE_CUDA13.md) | NVIDIA driver 升級到 580（CUDA 13）的步驟與回退 |
| `reports/` 實測紀錄 | [RESOURCE_USAGE.md](reports/RESOURCE_USAGE.md) | 磁碟、RAM、VRAM 用量與處理速度實測，含調校前後 A/B 對照 |
| | [verify-env.result.txt](reports/verify-env.result.txt) | `verify-env.sh` 某次的輸出。該主機無外網，結果不能當作驗證依據 |
| `analysis/` 分析與設計 | [OPTIMIZATION_REPORT.md](analysis/OPTIMIZATION_REPORT.md) | **先看這份**：優化手法、問題根因、GPU/CPU 自動降級設計、後續工作 |
| | [MEMORY_TUNING.md](analysis/MEMORY_TUNING.md) | 記憶體花在哪裡、降低峰值的方法、已實作的回收機制、容量估算 |
| | [CONCURRENCY_DESIGN.md](analysis/CONCURRENCY_DESIGN.md) | 多文件併發處理：頁數與記憶體實測、大檔落地與 429 准入；第 9 節是已實作的 `/jobs` 與實測 |
| | [SEARCHABLE_PDF.md](analysis/SEARCHABLE_PDF.md) | 在掃描檔加上看不見的文字：做法比較、原型結果、要解決的問題（尚未實作） |
| | [VLM_COMPARISON.md](analysis/VLM_COMPARISON.md) | PaddleOCR-VL 與目前模型的品質、速度、風險比較，資料來自網路 |
| | [PERFORMANCE.md](analysis/PERFORMANCE.md) | 各階段耗時、有效的加速方法（GPU 取最大值、FP16）、文字層與 OCR 合併、CPU 模式慢多少、Rust 改寫評估、image 瘦身、閒置卸載模型 |
| | [NATIVE_REWRITE.md](analysis/NATIVE_REWRITE.md) | 用 C++ / Rust 改寫的效益估算、SWOT、決策條件，以及其他改進方向 |
| | [OCR_SERVICE_READINESS.md](analysis/OCR_SERVICE_READINESS.md) | 原始 Docker 設定能否啟動 PDF OCR 服務的審查（已修正，保留為紀錄） |

建置與執行用的檔案（`Dockerfile`、`docker-compose.yml`、`.env.example`、`*.sh`、`server/`、`config/`）不在 docs 裡。
它們是 build context 或被路徑引用，搬走會讓建置失敗。
