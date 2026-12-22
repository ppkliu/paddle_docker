# 升級 NVIDIA Driver 以支援 CUDA 13

> 目標：driver 5xx（CUDA 12.x）→ 580.x（CUDA 13.0）
> 適用：NVIDIA data center GPU，Linux server
> 日期：2026-12-17

## ⚠️ 升級前必讀

| 事項 | 說明 |
|------|------|
| **需要 root** | 無 root 權限請找 server admin 執行 |
| **需要重開機** | 重開機期間整台機器所有 GPU 工作全停 |
| **共用主機** | 升級前用 `nvidia-smi` 確認負載，必須先停掉所有 GPU 任務並協調其他使用者 |
| **PaddlePaddle** | 2026-12 官方索引已有 cu129 / cu130 wheel（Paddle 3.3.x / 3.4.0）。升級後可改用 CUDA 13，也可維持 cu126（driver 向後相容） |
| **Container Toolkit** | 通常不需更動，升級後用測試容器驗證即可 |

## 步驟

### 1. 升級前檢查與備份

```bash
# 記錄目前狀態（升級後對照）
nvidia-smi > /root/driver-before-$(date +%Y%m%d).txt
cat /proc/driver/nvidia/version
cat /etc/os-release          # 確認 OS 版本（選對應的 driver 下載）
uname -r                     # kernel 版本（.run 安裝需 kernel headers 對應）

# 確認沒有 GPU 工作
nvidia-smi                   # GPU-Util 應為 0%，Processes 應為空
docker ps                    # 確認沒有 GPU 容器在跑
```

### 2. 停止所有 GPU 工作

```bash
# 停掉本專案容器
cd <部署目錄>/paddle_docker && ./run.sh stop

# 停掉其他 GPU 容器 / 工作（依實際環境）
docker ps --format '{{.Names}}' | xargs -r docker stop

# 停 nvidia 相關服務
sudo systemctl stop nvidia-persistenced 2>/dev/null
sudo systemctl stop nvidia-fabricmanager 2>/dev/null   # 若有
```

### 3. 下載 data center driver（580.xx）

到 [NVIDIA Driver 下載頁](https://www.nvidia.com/Download/index.aspx) 選：
- Type: **Data Center Driver**（不是 Desktop）
- OS: Linux x86_64
- 版本: 580.xx（CUDA 13.0 對應分支）

或直接（版本號以官網實際為準）：
```bash
cd /root
wget https://us.download.nvidia.com/XFree86/Linux-x86_64/580.xx/NVIDIA-Linux-x86_64-580.xx.run
```

### 4. 安裝（.run 方式，server 標準做法）

```bash
# 安裝 kernel headers（.run 編譯 kernel module 需要）
# Ubuntu/Debian:
sudo apt-get update && sudo apt-get install -y linux-headers-$(uname -r)
# RHEL/Rocky:
# sudo dnf install -y kernel-devel-$(uname -r)

# 卸載舊 nvidia module（若失敗就重開機後再裝）
sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia 2>/dev/null

# 安裝
sudo sh NVIDIA-Linux-x86_64-580.xx.run --dkms
# --dkms: kernel 更新時自動重編 module
# 若出現 nouveau 衝突，先 blacklist:
# echo "blacklist nouveau" | sudo tee /etc/modprobe.d/blacklist-nouveau.conf
```

> 替代方案（apt 套件）：`sudo apt-get install -y nvidia-driver-580`
> 但 data center GPU 建議用 .run，版本控制較明確。

### 5. 重開機並驗證

```bash
sudo reboot

# 重開機後
nvidia-smi
# 預期: Driver Version: 580.xx   CUDA Version: 13.x

# 驗證容器 GPU 可用（NVIDIA Container Toolkit 不需更動）
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
# 升級後也可測 CUDA 13 base image:
docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
```

### 6. 恢復工作負載

```bash
cd <部署目錄>/paddle_docker
./run.sh start
./run.sh status
```

## 升級後：PaddleOCR 要不要改用 CUDA 13？

**非必要。** cu126 在新 driver 上照常運作（driver 向後相容）。要改用時：

```bash
# 1. 確認 cu130 wheel 有哪些版本
bash verify-env.sh    # 看 cu130 段的版本號

# 2. 改 .env（CUDA_VERSION 必須寫完整三段）:
#     CUDA_VERSION=13.0.2
#     PADDLE_CU_INDEX=cu130
#     PADDLE_VERSION=<cu130 段列出的版本，如 3.4.0>
#    然後 ./build.sh && ./run.sh restart && ./run.sh test
```

## 回退（若升級失敗）

```bash
# 卸載 580 driver
sudo sh NVIDIA-Linux-x86_64-580.xx.run --uninstall

# 重裝原本版本（保留升級前下載的 .run 檔；版本見步驟 1 的備份紀錄）
sudo sh NVIDIA-Linux-x86_64-<原版本>.run --dkms
sudo reboot
nvidia-smi   # 確認回到原本的 driver / CUDA 版本
```
