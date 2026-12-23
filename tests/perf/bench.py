#!/usr/bin/env python3
"""量測 OCR 服務的速度、併發表現與記憶體峰值。

對每個併發數送出 --requests 個相同請求，回報延遲、每秒頁數、RAM / VRAM 峰值。
計時前先送一次暖機請求。以下情況視為失敗（結束碼 1）：

  - 任何請求失敗，或同一份檔案每次辨識出的文字不同
  - 測試期間服務改用 CPU（數字不能代表 GPU 效能）
  - 低於 --min-pps 或高於 --max-p95

只用標準函式庫：
  python3 tests/perf/bench.py data/load10.pdf
  python3 tests/perf/bench.py data/load10.pdf -c 1 2 4 -n 12 --json result.json
RAM / VRAM 只有在服務主機上執行時才量得到（用 docker exec 與 nvidia-smi）。
"""

import argparse
import base64
import json
import os
import math
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HEADERS = {"Content-Type": "application/json"}
if os.environ.get("OCR_API_KEY"):  # 服務有設定金鑰時
    HEADERS["Authorization"] = f"Bearer {os.environ['OCR_API_KEY']}"


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


class MemorySampler(threading.Thread):
    """每 0.3 秒取樣一次，記錄峰值（MiB）；量不到時為 None。"""

    def __init__(self, container: str):
        super().__init__(daemon=True)
        self.container, self.done = container, threading.Event()
        self.ram = self.vram = None

    def sample(self) -> None:
        stat = run(["docker", "exec", self.container, "cat", "/sys/fs/cgroup/memory.stat"])
        anon = next((int(x.split()[1]) >> 20 for x in stat.splitlines() if x.startswith("anon ")), 0)
        query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        cards = [int(x) for x in run(query).split() if x.isdigit()]
        self.ram = max(self.ram or 0, anon) or None
        self.vram = max(self.vram or 0, *cards) if cards else self.vram

    def run(self) -> None:
        while not self.done.wait(0.3):
            self.sample()

    def stop(self) -> None:
        self.done.set()
        self.join()


def status(url: str) -> dict:
    with urllib.request.urlopen(f"{url}/status", timeout=10) as resp:
        return json.load(resp)


def call(url: str, body: bytes, timeout: int) -> tuple[float, int, str]:
    req = urllib.request.Request(f"{url}/ocr", body, HEADERS)
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    elapsed = time.perf_counter() - start
    pages = json.loads(raw)["result"]["ocrResults"]
    return elapsed, len(pages), "\f".join("\n".join(p["prunedResult"]["rec_texts"]) for p in pages)


def percentile(values: list[float], q: float) -> float:
    """最近排名法：樣本少時 P95 就是最大值。"""
    return sorted(values)[max(0, math.ceil(len(values) * q) - 1)]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("file", type=Path)
    ap.add_argument("--url", default="http://localhost:8866")
    ap.add_argument("-c", "--concurrency", type=int, nargs="+", default=[1])
    ap.add_argument("-n", "--requests", type=int, default=5, help="每個併發數送幾個請求")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--container", default="paddleocr")
    ap.add_argument("--options", type=json.loads, default={}, metavar="JSON",
                    help='附加的請求參數，例如 \'{"useTextLayer": false}\'')
    ap.add_argument("--min-pps", type=float, default=0, help="每秒頁數下限")
    ap.add_argument("--max-p95", type=float, default=math.inf, help="P95 延遲上限（秒）")
    ap.add_argument("--json", type=Path, help="另存結果，供前後版本比較")
    args = ap.parse_args()

    body = json.dumps({
        "file": base64.b64encode(args.file.read_bytes()).decode(),
        "fileType": 0 if args.file.suffix.lower() == ".pdf" else 1,
        "visualize": False,
        "useCache": False,  # 每次都要真的處理
        **args.options,
    }).encode()
    warmup, pages, reference = call(args.url, body, args.timeout)
    before = status(args.url)
    print(f"{args.file.name}：{pages} 頁，裝置 {before['device']}，暖機 {warmup:.1f} 秒")
    print(f"{'併發':>4}{'請求':>6}{'P50 秒':>9}{'P95 秒':>9}{'頁/秒':>8}{'RAM MiB':>10}{'VRAM MiB':>10}")

    problems, rows = [], []
    for level in args.concurrency:
        sampler = MemorySampler(args.container)
        sampler.start()
        start = time.perf_counter()
        with ThreadPoolExecutor(level) as pool:
            futures = [pool.submit(call, args.url, body, args.timeout) for _ in range(args.requests)]
        wall = time.perf_counter() - start
        sampler.stop()
        times = []
        for future in futures:
            if error := future.exception():
                problems.append(f"併發 {level}：請求失敗：{error}")
                continue
            elapsed, _, text = future.result()
            times.append(elapsed)
            if text != reference:
                problems.append(f"併發 {level}：辨識文字與暖機那次不同")
        if not times:
            continue
        row = {
            "concurrency": level, "requests": len(times), "p50": percentile(times, 0.5),
            "p95": percentile(times, 0.95), "pps": pages * len(times) / wall,
            "ram_mib": sampler.ram, "vram_mib": sampler.vram,
        }
        rows.append(row)
        print(f"{level:>4}{len(times):>6}{row['p50']:>9.2f}{row['p95']:>9.2f}{row['pps']:>8.2f}"
              f"{sampler.ram or '-':>10}{sampler.vram or '-':>10}")
        if row["pps"] < args.min_pps:
            problems.append(f"併發 {level}：{row['pps']:.2f} 頁/秒，低於 {args.min_pps}")
        if row["p95"] > args.max_p95:
            problems.append(f"併發 {level}：P95 {row['p95']:.1f} 秒，高於 {args.max_p95}")

    after = status(args.url)
    if after["fallbackActive"] or after["fallbackCount"] != before["fallbackCount"]:
        problems.append(f"GPU 出錯，曾改用 CPU：{after['lastGpuError']}")
    if args.json:
        result = {"file": args.file.name, "pages": pages, "device": after["device"], "rows": rows}
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for problem in problems:
        print(f"✗ {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
