"""下载 CelebA 人脸数据集（约 20 万张 178×218 的对齐人脸）。

官方渠道是 Google Drive，国内基本连不上。这里从 HuggingFace 的国内镜像 hf-mirror.com 下载，
用的是 tpremoli/CelebA-attrs 这个仓库：训练集分成 3 个 parquet 文件，每个约 381MB、5.4 万张。

用法：
    uv run python scripts/download_celeba.py            # 只下第 1 个分片（5.4 万张，足够入门实验）
    uv run python scripts/download_celeba.py --all      # 下载全部 3 个分片（约 1.1GB）

支持断点续传：中途断了重新运行即可，会从已下载的位置继续。
文件保存在 data/celeba/ 下（已在 .gitignore 里）。
"""

import argparse
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://hf-mirror.com/datasets/tpremoli/CelebA-attrs/resolve/main/data"
SHARDS = [f"train-{i:05d}-of-00003.parquet" for i in range(3)]
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "celeba"


def download(url: str, dst: Path, chunk: int = 1 << 20) -> None:
    """带断点续传的下载：如果文件已存在一部分，就用 Range 头从断点处继续。"""
    done = dst.stat().st_size if dst.exists() else 0
    headers = {"User-Agent": "vae-learning/0.1"}
    if done:
        headers["Range"] = f"bytes={done}-"  # 只要剩下的部分
    req = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(req, timeout=60) as resp:
        # 206 = 续传成功；200 = 服务器不支持续传，从头给（那就得重写文件）
        mode = "ab" if resp.status == 206 and done else "wb"
        if mode == "wb":
            done = 0
        total = resp.headers.get("Content-Length")
        total = int(total) + done if total else None
        print(f"  HTTP {resp.status}，总大小 {total / 1e6:.0f} MB" if total else f"  HTTP {resp.status}")

        t0 = time.time()
        got = 0
        with open(dst, mode) as f:
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
                if got % (50 << 20) < chunk:  # 每约 50MB 打印一次进度
                    speed = got / max(time.time() - t0, 1e-6) / 1e6
                    print(f"  {((done + got) / 1e6):6.0f} MB  {speed:5.1f} MB/s", flush=True)
    print(f"  完成 → {dst}（{dst.stat().st_size / 1e6:.0f} MB）")


def main() -> None:
    p = argparse.ArgumentParser(description="下载 CelebA")
    p.add_argument("--all", action="store_true", help="下载全部 3 个分片，而不是只下第 1 个")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in SHARDS if args.all else SHARDS[:1]:
        dst = OUT_DIR / name
        print(f"下载 {name}")
        for attempt in range(5):
            try:
                download(f"{BASE_URL}/{name}", dst)
                break
            except Exception as e:  # 网络抖动就重试，已下载的部分会保留
                print(f"  出错：{e}，第 {attempt + 1} 次重试…")
                time.sleep(3)
        else:
            sys.exit("多次重试仍失败，请稍后再运行（已下载的部分不会丢）")


if __name__ == "__main__":
    main()
