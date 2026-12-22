"""
下载【现成打包数据集】Tiny-GenImage 的分片（每个约 456MB / 2000 张带标签图片）。
默认下 2 个分片（N_SHARDS=2），供扩容后每类 1600 张训练图使用。

比逐张抓图快得多：单个文件走 hf-mirror.com，约 20-60 秒。
之后运行 python import_packed_dataset.py 把它导成图片目录。

可改 SHARD 换其他分片（0-13），或直接改 N_SHARDS 多下几个。
"""
import os
import time
import urllib.request
import socket

import config as C

socket.setdefaulttimeout(120)
SHARD = 0
N_SHARDS = 2   # 扩容：下 2 个分片，供 import_packed_dataset.py 导出每类 1600 张
REPO = "TheKernel01/Tiny-GenImage"
DEST = os.path.join(C.ROOT, "weights", "packed")


def main():
    os.makedirs(DEST, exist_ok=True)
    for k in range(SHARD, SHARD + N_SHARDS):
        name = f"train-{k:05d}-of-00014.parquet"
        dst = os.path.join(DEST, f"tiny_genimage_{k:02d}.parquet")
        if os.path.exists(dst) and os.path.getsize(dst) > 1e6:
            print(f"已存在 {dst}")
            continue
        url = f"https://hf-mirror.com/datasets/{REPO}/resolve/main/data/{name}"
        print(f"下载 {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=600) as r, open(dst + ".part", "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            got, last = 0, 0
            while True:
                c = r.read(1024 * 1024)
                if not c:
                    break
                f.write(c)
                got += len(c)
                if got - last > 100 * 1024 * 1024:
                    print(f"  {got/1e6:.0f}/{total/1e6:.0f} MB")
                    last = got
        os.replace(dst + ".part", dst)
        print(f"完成 {dst} ({got/1e6:.0f} MB, {time.time()-t:.0f}s)")
    print("下一步： python import_packed_dataset.py")


if __name__ == "__main__":
    main()
