"""
文字侧 · 权重下载（一次性，不训练）
从 hf-mirror.com 取 Qwen3-Embedding-0.6B（阿里 2025.6，Apache 2.0，免授权）。

运行： python text_download_model.py
"""
import os
import time
import socket
import urllib.request

import config as C

BASE = "https://hf-mirror.com/Qwen/Qwen3-Embedding-0.6B/resolve/main/"
FILES = ["config.json", "config_sentence_transformers.json", "generation_config.json",
         "modules.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
         "merges.txt", "1_Pooling/config.json", "model.safetensors"]


def fetch(f):
    out = os.path.join(C.TEXT_MODEL_DIR, f)
    if os.path.exists(out) and os.path.getsize(out) > 100:
        print(f"  已存在 {f} ({os.path.getsize(out)/1e6:.1f} MB)")
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    socket.setdefaulttimeout(600)
    for attempt in range(4):
        try:
            t = time.time()
            req = urllib.request.Request(BASE + f, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=900) as r, open(out + ".part", "wb") as w:
                total = int(r.headers.get("Content-Length", 0))
                got = 0
                last = 0
                while True:
                    c = r.read(1024 * 1024)
                    if not c:
                        break
                    w.write(c)
                    got += len(c)
                    if got - last > 200 * 1024 * 1024:
                        print(f"    {got/1e6:.0f}/{total/1e6:.0f} MB", flush=True)
                        last = got
            os.replace(out + ".part", out)
            print(f"  OK {f} {got/1e6:.1f} MB  {time.time()-t:.1f}s", flush=True)
            return
        except Exception as e:
            print(f"  重试 {attempt+1}/4: {type(e).__name__} {e}", flush=True)
            time.sleep(2)
    raise RuntimeError("下载失败：" + f)


if __name__ == "__main__":
    print("下载文字侧冻结骨干 Qwen3-Embedding-0.6B ...", flush=True)
    for f in FILES:
        fetch(f)
    print("完成", flush=True)
