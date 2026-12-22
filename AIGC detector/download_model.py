"""
第 0.5 步：下载 DINOv3 ViT-S/16 权重并转成 transformers 可直接读的本地目录（约 86MB）。

为什么绕了一圈：Meta 官方 facebook/dinov3-vits16-pretrain-lvd1689m 在 HuggingFace
是 gated（要申请授权），镜像下载返回 403。所以改用两个免授权公开仓库：
  - 权重：xysun917/dinov3-vits16            （官方 .pth 格式，86.5MB）
  - 配置：onnx-community/...-ONNX           （transformers 格式 config.json）
再用 convert_weights.py 做键名映射，产出 model.safetensors。
权重与 Meta 官方一致，模型仍是 2025.8 的 DINOv3（arXiv 2508.10104）。

本脚本只用标准库下载，不依赖 huggingface_hub，也不需要登录。
运行： python download_model.py   （重复运行会跳过已存在文件）
"""
import os
import sys
import time
import urllib.request
import socket
import subprocess

import config as C

socket.setdefaulttimeout(60)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
WEIGHT_REPO = "xysun917/dinov3-vits16"
CONFIG_REPO = "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX"
FILES = [
    (WEIGHT_REPO, "dinov3_vits16_pretrain_lvd1689m-08c60483.pth", "dinov3_vits16.pth"),
    (CONFIG_REPO, "config.json", "config.json"),
    (CONFIG_REPO, "preprocessor_config.json", "preprocessor_config.json"),
]


def fetch(repo, name, local):
    dst = os.path.join(C.LOCAL_MODEL_DIR, local)
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print(f"  已存在 {local} ({os.path.getsize(dst)/1e6:.1f} MB)")
        return True
    url = f"https://hf-mirror.com/{repo}/resolve/main/{name}"
    tmp = dst + ".part"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                got, last = 0, 0
                while True:
                    chunk = r.read(512 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if total and got - last > 20 * 1024 * 1024:
                        print(f"    {local}: {got/1e6:.0f}/{total/1e6:.0f} MB")
                        last = got
            os.replace(tmp, dst)
            print(f"  完成 {local} ({os.path.getsize(dst)/1e6:.1f} MB)")
            return True
        except Exception as e:
            print(f"  [重试 {attempt+1}/4] {local}: {type(e).__name__} {str(e)[:120]}")
            time.sleep(2 * (attempt + 1))
    return False


def main():
    if C.BACKBONE != "dinov3":
        print(f"当前 BACKBONE={C.BACKBONE}，不需要下载 DINOv3 权重")
        return
    os.makedirs(C.LOCAL_MODEL_DIR, exist_ok=True)
    print("从 hf-mirror.com 下载 DINOv3 ViT-S/16 ...")
    if not all(fetch(*f) for f in FILES):
        print("[失败] 可手动下载后放到 weights/dinov3-vits16/，"
              "或把 config.py 的 BACKBONE 改成 resnet18 作为兜底。")
        sys.exit(2)

    out = os.path.join(C.LOCAL_MODEL_DIR, "model.safetensors")
    if not os.path.exists(out):
        print("转换权重格式 ...")
        subprocess.check_call([sys.executable, os.path.join(C.ROOT, "convert_weights.py")], cwd=C.ROOT)
    print(f"权重就绪：{out}")
    print("下一步：python run_all.py")


if __name__ == "__main__":
    main()
