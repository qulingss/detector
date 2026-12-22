"""
导入【现成打包数据集】Tiny-GenImage（GenImage 的官方精简版，35k 张）。

这是真正意义上的"现成数据集"：一个 parquet 文件里就带好了图片、真假标签
和生成器名称，不用自己逐张抓图、不用自己打标签。

  Tiny-GenImage: https://huggingface.co/datasets/TheKernel01/Tiny-GenImage
  许可 cc-by-nc-sa-4.0（非商业研究/教学用途可用）
  28,000 训练 + 7,000 验证，9 类生成器：
    Real, ADM, BigGAN, GLIDE, Midjourney, SD14, SD15, VQDM, Wukong

用法：
  1) 先跑 download_packed.py（或手动把 parquet 放到 weights/packed/）
  2) python import_packed_dataset.py            # 导出到 data/packed/，不动现有数据
  3) python import_packed_dataset.py --switch   # 把 data/train 换成这个数据集（自动备份原有）

--switch 之后，训练用 2023 代老生成器、测试用 2025 年 Mirage-Test 新生成器，
正好构成"跨代泛化"实验，讲演时比同代数据更有说服力。换回来只需把
data/train_mirage_backup 改回 data/train。

图片统一缩放 256x256 / JPEG q=90，和其他数据保持一致。
"""
import os
import io
import sys
import shutil
import argparse
import numpy as np
from PIL import Image, ImageFile

import config as C

ImageFile.LOAD_TRUNCATED_IMAGES = True
PQ = os.path.join(C.ROOT, "weights", "packed", "tiny_genimage_00.parquet")
OUT = os.path.join(C.DATA_ROOT, "packed")
N_PER_CLASS = 800          # 每类最多导出多少张（CPU 友好）
EXTS = (".jpg", ".jpeg", ".png", ".webp")
ap = argparse.ArgumentParser()
ap.add_argument("--switch", action="store_true")
ARGS, _ = ap.parse_known_args()


def read_image(cell):
    """HF image 特征在 parquet 里通常是 dict{'bytes':..., 'path':...}"""
    if isinstance(cell, dict):
        b = cell.get("bytes")
        if b is None:
            return None
        return Image.open(io.BytesIO(b)).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    return None


def main():
    if not os.path.exists(PQ):
        print(f"[缺少] {PQ}")
        print("请先运行： python download_packed.py")
        return
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("[缺少] pyarrow，请运行： pip install pyarrow")
        return

    tab = pq.read_table(PQ)
    print(f"读到 {tab.num_rows} 行，字段：{tab.column_names}")
    cols = tab.to_pydict()
    labels = cols["label"]
    gens = cols.get("generator")
    imgs = cols["image"]

    counts = {0: 0, 1: 0}
    gen_seen = {}
    for i, lab in enumerate(labels):
        lab = int(lab)
        if counts[lab] >= N_PER_CLASS:
            continue
        try:
            im = read_image(imgs[i])
            if im is None:
                continue
            im = im.resize((256, 256), Image.BILINEAR)
        except Exception:
            continue
        folder = "0_real" if lab == 0 else "1_fake"
        d = os.path.join(OUT, folder)
        os.makedirs(d, exist_ok=True)
        g = "unknown"
        if gens is not None and i < len(gens):
            g = str(gens[i])
        gen_seen[g] = gen_seen.get(g, 0) + 1
        im.save(os.path.join(d, f"packed_{counts[lab]:05d}.jpg"), quality=90)
        counts[lab] += 1
    print(f"导出到 {OUT}: 真实 {counts[0]} 张 / 生成 {counts[1]} 张")
    print("生成器分布（原始编号/名称）:", gen_seen)

    if ARGS.switch:
        train = os.path.join(C.DATA_ROOT, "train")
        backup = os.path.join(C.DATA_ROOT, "train_mirage_backup")
        if os.path.isdir(train):
            if os.path.isdir(backup):
                shutil.rmtree(backup)
            shutil.move(train, backup)
            print(f"已备份原训练集到 {backup}")
        shutil.copytree(OUT, train)
        print(f"已把 {OUT} 切换为 data/train")
        print("下一步： python run_all.py  （重新抽特征并训练）")
    else:
        print("\n这只是可选数据集，没有改动现有 data/train。")
        print("想用它当训练集： python import_packed_dataset.py --switch")


if __name__ == "__main__":
    main()
