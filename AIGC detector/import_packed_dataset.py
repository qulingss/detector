"""
导入【现成打包数据集】Tiny-GenImage（GenImage 的官方精简版，35k 张）。

这是真正意义上的"现成数据集"：一个 parquet 文件里就带好了图片、真假标签
和生成器名称，不用自己逐张抓图、不用自己打标签。

  Tiny-GenImage: https://huggingface.co/datasets/TheKernel01/Tiny-GenImage
  许可 cc-by-nc-sa-4.0（非商业研究/教学用途可用）
  28,000 训练 + 7,000 验证，9 类生成器：
    Real, ADM, BigGAN, GLIDE, Midjourney, SD14, SD15, VQDM, Wukong

用法：
  1) 先跑 download_packed.py（或手动把多个 parquet 放到 weights/packed/，
     脚本会按文件名顺序遍历所有 tiny_genimage_*.parquet，凑够每类 1600 张）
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
import glob
import shutil
import argparse
import numpy as np
from PIL import Image, ImageFile

import config as C

ImageFile.LOAD_TRUNCATED_IMAGES = True
PACKED_DIR = os.path.join(C.ROOT, "weights", "packed")
PQS = sorted(glob.glob(os.path.join(PACKED_DIR, "tiny_genimage_*.parquet")))
OUT = os.path.join(C.DATA_ROOT, "packed")
N_PER_CLASS = 1600         # 每类最多导出多少张（扩容，需 2 个分片）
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
    if not PQS:
        print(f"[缺少] {PACKED_DIR} 下没有 tiny_genimage_*.parquet")
        print("请先运行： python download_packed.py")
        return
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("[缺少] pyarrow，请运行： pip install pyarrow")
        return

    # 不删除旧文件：文件名按 counts 递增，旧的 00000-00799 会被逐个覆盖，
    # 新的 00800-01599 自然追加，最终目录恰好每类 N_PER_CLASS 张。
    for folder in ("0_real", "1_fake"):
        os.makedirs(os.path.join(OUT, folder), exist_ok=True)

    counts = {0: 0, 1: 0}
    gen_seen = {}
    for path in PQS:
        if all(counts[l] >= N_PER_CLASS for l in (0, 1)):
            break
        tab = pq.read_table(path)
        print(f"读到 {os.path.basename(path)}: {tab.num_rows} 行，"
              f"字段：{tab.column_names}")
        cols = tab.to_pydict()
        labels = cols["label"]
        gens = cols.get("generator")
        imgs = cols["image"]
        for i, lab in enumerate(labels):
            lab = int(lab)
            if lab not in (0, 1) or counts[lab] >= N_PER_CLASS:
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
            g = "unknown"
            if gens is not None and i < len(gens):
                g = str(gens[i])
            gen_seen[g] = gen_seen.get(g, 0) + 1
            im.save(os.path.join(d, f"packed_{counts[lab]:05d}.jpg"), quality=90)
            counts[lab] += 1
        print(f"  累计：真实 {counts[0]} / 生成 {counts[1]}")
    print(f"导出到 {OUT}: 真实 {counts[0]} 张 / 生成 {counts[1]} 张")
    print("生成器分布（原始编号/名称）:", gen_seen)

    if ARGS.switch:
        train = os.path.join(C.DATA_ROOT, "train")
        backup = os.path.join(C.DATA_ROOT, "train_mirage_backup")
        if not os.path.isdir(backup) and os.path.isdir(train):
            shutil.copytree(train, backup)
            print(f"已备份原训练集到 {backup}")
        else:
            print(f"已有备份 {backup}，本次只同步 data/train")
        shutil.copytree(OUT, train, dirs_exist_ok=True)
        print(f"已把 {OUT} 同步到 data/train（每类 {N_PER_CLASS} 张）")
        print("下一步： python run_all.py  （重新抽特征并训练）")
    else:
        print("\n这只是可选数据集，没有改动现有 data/train。")
        print("想用它当训练集： python import_packed_dataset.py --switch")


if __name__ == "__main__":
    main()
