"""
把【自采数据】整理进测试集，作为一个独立的评测分组。

用法：
  1. 自己拍的真实照片  -> data/self_collected/0_real/
  2. 自己用生图工具做的图 -> data/self_collected/1_fake/
  3. python add_self_collected.py

产出： data/test/SELF/0_real/*.jpg  和  data/test/SELF/1_fake/*.jpg
这个分组会被 extract_features.py 识别为 group="SELF"，
在 run_experiments.py 的"跨生成器泛化"实验里单独出一个准确率。

统一缩放 256x256 / JPEG q=90，和公开数据保持一致，避免分辨率差异干扰结论。
"""
import os
import io
import sys
from PIL import Image, ImageFile

import config as C

ImageFile.LOAD_TRUNCATED_IMAGES = True
SRC = os.path.join(C.DATA_ROOT, "self_collected")
DST = os.path.join(C.DATA_ROOT, "test", "SELF")
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def convert(src_dir, dst_dir, tag):
    if not os.path.isdir(src_dir):
        print(f"[缺少] {src_dir} —— 请把{tag}放进去")
        return 0
    os.makedirs(dst_dir, exist_ok=True)
    files = [f for f in sorted(os.listdir(src_dir)) if f.lower().endswith(EXTS)]
    n = 0
    for f in files:
        try:
            im = Image.open(os.path.join(src_dir, f)).convert("RGB")
            im = im.resize((256, 256), Image.BILINEAR)
            im.save(os.path.join(dst_dir, f"self_{tag}_{n:04d}.jpg"), quality=90)
            n += 1
        except Exception as e:
            print(f"  跳过 {f}: {e}")
    print(f"  {src_dir} -> {dst_dir}: {n} 张")
    return n


def main():
    print("整理自采数据 ...")
    a = convert(os.path.join(SRC, "0_real"), os.path.join(DST, "0_real"), "real")
    b = convert(os.path.join(SRC, "1_fake"), os.path.join(DST, "1_fake"), "fake")
    if a == 0 or b == 0:
        print("\n两类都需要有图片，才能做评测。采样建议：各 30-50 张。")
        print("放好后重新运行本脚本即可（可重复运行，会覆盖同名文件）。")
    else:
        print(f"\n完成：真实 {a} 张 / 生成 {b} 张，共 {a+b} 张。")
        print("下一步：python run_all.py  （会重新抽特征并把这个分组纳入实验）")


if __name__ == "__main__":
    main()
