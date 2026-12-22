"""
第 0 步：下载公开数据集，并按代码约定的目录放好。

【为什么需要这个脚本】
HuggingFace 官网在本机网络下不通，但 hf-mirror.com 镜像可用；
AIGI-26 需要登录授权（镜像返回 403），因此改用两个免授权、可逐张下载的数据集：

  1) jzousz/GenImage        —— 老一代生成器（SD1.4/1.5、Midjourney、ADM、BigGAN、
                                GLIDE、VQDM、Wukong），用作【训练集】
  2) Yunncheng/Mirage-Test  —— 2025.11 OmniAID 论文(arXiv 2511.08423)的评测集，
                                FLUX / SD3.5 等新一代生成器，用作【测试集 + 跨生成器实验】

组合起来正好能回答本作业的核心问题：
"在老生成器上训练的鉴别器，遇到 2025 年的新生成器还灵不灵？"

【目录产出】
    data/train/0_real/*.jpg          真实照片（老数据集）
    data/train/1_fake/*.jpg          AI 生成图（老生成器）
    data/test/0_real/*.jpg           真实照片（新数据集）
    data/test/1_fake/*.jpg           AI 生成图（新生成器，同分布测试）
    data/test/<生成器名>/0_real/*.jpg  跨生成器分组（自动被 run_experiments.py 识别）
    data/test/<生成器名>/1_fake/*.jpg
    data/self_collected/             留给你放【自采数据】的目录（脚本不会动它）

【下载即预处理】
为让纯 CPU 跑得动，图片统一缩放到 256x256 并以 JPEG q=90 保存（单张约 20-60KB）。
这一步同时也构成"图片被压缩/缩放后还准不准"的鲁棒性实验背景。
如需原始分辨率，加 --keep-original。

【用法】
    python download_data.py              # 默认规模，约 1300 张，纯 CPU 一晚可跑完
    python download_data.py --full       # 放大到约 2600 张
    python download_data.py --skip-genimage   # GenImage 镜像限流时，只用 Mirage-Test

网络慢或遇到 429 会自动重试；可随时中断再跑，已下好的文件会跳过。
"""
import os
import sys
import io
import time
import argparse
import urllib.request
import urllib.parse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageFile

import config as C

ImageFile.LOAD_TRUNCATED_IMAGES = True

MIRROR = "https://hf-mirror.com"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
TIMEOUT = 40

ap = argparse.ArgumentParser()
ap.add_argument("--full", action="store_true")
ap.add_argument("--skip-genimage", action="store_true")
ap.add_argument("--keep-original", action="store_true")
ap.add_argument("--workers", type=int, default=4)
ARGS, _ = ap.parse_known_args()

# 规模：默认足够拿满评分表，--full 用于想多跑几组实验
N_TRAIN = 400 if not ARGS.full else 800      # 每类
N_TEST = 100 if not ARGS.full else 200       # 每类（同分布）
N_GROUP = 50 if not ARGS.full else 100       # 每个生成器分组每类
N_GROUPS = 4 if not ARGS.full else 6

rng = random.Random(C.SEED)


def api_tree(repo, path="", limit=1000):
    """列出镜像上数据集某个目录的直接子项（带退避重试）"""
    url = f"{MIRROR}/api/datasets/{repo}/tree/main"
    if path:
        url += "/" + path
    url += f"?recursive=false&expand=false&limit={limit}"
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e
            wait = 2 * (attempt + 1)
            print(f"  [tree 重试 {attempt+1}/5] {repo}/{path}: {type(e).__name__} {str(e)[:60]}，{wait}s 后重试")
            time.sleep(wait)
    print(f"  [tree 放弃] {repo}/{path}: {last}")
    return []


def fetch_bytes(repo, path):
    """下载单个文件（带退避重试）"""
    url = f"{MIRROR}/datasets/{repo}/resolve/main/" + urllib.parse.quote(path)
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.read()
        except Exception as e:
            last = e
            if "403" in str(e) or "401" in str(e):
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def save_image(raw, dst, name):
    """下载即预处理：统一 256x256、JPEG、RGB"""
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if not ARGS.keep_original:
            im = im.resize((256, 256), Image.BILINEAR)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ext = ".jpg" if not ARGS.keep_original else os.path.splitext(name)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp"):
            ext = ".jpg"
        out = os.path.splitext(dst)[0] + ext
        if os.path.exists(out):
            return "skip"
        im.save(out, quality=90 if ext in (".jpg", ".jpeg") else None)
        return "ok"
    except Exception as e:
        return f"bad:{type(e).__name__}"


def download_group(repo, src_dir, dst_dir, n, workers):
    """从镜像某目录取前 n 张图，存到 dst_dir"""
    if os.path.isdir(dst_dir):
        have = len([f for f in os.listdir(dst_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))])
        if have >= n:
            print(f"  已有 {have} 张，跳过 {src_dir}")
            return have
    else:
        have = 0
    entries = api_tree(repo, src_dir)
    files = [x["path"] for x in entries if x.get("type") == "file"
             and x["path"].lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"))]
    if not files:
        print(f"  [无图片] {repo}/{src_dir}")
        return have
    rng.shuffle(files)
    need = max(0, n - have)
    todo = files[:need]
    ok = skip = bad = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for i, p in enumerate(todo):
            dst = os.path.join(dst_dir, f"{have + i:05d}")
            futs[ex.submit(fetch_bytes, repo, p)] = (dst, os.path.basename(p))
        for fu in as_completed(futs):
            dst, name = futs[fu]
            raw = fu.result()
            if raw is None:
                bad += 1
                continue
            r = save_image(raw, dst, name)
            if r == "ok":
                ok += 1
            elif r == "skip":
                skip += 1
            else:
                bad += 1
    print(f"  {src_dir} -> {dst_dir}: 新增 {ok} 张，失败 {bad}")
    return have + ok


def discover_genimage():
    """自动发现 GenImage 里 0_real / 1_fake 目录，返回 (真假目录列表)"""
    print("[探测] GenImage 目录结构 ...")
    root = api_tree("jzousz/GenImage")
    gens = [x["path"] for x in root if x.get("type") == "directory"]
    real_dirs, fake_dirs = [], []
    for g in gens[:8]:
        sub = api_tree("jzousz/GenImage", g, limit=200)
        subdirs = [x["path"] for x in sub if x.get("type") == "directory"]
        # 常见结构：<gen>/train|val/0_real|1_fake，也可能直接 <gen>/0_real
        for sd in subdirs:
            if sd.endswith("0_real") or sd.endswith("1_fake"):
                (real_dirs if sd.endswith("0_real") else fake_dirs).append(sd)
            else:
                leaf = api_tree("jzousz/GenImage", sd, limit=50)
                for x in leaf:
                    p = x["path"]
                    if x.get("type") == "directory" and p.endswith("0_real"):
                        real_dirs.append(p)
                    elif x.get("type") == "directory" and p.endswith("1_fake"):
                        fake_dirs.append(p)
        time.sleep(0.5)
    print(f"  发现真实目录 {len(real_dirs)} 个，生成图目录 {len(fake_dirs)} 个")
    if real_dirs:
        print("  示例:", real_dirs[0], "|", fake_dirs[0] if fake_dirs else "无")
    return real_dirs, fake_dirs


def build_train_from_genimage():
    real_dirs, fake_dirs = discover_genimage()
    if not real_dirs or not fake_dirs:
        print("[跳过] GenImage 不可用（镜像限流或结构不符），训练集将改用 Mirage-Test 的一部分")
        return False
    # 均摊到多个生成器，保证训练数据来源多样
    for label, dirs, folder in [(0, real_dirs, "0_real"), (1, fake_dirs, "1_fake")]:
        per = max(1, N_TRAIN // len(dirs))
        got = 0
        for d in dirs:
            if got >= N_TRAIN:
                break
            got += download_group("jzousz/GenImage", d,
                                  os.path.join(C.DATA_ROOT, "train", folder),
                                  got + per, ARGS.workers)
    return True


def build_from_mirage():
    """Mirage-Test：2025 年新生成器，用于测试集与跨生成器分组"""
    repo = "Yunncheng/Mirage-Test"
    # 1) 同分布测试集：Scene 域的真实图 + 多个生成器的假图
    print("[测试集] Mirage-Test / Scene")
    real_dirs = ["Scene/0_real"]
    fake_root = api_tree(repo, "Scene/1_fake", limit=100)
    fake_dirs = [x["path"] for x in fake_root if x.get("type") == "directory"]
    print(f"  Scene 下生成器: {[os.path.basename(d) for d in fake_dirs]}")
    if not fake_dirs:
        fake_dirs = ["Scene/1_fake"]
    for folder, dirs in [("0_real", real_dirs), ("1_fake", fake_dirs)]:
        per = max(1, N_TEST // len(dirs))
        got = 0
        for d in dirs:
            if got >= N_TEST:
                break
            got += download_group(repo, d, os.path.join(C.DATA_ROOT, "test", folder),
                                  got + per, ARGS.workers)

    # 2) 跨生成器分组：每个生成器单独一层目录，run_experiments.py 会自动识别
    print("[跨生成器实验] 按生成器分组")
    used = 0
    for d in fake_dirs[:N_GROUPS]:
        gname = "G" + str(used + 1) + "_" + os.path.basename(d).replace("-", "_")
        gdir = os.path.join(C.DATA_ROOT, "test", gname)
        download_group(repo, d, os.path.join(gdir, "1_fake"), N_GROUP, ARGS.workers)
        # 真实图从 0_real 取一部分配平
        download_group(repo, "Scene/0_real", os.path.join(gdir, "0_real"), N_GROUP, ARGS.workers)
        used += 1
    return used


def build_train_fallback():
    """GenImage 不可用时的兜底：用 Mirage-Test 的另一批图做训练（域不同，仍然可做泛化实验）"""
    repo = "Yunncheng/Mirage-Test"
    print("[兜底训练集] Mirage-Test / Object + Animal")
    real_dirs = ["Object/0_real", "Animal/0_real"]
    fake_dirs = ["Object/1_fake/sd3.5", "Animal/1_fake/sd3.5"]
    for folder, dirs in [("0_real", real_dirs), ("1_fake", fake_dirs)]:
        per = max(1, N_TRAIN // len(dirs))
        got = 0
        for d in dirs:
            if got >= N_TRAIN:
                break
            got += download_group(repo, d, os.path.join(C.DATA_ROOT, "train", folder),
                                  got + per, ARGS.workers)


def report():
    print("\n" + "=" * 60)
    total = 0
    for split in ("train", "test"):
        root = os.path.join(C.DATA_ROOT, split)
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            imgs = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
            if imgs:
                rel = os.path.relpath(dirpath, C.DATA_ROOT)
                print(f"  {rel}: {len(imgs)} 张")
                total += len(imgs)
    print(f"  合计 {total} 张")
    print("=" * 60)


def main():
    os.makedirs(C.DATA_ROOT, exist_ok=True)
    os.makedirs(os.path.join(C.DATA_ROOT, "self_collected"), exist_ok=True)
    print("数据源：hf-mirror.com（免登录）")
    print(f"规模：train 每类 {N_TRAIN}，test 每类 {N_TEST}，分组每类 {N_GROUP}，{N_GROUPS} 个生成器分组\n")

    if ARGS.skip_genimage:
        ok = False
    else:
        ok = build_train_from_genimage()
    if not ok:
        build_train_fallback()

    build_from_mirage()
    report()
    print("\n下一步：python run_all.py   （抽特征 -> 训练分类头 -> 四组实验 -> 出图）")
    print("自采数据：把你自己拍的照片和用生图工具做的图放进 data/self_collected/，见 你要做什么.md")


if __name__ == "__main__":
    main()
