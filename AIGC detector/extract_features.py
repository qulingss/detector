"""
第 1 步：把图片变成特征向量（这一步不训练，只是"翻译"图片）

目录约定（放你下载的数据集）：
    data/train/0_real/*.jpg      真实照片
    data/train/1_fake/*.jpg      AI 生成图
    data/test/0_real/*.jpg
    data/test/1_fake/*.jpg

想做"跨生成器泛化"实验就多一层目录，目录名当生成器名字：
    data/test/FLUX2/0_real/*.jpg
    data/test/FLUX2/1_fake/*.jpg
    data/test/QwenImage3/0_real/*.jpg
    ...

运行： python extract_features.py
若没准备数据，加 --demo 会造一批占位图，只用来验证代码能跑通，
讲演和报告里必须用真实数据集，别拿 demo 结果交作业。
"""
import os
import sys
import argparse
import numpy as np
from PIL import Image
import torch

import config as C

DEMO = "--demo" in sys.argv
if DEMO:
    sys.argv.remove("--demo")


def make_demo_images():
    """生成占位图：真实类=随机自然纹理，生成类=平滑规则条纹，仅供跑通流程"""
    rng = np.random.default_rng(0)
    for split, n in [("train", 120), ("test", 60)]:
        for label, folder in [(0, "0_real"), (1, "1_fake")]:
            d = os.path.join(C.DATA_ROOT, split, folder)
            os.makedirs(d, exist_ok=True)
            for i in range(n):
                if label == 0:
                    a = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
                    a = np.repeat(np.repeat(a, 2, 0), 2, 1)
                else:
                    x = np.linspace(0, 255, 128, dtype=np.uint8)
                    a = np.stack([np.tile(x, (128, 1)),
                                  np.tile(x[::-1], (128, 1)),
                                  np.full((128, 128), 128, np.uint8)], -1)
                Image.fromarray(a).save(os.path.join(d, f"{i:04d}.jpg"), quality=90)


def label_of(path):
    p = path.replace("\\", "/").lower()
    if "0_real" in p:
        return 0
    if "1_fake" in p:
        return 1
    return None


def collect(split):
    """返回 (图片路径, 标签, 生成器分组)"""
    root = os.path.join(C.DATA_ROOT, split)
    items = []
    if not os.path.isdir(root):
        return items
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                full = os.path.join(dirpath, fn)
                lab = label_of(full)
                if lab is None:
                    continue
                rel = os.path.relpath(full, root).replace("\\", "/").split("/")
                # 去掉文件名和标签目录后，剩下的就是生成器名
                parts = rel[:-2]
                group = parts[0] if parts else "mixed"
                items.append((full, lab, group))
    # 每类限量，保持正负均衡
    rng = np.random.default_rng(C.SEED)
    out = []
    for lab in (0, 1):
        sub = [x for x in items if x[1] == lab]
        rng.shuffle(sub)
        out += sub[:C.MAX_PER_CLASS]
    return out


def build_backbone():
    """加载冻结的主干网络，返回 (提特征函数, 特征维度, 是否有多层特征)"""
    if C.BACKBONE == "dinov3":
        from transformers import AutoImageProcessor, AutoModel
        src = C.LOCAL_MODEL_DIR if os.path.isdir(C.LOCAL_MODEL_DIR) else C.HF_MODEL
        print(f"加载 DINOv3: {src}")
        proc = AutoImageProcessor.from_pretrained(src)
        model = AutoModel.from_pretrained(src, output_hidden_states=True).to(C.DEVICE).eval()

        def fn(img):
            inputs = proc(images=img, return_tensors="pt").to(C.DEVICE)
            with torch.no_grad():
                out = model(**inputs)
            hs = out.hidden_states                 # 各层 [B, N, D]
            cls_last = hs[-1][:, 0].float().cpu().numpy()[0]
            idx = np.linspace(1, len(hs) - 1, 4).astype(int)
            cls_multi = np.concatenate([hs[i][:, 0].float().cpu().numpy()[0] for i in idx])
            return cls_last, cls_multi

        return fn
    else:
        from torchvision import models, transforms
        print("加载 ResNet18（兜底/对比基线）")
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        feat = {}
        for name in ["layer1", "layer2", "layer3", "layer4"]:
            getattr(m, name).register_forward_hook(
                lambda mod, inp, out, k=name: feat.setdefault(k, out))
        m = m.to(C.DEVICE).eval()
        prep = transforms.Compose([
            transforms.Resize((C.IMAGE_SIZE, C.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        def fn(img):
            x = prep(img).unsqueeze(0).to(C.DEVICE)
            with torch.no_grad():
                m(x)
            gaps = [torch.nn.functional.adaptive_avg_pool2d(feat[k], 1).flatten()
                    .float().cpu().numpy() for k in ["layer1", "layer2", "layer3", "layer4"]]
            feat.clear()
            return gaps[-1], np.concatenate(gaps)

        return fn


def main():
    if DEMO:
        make_demo_images()
        print("[demo] 已生成占位图，仅用于验证流程")
    torch.manual_seed(C.SEED)
    fn = build_backbone()
    for split in ("train", "test"):
        items = collect(split)
        if not items:
            print(f"[跳过] {split} 没有图片，请按目录约定放数据")
            continue
        X_cls, X_multi, y, groups, paths = [], [], [], [], []
        for i, (p, lab, g) in enumerate(items):
            try:
                img = Image.open(p).convert("RGB").resize((C.IMAGE_SIZE, C.IMAGE_SIZE))
                a, b = fn(img)
            except Exception as e:
                print(f"  跳过 {p}: {e}")
                continue
            X_cls.append(a); X_multi.append(b); y.append(lab); groups.append(g); paths.append(p)
            if (i + 1) % 100 == 0:
                print(f"  {split}: {i+1}/{len(items)}")
        out = os.path.join(C.FEATURE_DIR, f"{split}_{C.BACKBONE}.npz")
        np.savez_compressed(out, X_cls=np.array(X_cls), X_multi=np.array(X_multi),
                            y=np.array(y), groups=np.array(groups), paths=np.array(paths))
        print(f"已保存 {out}  shape(cls)={np.array(X_cls).shape} shape(multi)={np.array(X_multi).shape}")


if __name__ == "__main__":
    main()
