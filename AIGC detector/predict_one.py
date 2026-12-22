"""
单图推理 / 现场演示：给一张没见过的图片，输出"真实照片"还是"AI 生成图"。

用法：
    python predict_one.py 图片路径
    python predict_one.py 图片目录          （逐张预测，最后给汇总）
    python predict_one.py                  （默认从 data/test 两类各取 5 张做自检）

注意：results/mlp_head.pt 是用"最后一层 CLS 特征"（384 维）训练的，
所以这里必须抽同样的特征，不能用多层融合特征（1536 维），维度对不上。
"""
import os
import sys
import time
import numpy as np
import torch
from PIL import Image

import config as C
from train_and_eval import MLPHead


def build():
    from transformers import AutoImageProcessor, AutoModel
    src = C.LOCAL_MODEL_DIR if os.path.isdir(C.LOCAL_MODEL_DIR) else C.HF_MODEL
    proc = AutoImageProcessor.from_pretrained(src)
    backbone = AutoModel.from_pretrained(src, output_hidden_states=True).to(C.DEVICE).eval()

    ckpt = os.path.join(C.RESULT_DIR, "mlp_head.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"找不到 {ckpt}，请先跑 python run_all.py")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    in_dim = sd["net.0.weight"].shape[1]
    head = MLPHead(in_dim).to(C.DEVICE)
    head.load_state_dict(sd)
    head.eval()
    print(f"已加载 DINOv3 冻结骨干 + 训练好的 MLP 分类头（输入 {in_dim} 维，"
          f"{sum(p.numel() for p in head.parameters()):,} 个参数）\n")
    return proc, backbone, head


def predict(path, proc, backbone, head):
    img = Image.open(path).convert("RGB").resize((C.IMAGE_SIZE, C.IMAGE_SIZE))
    inputs = proc(images=img, return_tensors="pt").to(C.DEVICE)
    with torch.no_grad():
        hs = backbone(**inputs).hidden_states
        feat = hs[-1][:, 0].float().cpu()          # 与训练时 X_cls 完全一致
        logits = head(feat)
        prob = torch.softmax(logits, 1).numpy()[0]
    return prob[0], prob[1]                         # 真实概率, 生成概率


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    proc, backbone, head = build()

    if args:
        p = args[0]
        files = ([os.path.join(p, f) for f in sorted(os.listdir(p))
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))]
                 if os.path.isdir(p) else [p])
    else:
        rng = np.random.default_rng(0)
        files = []
        for lab, folder in [(0, "0_real"), (1, "1_fake")]:
            d = os.path.join(C.DATA_ROOT, "test", folder)
            fs = [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            files += list(rng.choice(fs, min(5, len(fs)), replace=False))
        print("（未指定图片，自动从测试集两类各取 5 张做自检）\n")

    t0 = time.time()
    correct = total = 0
    for f in files:
        try:
            pr, pf = predict(f, proc, backbone, head)
        except Exception as e:
            print(f"  跳过 {f}: {e}")
            continue
        pred = "AI 生成" if pf > 0.5 else "真实照片"
        truth = ("AI 生成" if "1_fake" in f.replace("\\", "/").lower()
                 else "真实照片" if "0_real" in f.replace("\\", "/").lower() else "未知")
        flag = ""
        if truth != "未知":
            total += 1
            correct += (pred == truth)
            flag = "  ✓" if pred == truth else "  ✗"
        print(f"  {os.path.basename(f):<28} 真实 {pr:.3f} / 生成 {pf:.3f}"
              f"   → {pred}（实际 {truth}）{flag}")
    print(f"\n{len(files)} 张耗时 {time.time()-t0:.1f}s；"
          + (f"自检正确 {correct}/{total}" if total else ""))


if __name__ == "__main__":
    main()
