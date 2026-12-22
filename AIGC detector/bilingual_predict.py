"""
双语 · 推理演示：给一段中文或英文，输出「人写 / AI 生成」概率。

    python bilingual_predict.py                    自检（中英各取若干条）
    python bilingual_predict.py "一段中文或英文..."   判任意输入

前端 webapp/server.py 的 /api/predict_text 直接调用本文件的 predict_text()。
与训练完全一致的特征口径：Qwen3-Embedding 384 维语义 + 8 维风格统计（复用
features/bi_style_norm.npz 的归一化参数），输入 392 维。
"""
import os
import sys
import numpy as np
import torch

import config as C
from train_and_eval import MLPHead, predict_proba
from bilingual_style import transform

_MODEL = None
_HEAD = None
_TOK = None
_NORM = None


def build():
    """加载冻结 Qwen3 骨干 + 双语分类头 + 风格归一化参数"""
    global _MODEL, _HEAD, _TOK, _NORM
    if _MODEL is not None:
        return _TOK, _MODEL, _HEAD, _NORM
    from text_extract_features import build_backbone
    _TOK, _MODEL = build_backbone()
    p = os.path.join(C.RESULT_DIR, C.BI_RESULT_PREFIX + "mlp_head.pt")
    if not os.path.exists(p):
        raise FileNotFoundError(f"缺 {p}，请先运行 bilingual_run_all.py")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    head = MLPHead(sd["net.0.weight"].shape[1])
    head.load_state_dict(sd)
    head.eval()
    _HEAD = head
    d = np.load(C.BI_STYLE_NORM)
    _NORM = {"mean": d["mean"], "std": d["std"]}
    return _TOK, _MODEL, _HEAD, _NORM


def predict_text(text, tok=None, model=None, head=None, norm=None):
    """返回 (人写概率, AI生成概率)"""
    from text_extract_features import encode
    if tok is None or model is None or head is None or norm is None:
        tok, model, head, norm = build()
    X = encode([str(text)], tok, model, batch_size=1)
    stat = transform([str(text)], norm)
    feat = np.concatenate([X, stat], axis=1).astype(np.float32)
    pf = float(predict_proba(head, feat)[0])
    return 1.0 - pf, pf


def self_check():
    tok, model, head, norm = build()
    d = np.load(C.BI_FEATURE_TEST, allow_pickle=True)
    texts, y, langs = list(d["texts"]), d["y"], d["langs"]
    ok, tot = 0, 0
    for lg in ("zh", "en"):
        for lab, name in [(0, "人写"), (1, "AI 生成")]:
            idx = np.where((langs == lg) & (y == lab))[0][:3]
            for i in idx:
                pr, pf = predict_text(str(texts[i]), tok, model, head, norm)
                pred = "AI 生成" if pf > 0.5 else "人写"
                good = (pf > 0.5) == bool(lab)
                ok += int(good); tot += 1
                print(f"  [{lg}/{name}] 人写 {pr:.4f} / AI {pf:.4f} → {pred} "
                      f"{'OK' if good else 'X'} | {str(texts[i])[:50]}...")
    print(f"双语自检 {ok}/{tot} 判断正确")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        pr, pf = predict_text(" ".join(sys.argv[1:]))
        print(f"人写 {pr:.4f} / AI 生成 {pf:.4f} → "
              f"{'AI 生成' if pf > 0.5 else '人写'}")
    else:
        self_check()
