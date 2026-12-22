"""
文字侧 · 推理演示：给一段文字，输出"人写 / AI 生成"概率

    python text_predict.py                 自检：测试集两类各取 3 条
    python text_predict.py "一段文字..."    判任意输入

前端 webapp/server.py 直接 import 本文件的 build() / predict_text()，
服务启动时只加载一次冻结骨干，单条推理约 0.1–0.5 秒。
"""
import os
import sys
import numpy as np
import torch

import config as C
from train_and_eval import MLPHead, predict_proba

_MODEL = None
_HEAD = None
_TOK = None


def build():
    """加载冻结 Qwen3-Embedding 骨干 + 独立训练好的文字分类头"""
    global _MODEL, _HEAD, _TOK
    if _MODEL is not None:
        return _TOK, _MODEL, _HEAD
    from text_extract_features import build_backbone
    _TOK, _MODEL = build_backbone()
    p = os.path.join(C.RESULT_DIR, C.TEXT_RESULT_PREFIX + "mlp_head.pt")
    if not os.path.exists(p):
        raise FileNotFoundError(f"缺 {p}，请先运行 text_train.py")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    in_dim = sd["net.0.weight"].shape[1]
    head = MLPHead(in_dim)
    head.load_state_dict(sd)
    head.eval()
    _HEAD = head
    return _TOK, _MODEL, _HEAD


def predict_text(text, tok=None, model=None, head=None):
    """返回 (人写概率, AI生成概率)；与训练用的是同一套 384 维 X_cls 特征"""
    from text_extract_features import encode
    if tok is None or model is None or head is None:
        tok, model, head = build()
    X = encode([str(text)], tok, model, batch_size=1)
    pf = float(predict_proba(head, X)[0])
    return 1.0 - pf, pf


def self_check():
    tok, model, head = build()
    d = np.load(C.TEXT_FEATURE_TEST, allow_pickle=True)
    texts, y = list(d["texts"]), d["y"]
    ok = 0
    for lab, name in [(0, "人写"), (1, "AI 生成")]:
        idx = np.where(y == lab)[0][:3]
        for i in idx:
            pr, pf = predict_text(str(texts[i]), tok, model, head)
            pred = "AI 生成" if pf > 0.5 else "人写"
            ok += int((pf > 0.5) == bool(lab))
            print(f"  [{name}] 人写 {pr:.4f} / AI {pf:.4f} → {pred}  "
                  f"| {str(texts[i])[:60]}...")
    print(f"自检 {ok}/6 判断正确")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        pr, pf = predict_text(" ".join(sys.argv[1:]))
        print(f"人写 {pr:.4f} / AI 生成 {pf:.4f} → "
              f"{'AI 生成' if pf > 0.5 else '人写'}")
    else:
        self_check()
