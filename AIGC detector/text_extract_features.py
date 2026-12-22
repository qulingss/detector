"""
文字侧 · 第 2 步：把文本变成特征向量（冻结骨干，不训练）

与图片侧完全对称：
  图片 : 冻结 DINOv3 ViT-S/16  → 384 维视觉特征
  文字 : 冻结 Qwen3-Embedding-0.6B（阿里 2025.6，Apache 2.0）
         取最后一层 [EOS] 隐藏态，用 MRL 截前 384 维 + L2 归一化 → 384 维文本特征

两个模态输出维度一致，所以后面可以直接复用 train_and_eval.py 里的
MLPHead / train_mlp / predict_proba —— 但训练出的权重是各自独立的。

另外产出 X_multi = 语义特征(384) + 8 维风格统计特征 = 392 维，
作为本侧的"改进"：与图片侧"多层特征融合"概念对称。
风格统计特征（长度、词汇多样性、标点密度等）是 AI 文本鉴别的经典线索，
人写文本通常更不规整、词汇更丰富。

输出：features/text_train.npz、features/text_test.npz
      键：X_cls(384维)、X_multi(392维)、y(0人写/1生成)、groups(生成器名)、texts(原文)

运行： python text_extract_features.py
"""
import os
import json
import re
import time
import numpy as np
import torch

import config as C


def build_backbone():
    from transformers import AutoTokenizer, AutoModel
    d = C.TEXT_MODEL_DIR
    missing = [f for f in ["config.json", "model.safetensors", "tokenizer.json"]
               if not os.path.exists(os.path.join(d, f))]
    if missing:
        raise FileNotFoundError(f"缺少权重文件 {missing}，请先运行 text_download_model.py")
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
    model = AutoModel.from_pretrained(d, local_files_only=True,
                                      dtype=torch.float32).to(C.DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"已加载冻结骨干 Qwen3-Embedding-0.6B："
          f"{sum(p.numel() for p in model.parameters())/1e6:.0f}M 参数")
    return tok, model


def encode(texts, tok, model, batch_size=None, max_len=None, dim=None):
    """返回 (N, dim) 的 float32 特征矩阵；dim 默认 C.TEXT_EMBED_DIM(384)。

    Qwen3-Embedding 原生 1024 维，MRL 套娃表示允许截前 N 维后单独归一化使用。
    传 dim=1024 可取完整向量（维度对照消融用），不影响默认的 384 维口径。
    """
    bs = batch_size or C.TEXT_BATCH_SIZE
    ml = max_len or C.TEXT_MAX_LENGTH
    d = dim or C.TEXT_EMBED_DIM
    feats = []
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        enc = tok(chunk, padding=True, truncation=True, max_length=ml,
                  return_tensors="pt").to(C.DEVICE)
        with torch.no_grad():                      # 冻结：这里没有梯度、没有训练
            hs = model(**enc).last_hidden_state    # (B, L, 1024)
        idx = enc["attention_mask"].sum(1) - 1    # last-token pooling
        v = hs[torch.arange(len(chunk), device=C.DEVICE), idx]
        v = torch.nn.functional.normalize(v[:, :d].float(), p=2, dim=1)
        feats.append(v.cpu().numpy().astype(np.float32))
        if (i // bs) % 10 == 0:
            print(f"  {min(i+bs, len(texts))}/{len(texts)}", flush=True)
    return np.concatenate(feats, axis=0)


def read_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def style_features(text):
    """8 维可解释的风格统计特征（无需训练、无需模型）"""
    s = text.strip()
    n = max(len(s), 1)
    words = re.findall(r"[A-Za-z']+", s)
    nw = max(len(words), 1)
    punct = len(re.findall(r"[,\.;:!\?\"'\-\(\)]", s))
    sents = [x for x in re.split(r"[.!?]+", s) if x.strip()]
    return [
        np.log1p(n),                                   # 1 文本长度
        np.log1p(nw),                                  # 2 词数
        np.mean([len(w) for w in words]) if words else 0,  # 3 平均词长
        punct / n,                                    # 4 标点密度
        len(set(w.lower() for w in words)) / nw,      # 5 词汇多样性 TTR
        sum(c.isupper() for c in s) / n,              # 6 大写比例
        sum(c.isdigit() for c in s) / n,              # 7 数字比例
        nw / max(len(sents), 1),                      # 8 平均句长
    ]


def zscore(a):
    a = np.asarray(a, dtype=np.float32)
    return ((a - a.mean(0)) / (a.std(0) + 1e-6)).astype(np.float32)


def main():
    tok, model = build_backbone()
    for split in ["train", "test"]:
        src = os.path.join(C.TEXT_DATA_DIR, split + ".jsonl")
        if not os.path.exists(src):
            raise FileNotFoundError(f"缺 {src}，请先运行 text_prepare_data.py")
        rows = read_jsonl(src)
        texts = [r["text"] for r in rows]
        y = np.array([r["label"] for r in rows], dtype=np.int64)
        groups = np.array([r["generator"] for r in rows])
        t = time.time()
        print(f"[{split}] 抽取 {len(texts)} 条文本特征 ...", flush=True)
        X = encode(texts, tok, model)
        stat = zscore([style_features(x) for x in texts])
        Xm = np.concatenate([X, stat], axis=1).astype(np.float32)
        out = C.TEXT_FEATURE_TRAIN if split == "train" else C.TEXT_FEATURE_TEST
        np.savez_compressed(out, X_cls=X, X_multi=Xm, y=y, groups=groups,
                            texts=np.array([x[:300] for x in texts]))
        print(f"[{split}] 保存 {out}  X_cls {X.shape}  X_multi {Xm.shape}  "
              f"用时 {time.time()-t:.1f}s\n", flush=True)


if __name__ == "__main__":
    main()
