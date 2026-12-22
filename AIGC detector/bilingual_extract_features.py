"""
双语 · 第 2 步：把中英文文本变成特征（冻结 Qwen3-Embedding-0.6B，不训练）。

与英文侧完全同一套骨干与参数，只是语料换成中英双语：
  X_cls   = 最后一位 token 隐藏态取前 384 维 + L2 归一化（语义特征）
  X_multi = X_cls + 8 维中英通用风格统计 = 392 维（本侧"改进"）

风格特征的归一化参数只在训练集上拟合一次，存到 features/bi_style_norm.npz，
训练、消融、前端推理全部复用同一份，修掉了英文侧"按 split 各自 zscore"的不一致。

输出：features/bi_train.npz、features/bi_test.npz
      键 X_cls(384) / X_multi(392) 与旧版完全一致，前端零改动；
      另存 X_full(1024) 完整语义向量，供 bilingual_dim_ablation.py 做维度对照消融。
      features/bi_style_norm.npz
运行： python bilingual_extract_features.py
"""
import os
import time
import numpy as np

import config as C
from text_extract_features import build_backbone, encode, read_jsonl
from bilingual_style import fit_norm, transform


def main():
    tok, model = build_backbone()
    rows = {}
    for split in ("train", "test"):
        p = os.path.join(C.BI_DATA_DIR, split + ".jsonl")
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺 {p}，请先运行 bilingual_prepare_data.py")
        rows[split] = read_jsonl(p)

    # 归一化参数只在训练集拟合，避免测试集信息泄漏
    norm = fit_norm([r["text"] for r in rows["train"]])
    np.savez(C.BI_STYLE_NORM, **norm)
    print(f"风格特征归一化参数已保存 {C.BI_STYLE_NORM}", flush=True)

    for split in ("train", "test"):
        rs = rows[split]
        texts = [r["text"] for r in rs]
        y = np.array([r["label"] for r in rs], dtype=np.int64)
        groups = np.array([r["generator"] for r in rs])
        langs = np.array([r["language"] for r in rs])
        t = time.time()
        print(f"[{split}] 抽取 {len(texts)} 条中英文特征 ...", flush=True)
        # 一次前向取完整 1024 维；本地截前 384 维再归一化，与旧版 encode() 口径一致
        FULL = encode(texts, tok, model, dim=1024)
        sem = np.ascontiguousarray(FULL[:, :C.TEXT_EMBED_DIM])
        X = (sem / np.maximum(np.linalg.norm(sem, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        stat = transform(texts, norm)
        Xm = np.concatenate([X, stat], axis=1).astype(np.float32)
        out = C.BI_FEATURE_TRAIN if split == "train" else C.BI_FEATURE_TEST
        np.savez_compressed(out, X_cls=X, X_multi=Xm, X_full=FULL, y=y,
                            groups=groups, langs=langs,
                            texts=np.array([x[:300] for x in texts]))
        print(f"[{split}] 保存 {out}  X_cls {X.shape}  X_multi {Xm.shape}  "
              f"X_full {FULL.shape}  用时 {time.time()-t:.1f}s\n", flush=True)


if __name__ == "__main__":
    main()
