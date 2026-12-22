"""
双语 · 第 5 步：语义维度对照消融（回答"为什么不直接用 1024 维"）。

Qwen3-Embedding-0.6B 原生输出 1024 维，用 MRL 套娃表示训练，允许截前 N 维
后单独归一化使用。本实验在**完全相同的数据划分、训练超参与测试集**下，
只改变语义维度：256 / 384 / 512 / 1024 维 + 同一份 8 维风格统计，
用数字检验 384 是否真是兼顾算力与过拟合风险的折中，而不是主观拍板。

维度越大表达力越强，但样本有限时分类头参数会变多、更容易死记硬背，
且风格特征占比被稀释——两条作用方向相反，所以必须做实验而不是讲道理。

输出：results/双语_维度消融.csv、results/双语_维度消融.png
运行： python bilingual_dim_ablation.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from train_and_eval import MLPHead, train_mlp, predict_proba

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIMS = [256, 384, 512, 1024]


def load_full():
    tr = np.load(C.BI_FEATURE_TRAIN, allow_pickle=True)
    te = np.load(C.BI_FEATURE_TEST, allow_pickle=True)
    for d, name in ((tr, C.BI_FEATURE_TRAIN), (te, C.BI_FEATURE_TEST)):
        if "X_full" not in d.files:
            raise FileNotFoundError(
                f"{name} 缺 X_full，请先重跑 bilingual_extract_features.py（新版会额外保存 1024 维）")
    FULL = np.concatenate([tr["X_full"], te["X_full"]]).astype(np.float32)
    STYLE = np.concatenate([tr["X_multi"][:, -C.BI_STYLE_DIM:],
                            te["X_multi"][:, -C.BI_STYLE_DIM:]]).astype(np.float32)
    y = np.concatenate([tr["y"], te["y"]]).astype(np.int64)
    langs = np.concatenate([tr["langs"], te["langs"]])
    return FULL, STYLE, y, langs


def make_X(FULL, STYLE, d):
    """截前 d 维语义并 L2 归一化，再拼上固定不变的 8 维风格统计"""
    sem = np.ascontiguousarray(FULL[:, :d])
    nrm = np.maximum(np.linalg.norm(sem, axis=1, keepdims=True), 1e-12)
    return np.concatenate([(sem / nrm).astype(np.float32), STYLE], axis=1)


def main():
    FULL, STYLE, y, langs = load_full()
    strata = y * 2 + (langs == "zh").astype(int)   # 与 bilingual_train.py 完全相同的分层
    rows = []
    for d in DIMS:
        if d > FULL.shape[1]:
            continue
        X = make_X(FULL, STYLE, d)
        Xtr, Xtmp, ytr, ytmp, ltr, ltmp = train_test_split(
            X, y, langs, test_size=0.4, stratify=strata, random_state=C.SEED)
        st_tmp = ytmp * 2 + (ltmp == "zh").astype(int)
        Xval, Xte, yval, yte, lval, lte = train_test_split(
            Xtmp, ytmp, ltmp, test_size=0.5, stratify=st_tmp, random_state=C.SEED)
        params = sum(p.numel() for p in MLPHead(X.shape[1]).parameters())
        model, _ = train_mlp(Xtr, ytr, Xval, yval, X.shape[1])
        s = predict_proba(model, Xte)
        acc = accuracy_score(yte, (s > 0.5).astype(int))
        auc = roc_auc_score(yte, s) if len(np.unique(yte)) > 1 else float("nan")
        rows.append({"语义维度": d, "总维度": X.shape[1], "训练样本": len(ytr),
                     "测试样本": len(yte), "可训练参数": params,
                     "accuracy": round(float(acc), 4), "AUC": round(float(auc), 4)})
        print(f"  语义 {d:4d} 维（输入 {X.shape[1]} 维，参数 {params:,}）："
              f"accuracy={acc:.4f}  AUC={auc:.4f}", flush=True)

    df = pd.DataFrame(rows)
    csv = os.path.join(C.RESULT_DIR, C.BI_RESULT_PREFIX + "维度消融.csv")
    df.to_csv(csv, index=False, encoding="utf-8-sig")
    print(f"\n已保存 {csv}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(df["语义维度"], df["accuracy"], marker="o", color="#7B4AB5", label="accuracy")
    ax[0].plot(df["语义维度"], df["AUC"], marker="s", color="#378ADD", label="AUC")
    ax[0].set_ylim(0.5, 1.0)
    ax[0].set_xlabel("语义维度（MRL 截断）"); ax[0].set_ylabel("测试集指标")
    ax[0].set_title("维度对照消融：384 vs 1024"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].bar(df["语义维度"].astype(str), df["可训练参数"], color="#C9B6E8", width=0.5)
    ax[1].set_title("分类头参数量随维度增长"); ax[1].set_ylabel("参数量")
    ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(C.RESULT_DIR, C.BI_RESULT_PREFIX + "维度消融.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"已保存 {p}")
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
