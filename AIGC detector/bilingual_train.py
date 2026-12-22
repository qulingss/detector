"""
双语 · 第 3 步：训练中英双语 AI 生成文字鉴别器（完整机器学习流程）。

    数据      : data/text_bi/*.jsonl → bilingual_extract_features.py → 392 维特征
    模型      : MLPHead（复用 train_and_eval.py，392→128→2）
    目标函数  : CrossEntropyLoss
    最优化    : AdamW，30 epoch，按验证集选最优权重
    测试      : 留出测试集 + **按语言分别报准确率**（支持中文、英文的直接证据）

与英文侧不同：这里直接用 392 维「语义+风格融合」特征训练并保存权重，
即把之前只在消融里出现、没落到演示模型上的改进真正落地。
英文侧所有产物（results/文字_*、features/text_*.npz）一律不覆盖。

运行： python bilingual_train.py
"""
import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from train_and_eval import MLPHead, train_mlp, predict_proba

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
P = C.BI_RESULT_PREFIX


def save(name):
    return os.path.join(C.RESULT_DIR, P + name)


def load_bi(key="X_multi"):
    tr = np.load(C.BI_FEATURE_TRAIN, allow_pickle=True)
    te = np.load(C.BI_FEATURE_TEST, allow_pickle=True)
    X = np.concatenate([tr[key], te[key]]).astype(np.float32)
    y = np.concatenate([tr["y"], te["y"]]).astype(np.int64)
    langs = np.concatenate([tr["langs"], te["langs"]])
    groups = np.concatenate([tr["groups"], te["groups"]])
    return X, y, langs, groups


def plot_training(hist):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(hist["loss"], marker="o", ms=3, color="#7B4AB5")
    ax[0].set_title("双语鉴别：训练损失曲线"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("交叉熵损失")
    ax[1].plot(hist["val_acc"], marker="o", ms=3, color="#3B6D11")
    ax[1].set_title("双语鉴别：验证集准确率"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(save("训练曲线.png"), dpi=150); plt.close(fig)


def plot_eval(y_true, scores, name):
    pred = (scores > 0.5).astype(int)
    auc = roc_auc_score(y_true, scores)
    fpr, tpr, _ = roc_curve(y_true, scores)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(fpr, tpr, color="#7B4AB5", label=f"AUC = {auc:.3f}")
    ax[0].plot([0, 1], [0, 1], "--", color="gray")
    ax[0].set_title(f"ROC 曲线（双语·{name}）"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    cm = confusion_matrix(y_true, pred)
    ax[1].imshow(cm, cmap="Purples")
    ax[1].set_title(f"混淆矩阵（双语·{name}）")
    ax[1].set_xticks([0, 1], ["人写", "AI 生成"]); ax[1].set_yticks([0, 1], ["人写", "AI 生成"])
    ax[1].set_xlabel("预测"); ax[1].set_ylabel("实际")
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(save(f"评测_{name}.png"), dpi=150); plt.close(fig)
    return accuracy_score(y_true, pred), auc


def main():
    X, y, langs, groups = load_bi("X_multi")
    strata = y * 2 + (langs == "zh").astype(int)   # 类别 × 语言 联合分层
    Xtr, Xtmp, ytr, ytmp, ltr, ltmp = train_test_split(
        X, y, langs, test_size=0.4, stratify=strata, random_state=C.SEED)
    st_tmp = ytmp * 2 + (ltmp == "zh").astype(int)
    Xval, Xte, yval, yte, lval, lte = train_test_split(
        Xtmp, ytmp, ltmp, test_size=0.5, stratify=st_tmp, random_state=C.SEED)
    print(f"双语：训练 {len(ytr)} / 验证 {len(yval)} / 测试 {len(yte)}")
    print(f"特征维度 {X.shape[1]}（384 语义 + 8 风格），可训练参数 "
          f"{sum(p.numel() for p in MLPHead(X.shape[1]).parameters()):,}")

    model, hist = train_mlp(Xtr, ytr, Xval, yval, X.shape[1])
    plot_training(hist)
    s_mlp = predict_proba(model, Xte)
    acc_mlp, auc_mlp = plot_eval(yte, s_mlp, "MLP分类头")

    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(Xtr, ytr)
    s_lr = lr.predict_proba(Xte)[:, 1]
    acc_lr, auc_lr = plot_eval(yte, s_lr, "逻辑回归基线")

    print("\n========== 双语侧讲演可直接念的结果 ==========")
    print(f"逻辑回归基线 : accuracy={acc_lr:.4f}  AUC={auc_lr:.4f}")
    print(f"MLP 分类头   : accuracy={acc_mlp:.4f}  AUC={auc_mlp:.4f}")
    print(classification_report(yte, (s_mlp > 0.5).astype(int),
                                target_names=["人写", "AI 生成"]))
    by_lang = {}
    for lg, name in [("zh", "中文"), ("en", "英文")]:
        m = lte == lg
        a = accuracy_score(yte[m], (s_mlp[m] > 0.5).astype(int))
        au = roc_auc_score(yte[m], s_mlp[m]) if len(np.unique(yte[m])) > 1 else float("nan")
        by_lang[name] = (a, au)
        print(f"  {name} 子集（{m.sum()} 条）: accuracy={a:.4f}  AUC={au:.4f}")
    torch.save(model.state_dict(), save("mlp_head.pt"))
    pd.DataFrame([{"language": n, "accuracy": round(v[0], 4), "AUC": round(v[1], 4)}
                  for n, v in by_lang.items()]).to_csv(
        save("分语言准确率.csv"), index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].bar(["逻辑回归基线", "MLP 分类头"], [acc_lr, acc_mlp],
              color=["#C9B6E8", "#7B4AB5"], width=0.5)
    ax[0].set_ylim(0, 1.0); ax[0].set_ylabel("测试集准确率"); ax[0].set_title("双语鉴别：模型对比")
    ax[0].grid(axis="y", alpha=0.3)
    names = list(by_lang.keys())
    vals = [by_lang[n][0] for n in names]
    ax[1].bar(names, vals, color=["#EF9F27", "#378ADD"], width=0.5)
    ax[1].set_ylim(0, 1.0); ax[1].set_ylabel("测试集准确率"); ax[1].set_title("双语鉴别：分语言准确率")
    for i, v in enumerate(vals):
        ax[1].text(i, v + 0.02, f"{v:.3f}", ha="center")
    ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(save("模型对比.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
