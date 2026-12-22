"""
文字侧 · 第 3 步：训练"AI 生成文字鉴别器"（完整机器学习流程，独立训练）

    数据      : data/text/*.jsonl → text_extract_features.py → 384 维文本特征
    模型      : MLPHead（复用 train_and_eval.py 里的同一个类，384→128→2）
    目标函数  : CrossEntropyLoss
    最优化    : AdamW
    训练      : 30 epoch，按验证集选最优权重
    测试      : 留出测试集，报准确率、AUC、ROC、混淆矩阵

注意：这里训练出的是**独立的第二份权重** results/文字_mlp_head.pt，
      与图片侧的 mlp_head.pt 没有任何参数共享。两者只是共用同一套代码框架。

运行： python text_train.py
"""
import os
import numpy as np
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

P = C.TEXT_RESULT_PREFIX


def save(name):
    return os.path.join(C.RESULT_DIR, P + name)


def load_text_features():
    tr = np.load(C.TEXT_FEATURE_TRAIN, allow_pickle=True)
    te = np.load(C.TEXT_FEATURE_TEST, allow_pickle=True)
    X = np.concatenate([tr["X_cls"], te["X_cls"]]).astype(np.float32)
    y = np.concatenate([tr["y"], te["y"]]).astype(np.int64)
    groups = np.concatenate([tr["groups"], te["groups"]])
    return X, y, groups


def plot_training(history):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(history["loss"], marker="o", ms=3, color="#7B4AB5")
    ax[0].set_title("文字鉴别：训练损失曲线"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("交叉熵损失")
    ax[1].plot(history["val_acc"], marker="o", ms=3, color="#3B6D11")
    ax[1].set_title("文字鉴别：验证集准确率"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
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
    ax[0].set_title(f"ROC 曲线（文字·{name}）"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    cm = confusion_matrix(y_true, pred)
    ax[1].imshow(cm, cmap="Purples")
    ax[1].set_title(f"混淆矩阵（文字·{name}）")
    ax[1].set_xticks([0, 1], ["人写", "AI 生成"])
    ax[1].set_yticks([0, 1], ["人写", "AI 生成"])
    ax[1].set_xlabel("预测"); ax[1].set_ylabel("实际")
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(save(f"评测_{name}.png"), dpi=150); plt.close(fig)
    return accuracy_score(y_true, pred), auc


def main():
    X, y, groups = load_text_features()
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y,
                                            random_state=C.SEED)
    Xval, Xte, yval, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp,
                                            random_state=C.SEED)
    print(f"文字侧：训练集 {len(ytr)} / 验证集 {len(yval)} / 测试集 {len(yte)}")
    print(f"特征维度 {X.shape[1]}，可训练参数量 "
          f"{sum(p.numel() for p in MLPHead(X.shape[1]).parameters()):,}")

    model, hist = train_mlp(Xtr, ytr, Xval, yval, X.shape[1])
    plot_training(hist)
    s_mlp = predict_proba(model, Xte)
    acc_mlp, auc_mlp = plot_eval(yte, s_mlp, "MLP分类头")

    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(Xtr, ytr)
    s_lr = lr.predict_proba(Xte)[:, 1]
    acc_lr, auc_lr = plot_eval(yte, s_lr, "逻辑回归基线")

    print("\n========== 文字侧讲演可直接念的结果 ==========")
    print(f"逻辑回归基线 : accuracy={acc_lr:.4f}  AUC={auc_lr:.4f}")
    print(f"MLP 分类头   : accuracy={acc_mlp:.4f}  AUC={auc_mlp:.4f}")
    print(classification_report(yte, (s_mlp > 0.5).astype(int),
                                target_names=["人写", "AI 生成"]))
    torch.save(model.state_dict(), save("mlp_head.pt"))

    fig, ax = plt.subplots(figsize=(5, 3.6))
    vals = [acc_lr, acc_mlp]
    bars = ax.bar(["逻辑回归基线", "MLP 分类头"], vals,
                  color=["#C9B6E8", "#7B4AB5"], width=0.5)
    ax.set_ylim(0, 1.0); ax.set_ylabel("测试集准确率"); ax.set_title("文字鉴别：模型对比")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(save("模型对比.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
