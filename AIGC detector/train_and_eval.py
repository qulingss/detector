"""
第 2 步：训练"真假图片分类器" —— 这里就是作业要求的完整机器学习流程

    数据      : data/ 里的图片，经 extract_features.py 变成特征向量
    模型      : MLPHead（2 层全连接，有权重、要训练）
    目标函数  : CrossEntropyLoss（交叉熵）
    最优化    : AdamW，梯度下降更新权重
    训练      : 30 个 epoch，记录 loss / 准确率曲线，按验证集选最好的权重
    测试      : 留出的测试集，报准确率、AUC、ROC、混淆矩阵

运行： python train_and_eval.py
"""
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class MLPHead(nn.Module):
    """自己训练的分类头：特征向量 -> 真实/生成 两类"""
    def __init__(self, in_dim, hidden=C.HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.net(x)


def load_features(key="X_cls"):
    tr = np.load(os.path.join(C.FEATURE_DIR, f"train_{C.BACKBONE}.npz"))
    te = np.load(os.path.join(C.FEATURE_DIR, f"test_{C.BACKBONE}.npz"))
    X = np.concatenate([tr[key], te[key]]).astype(np.float32)
    y = np.concatenate([tr["y"], te["y"]]).astype(np.int64)
    groups = np.concatenate([tr["groups"], te["groups"]])
    return X, y, groups


def train_mlp(Xtr, ytr, Xval, yval, in_dim):
    """训练循环：目标函数 + 最优化 + 训练/验证"""
    torch.manual_seed(C.SEED)
    model = MLPHead(in_dim).to(C.DEVICE)
    criterion = nn.CrossEntropyLoss()          # 目标函数
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR,
                                  weight_decay=C.WEIGHT_DECAY)  # 最优化
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)

    history = {"loss": [], "val_acc": []}
    best_acc, best_state = 0.0, None
    for epoch in range(C.EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        total = 0.0
        for i in range(0, len(perm), C.BATCH_SIZE):
            idx = perm[i:i + C.BATCH_SIZE]
            optimizer.zero_grad()
            logits = model(Xtr_t[idx])
            loss = criterion(logits, ytr_t[idx])
            loss.backward()                     # 反向传播
            optimizer.step()                    # 更新权重
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pred = model(Xval_t).argmax(1).numpy()
        acc = accuracy_score(yval, pred)
        history["loss"].append(total / len(Xtr_t))
        history["val_acc"].append(acc)
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch+1:2d}/{C.EPOCHS}  loss={total/len(Xtr_t):.4f}  val_acc={acc:.4f}")
    model.load_state_dict(best_state)
    return model, history


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32))
        return torch.softmax(out, 1).numpy()[:, 1]


def plot_training(history):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(history["loss"], marker="o", ms=3, color="#185FA5")
    ax[0].set_title("训练损失曲线"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("交叉熵损失")
    ax[1].plot(history["val_acc"], marker="o", ms=3, color="#3B6D11")
    ax[1].set_title("验证集准确率"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
    for a in ax: a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(C.RESULT_DIR, "训练曲线.png"), dpi=150); plt.close(fig)


def plot_eval(y_true, scores, name):
    pred = (scores > 0.5).astype(int)
    auc = roc_auc_score(y_true, scores)
    fpr, tpr, _ = roc_curve(y_true, scores)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(fpr, tpr, color="#185FA5", label=f"AUC = {auc:.3f}")
    ax[0].plot([0, 1], [0, 1], "--", color="gray")
    ax[0].set_title(f"ROC 曲线（{name}）"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    cm = confusion_matrix(y_true, pred)
    im = ax[1].imshow(cm, cmap="Blues")
    ax[1].set_title(f"混淆矩阵（{name}）"); ax[1].set_xticks([0, 1], ["真实", "生成"])
    ax[1].set_yticks([0, 1], ["真实", "生成"]); ax[1].set_xlabel("预测"); ax[1].set_ylabel("实际")
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(C.RESULT_DIR, f"评测_{name}.png"), dpi=150); plt.close(fig)
    return accuracy_score(y_true, pred), auc


def main():
    X, y, groups = load_features("X_cls")
    # 训练 / 验证 / 测试 = 60% / 20% / 20%，分层抽样保证正负比例一致
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y,
                                            random_state=C.SEED)
    Xval, Xte, yval, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp,
                                            random_state=C.SEED)
    print(f"训练集 {len(ytr)} 个样本，验证集 {len(yval)} 个，测试集 {len(yte)} 个")
    print(f"特征维度 {X.shape[1]}，可训练参数量 "
          f"{sum(p.numel() for p in MLPHead(X.shape[1]).parameters()):,}")

    model, hist = train_mlp(Xtr, ytr, Xval, yval, X.shape[1])
    plot_training(hist)
    s_mlp = predict_proba(model, Xte)
    acc_mlp, auc_mlp = plot_eval(yte, s_mlp, "MLP分类头")

    # 基线模型：逻辑回归（同样是训练出来的，有目标函数与优化器）
    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(Xtr, ytr)
    s_lr = lr.predict_proba(Xte)[:, 1]
    acc_lr, auc_lr = plot_eval(yte, s_lr, "逻辑回归基线")

    print("\n========== 讲演可直接念的结果 ==========")
    print(f"逻辑回归基线 : accuracy={acc_lr:.4f}  AUC={auc_lr:.4f}")
    print(f"MLP 分类头   : accuracy={acc_mlp:.4f}  AUC={auc_mlp:.4f}")
    print(classification_report(yte, (s_mlp > 0.5).astype(int),
                                target_names=["真实", "生成"]))
    torch.save(model.state_dict(), os.path.join(C.RESULT_DIR, "mlp_head.pt"))

    # 对比柱状图
    fig, ax = plt.subplots(figsize=(5, 3.6))
    names = ["逻辑回归基线", "MLP 分类头"]
    vals = [acc_lr, acc_mlp]
    bars = ax.bar(names, vals, color=["#9FE1CB", "#378ADD"], width=0.5)
    ax.set_ylim(0, 1.0); ax.set_ylabel("测试集准确率"); ax.set_title("模型对比")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(C.RESULT_DIR, "模型对比.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
