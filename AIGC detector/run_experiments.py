"""
第 3 步：消融与对照实验（把"工作量 10 分"和"实验结果图表"拉满）

四组实验，全部用同一个训练流程，只改一个条件：
  A 特征      : 只用最后一层 CLS  vs  融合多层 CLS（这是你的"改进"）
  B 样本量    : 每类 100/200/400/800 张，看准确率怎么涨
  C 跨生成器  : 在 A 生成器上训练、在 B 生成器上测试（最有讲点）
  D 鲁棒性    : 测试特征加轻微扰动（模拟压缩/缩放退化）后还准不准

运行： python run_experiments.py
输出： results/消融汇总.csv 和 results/消融汇总.png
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
from train_and_eval import train_mlp, predict_proba

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

rows = []


def fit_score(Xtr, ytr, Xval, yval, Xte, yte, tag, epochs=None):
    """训练一个 MLP 头并返回测试准确率，同时记录到汇总表"""
    ep = epochs or C.EPOCHS
    old = C.EPOCHS
    C.EPOCHS = ep
    model, _ = train_mlp(Xtr, ytr, Xval, yval, Xtr.shape[1])
    C.EPOCHS = old
    s = predict_proba(model, Xte)
    acc = accuracy_score(yte, (s > 0.5).astype(int))
    auc = roc_auc_score(yte, s) if len(np.unique(yte)) > 1 else float("nan")
    rows.append({"实验": tag, "训练样本": len(ytr), "测试样本": len(yte),
                 "accuracy": round(float(acc), 4), "AUC": round(float(auc), 4)})
    print(f"  {tag}: acc={acc:.4f} auc={auc:.4f}")
    return acc


def split(X, y, seed=C.SEED):
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    Xval, Xte, yval, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    return Xtr, Xval, Xte, ytr, yval, yte


def main():
    from train_and_eval import load_features
    np.random.seed(C.SEED)

    # ---------- A 特征对比 ----------
    print("\n[A] 特征对比：最后一层 vs 多层融合")
    feat_a = {}
    for key, tag in [("X_cls", "A-仅最后一层"), ("X_multi", "A-多层特征融合")]:
        X, y, _ = load_features(key)
        Xtr, Xval, Xte, ytr, yval, yte = split(X, y)
        feat_a[tag] = fit_score(Xtr, ytr, Xval, yval, Xte, yte, tag)

    # ---------- B 样本量 ----------
    print("\n[B] 训练样本量影响")
    X, y, _ = load_features("X_cls")
    Xtr, Xval, Xte, ytr, yval, yte = split(X, y)
    size_b = {}
    for n in C.SAMPLE_SIZES:
        if len(ytr) < 2 * n:
            continue
        rng = np.random.default_rng(C.SEED)
        idx = []
        for lab in (0, 1):
            cand = np.where(ytr == lab)[0]
            idx += list(rng.choice(cand, min(n, len(cand)), replace=False))
        idx = np.array(idx)
        size_b[n] = fit_score(Xtr[idx], ytr[idx], Xval, yval, Xte, yte, f"B-样本量{n}")

    # ---------- C 跨生成器 ----------
    print("\n[C] 跨生成器泛化")
    X, y, groups = load_features("X_cls")
    uniq = [g for g in np.unique(groups) if g != "mixed"]
    cross = {}
    if len(uniq) >= 2:
        for g in uniq[:4]:
            te_mask = groups == g
            tr_mask = ~te_mask
            if len(np.unique(y[te_mask])) < 2 or len(np.unique(y[tr_mask])) < 2:
                continue
            Xtr, Xval, Xte2, ytr, yval, yte = split(X[tr_mask], y[tr_mask])
            cross[g] = fit_score(Xtr, ytr, Xval, yval, X[te_mask], y[te_mask], f"C-测试生成器{g}")
    else:
        print("  （数据未按生成器分目录，跳过。想做这组实验请参考 extract_features.py 的目录约定）")

    # ---------- D 鲁棒性 ----------
    print("\n[D] 特征扰动鲁棒性")
    Xtr, Xval, Xte, ytr, yval, yte = split(X, y)
    rng = np.random.default_rng(C.SEED)
    for level in [0.0, 0.05, 0.10]:
        noisy = Xte + rng.normal(0, level * np.std(Xte), Xte.shape)
        noisy = noisy.astype(np.float32)
        acc = fit_score(Xtr, ytr, Xval, yval, noisy, yte, f"D-扰动强度{level}")

    # ---------- 汇总 ----------
    df = pd.DataFrame(rows)
    csv = os.path.join(C.RESULT_DIR, "消融汇总.csv")
    df.to_csv(csv, index=False, encoding="utf-8-sig")
    print(f"\n已保存 {csv}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    a = axes[0, 0]
    a.bar(list(feat_a.keys()), list(feat_a.values()), color=["#9FE1CB", "#378ADD"])
    a.set_title("A 特征融合改进"); a.set_ylim(0, 1); a.set_ylabel("accuracy"); a.grid(axis="y", alpha=0.3)

    a = axes[0, 1]
    a.plot(list(size_b.keys()), list(size_b.values()), marker="o", color="#185FA5")
    a.set_title("B 训练样本量 vs 准确率"); a.set_xlabel("每类训练样本数"); a.set_ylabel("accuracy")
    a.set_ylim(0, 1); a.grid(alpha=0.3)

    a = axes[1, 0]
    if cross:
        a.bar(range(len(cross)), list(cross.values()), color="#EF9F27")
        a.set_xticks(range(len(cross)), list(cross.keys()), rotation=20, ha="right", fontsize=9)
        a.set_title("C 跨生成器测试准确率")
    else:
        a.text(0.5, 0.5, "按生成器分目录后可出图", ha="center", va="center")
        a.set_title("C 跨生成器泛化")
    a.set_ylim(0, 1); a.grid(axis="y", alpha=0.3)

    a = axes[1, 1]
    dd = df[df["实验"].str.startswith("D-")]
    a.plot([0, 5, 10], dd["accuracy"].values, marker="s", color="#A32D2D")
    a.set_title("D 扰动强度 vs 准确率"); a.set_xlabel("扰动强度 (%)"); a.set_ylabel("accuracy")
    a.set_ylim(0, 1); a.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULT_DIR, "消融汇总.png"), dpi=150)
    plt.close(fig)
    print(f"已保存 {os.path.join(C.RESULT_DIR, '消融汇总.png')}")


if __name__ == "__main__":
    main()
