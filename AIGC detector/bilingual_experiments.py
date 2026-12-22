"""
双语 · 第 4 步：消融实验（与图片侧、英文侧一一对称，并新增"分语言/跨语言"）。

  A 特征      : 仅语义(384) vs 语义+中英通用风格特征(392) ← 本侧"改进"
  B 样本量    : 每类 100/200/400/800 条
  C 语言泛化  : 只中文训→测中文 / 只中文训→测英文 / 只英文训→测中文
                + 留一中文生成器（2025-2026 新模型）
  D 鲁棒性    : 测试特征加轻微扰动后还准不准

运行： python bilingual_experiments.py
输出： results/双语_消融汇总.csv、results/双语_消融汇总.png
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
from bilingual_train import load_bi

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
rows = []


def fit_score(Xtr, ytr, Xval, yval, Xte, yte, tag):
    model, _ = train_mlp(Xtr, ytr, Xval, yval, Xtr.shape[1])
    s = predict_proba(model, Xte)
    acc = accuracy_score(yte, (s > 0.5).astype(int))
    auc = roc_auc_score(yte, s) if len(np.unique(yte)) > 1 else float("nan")
    rows.append({"实验": tag, "训练样本": len(ytr), "测试样本": len(yte),
                 "accuracy": round(float(acc), 4), "AUC": round(float(auc), 4)})
    print(f"  {tag}: acc={acc:.4f} auc={auc:.4f}", flush=True)
    return acc


def split(X, y, seed=C.SEED):
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    Xval, Xte, yval, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    return Xtr, Xval, Xte, ytr, yval, yte


def main():
    np.random.seed(C.SEED)
    X, y, langs, groups = load_bi("X_multi")
    Xc, _, _, _ = load_bi("X_cls")

    # ---------- A 特征融合（本侧改进） ----------
    print("\n[A] 特征对比：仅语义 vs 语义+风格统计特征融合", flush=True)
    feat_a = {}
    for key, tag in [("X_cls", "A-仅语义特征"), ("X_multi", "A-语义加风格特征融合")]:
        x = Xc if key == "X_cls" else X
        Xtr, Xval, Xte, ytr, yval, yte = split(x, y)
        feat_a[tag] = fit_score(Xtr, ytr, Xval, yval, Xte, yte, tag)

    # ---------- B 样本量 ----------
    print("\n[B] 训练样本量影响", flush=True)
    Xtr, Xval, Xte, ytr, yval, yte = split(X, y)
    size_b = {}
    for n in C.SAMPLE_SIZES:
        rng = np.random.default_rng(C.SEED)
        idx = []
        for lab in (0, 1):
            cand = np.where(ytr == lab)[0]
            if len(cand) == 0:
                continue
            idx += list(rng.choice(cand, min(n, len(cand)), replace=False))
        if len(idx) < 20:
            continue
        size_b[n] = fit_score(Xtr[idx], ytr[idx], Xval, yval, Xte, yte, f"B-样本量{n}")

    # ---------- C 语言 / 生成器泛化 ----------
    print("\n[C] 分语言与跨语言泛化", flush=True)
    cross = {}
    zh, en = langs == "zh", langs == "en"
    for train_lang, test_lang, tag in [
        ("zh", "zh", "C-中文训练测中文"),
        ("en", "en", "C-英文训练测英文"),
        ("zh", "en", "C-中文训练测英文"),
        ("en", "zh", "C-英文训练测中文"),
    ]:
        tr_mask = langs == train_lang
        te_mask = langs == test_lang
        if len(np.unique(y[tr_mask])) < 2 or len(np.unique(y[te_mask])) < 2:
            continue
        a, b, c, d, e, _ = split(X[tr_mask], y[tr_mask])
        cross[tag] = fit_score(a, d, b, e, X[te_mask], y[te_mask], tag)
    # 留一中文生成器（选 2025-2026 新模型，若样本不足则跳过）
    for g in ["zh_parallel_deepseek-v3.2", "zh_parallel_Kimi-K2", "zh_parallel_cursor2-gpt-5"]:
        te_mask = groups == g
        if te_mask.sum() < 20:
            continue
        human = np.where((y == 0) & zh)[0]
        rng = np.random.default_rng(C.SEED)
        te_idx = np.concatenate([np.where(te_mask)[0],
                                 rng.choice(human, min(te_mask.sum(), len(human)), replace=False)])
        mask = np.ones(len(y), dtype=bool); mask[te_idx] = False
        if len(np.unique(y[mask])) < 2:
            continue
        a, b, c, d, e, _ = split(X[mask], y[mask])
        cross[f"留一{g[3:]}"] = fit_score(a, d, b, e, X[te_idx], y[te_idx],
                                          f"C-留一生成器{g[3:]}")

    # ---------- D 鲁棒性 ----------
    print("\n[D] 特征扰动鲁棒性", flush=True)
    rng = np.random.default_rng(C.SEED)
    for level in [0.0, 0.05, 0.10]:
        noisy = (Xte + rng.normal(0, level * np.std(Xte), Xte.shape)).astype(np.float32)
        fit_score(Xtr, ytr, Xval, yval, noisy, yte, f"D-扰动强度{level}")

    # ---------- 汇总 ----------
    df = pd.DataFrame(rows)
    csv = os.path.join(C.RESULT_DIR, C.BI_RESULT_PREFIX + "消融汇总.csv")
    df.to_csv(csv, index=False, encoding="utf-8-sig")
    print(f"\n已保存 {csv}", flush=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    a = axes[0, 0]
    a.bar(list(feat_a.keys()), list(feat_a.values()), color=["#C9B6E8", "#7B4AB5"])
    a.set_title("A 语义+风格特征融合改进"); a.set_ylim(0, 1); a.set_ylabel("accuracy")
    a.tick_params(axis="x", labelsize=9); a.grid(axis="y", alpha=0.3)

    a = axes[0, 1]
    a.plot(list(size_b.keys()), list(size_b.values()), marker="o", color="#7B4AB5")
    a.set_title("B 训练样本量 vs 准确率"); a.set_xlabel("每类训练样本数"); a.set_ylabel("accuracy")
    a.set_ylim(0, 1); a.grid(alpha=0.3)

    a = axes[1, 0]
    if cross:
        a.bar(range(len(cross)), list(cross.values()), color="#EF9F27")
        a.set_xticks(range(len(cross)), [k[:12] for k in cross], rotation=20, ha="right", fontsize=9)
        a.set_title("C 分语言 / 跨语言泛化")
    a.set_ylim(0, 1); a.grid(axis="y", alpha=0.3)

    a = axes[1, 1]
    dd = df[df["实验"].str.startswith("D-")]
    if len(dd):
        a.plot([0, 5, 10], dd["accuracy"].values, marker="s", color="#A32D2D")
    a.set_title("D 扰动强度 vs 准确率"); a.set_xlabel("扰动强度 (%)"); a.set_ylabel("accuracy")
    a.set_ylim(0, 1); a.grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(C.RESULT_DIR, C.BI_RESULT_PREFIX + "消融汇总.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"已保存 {p}", flush=True)


if __name__ == "__main__":
    main()
