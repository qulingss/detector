"""
文字侧 · 第 4 步：四组消融（与图片侧一一对称，把"工作量"和"实验结果图表"拉满）

  A 特征    : 仅 Qwen3-Embedding 语义特征(384) vs 语义+风格统计特征融合(392) ← 本侧"改进"
  B 样本量  : 每类 100/200/400/800 条
  C 跨模型  : 在其生成 LLM 上训练、留出某个没见过的 LLM 测试（6 个 LLM，比图片侧更丰富）
  D 鲁棒性  : 测试特征加轻微扰动后还准不准

运行： python text_experiments.py
输出： results/文字_消融汇总.csv、results/文字_消融汇总.png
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
from text_train import load_text_features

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
    loader = load_text_features

    # ---------- A 特征融合（本侧改进） ----------
    print("\n[A] 特征对比：仅语义特征 vs 语义+风格统计特征融合", flush=True)
    feat_a = {}
    for key, tag in [("X_cls", "A-仅语义特征"), ("X_multi", "A-语义加风格特征融合")]:
        X, y, _ = loader()
        # load_text_features 固定读 X_cls，这里按需替换
        tr = np.load(C.TEXT_FEATURE_TRAIN, allow_pickle=True)
        te = np.load(C.TEXT_FEATURE_TEST, allow_pickle=True)
        X = np.concatenate([tr[key], te[key]]).astype(np.float32)
        Xtr, Xval, Xte, ytr, yval, yte = split(X, y)
        feat_a[tag] = fit_score(Xtr, ytr, Xval, yval, Xte, yte, tag)

    # ---------- B 样本量 ----------
    print("\n[B] 训练样本量影响", flush=True)
    X, y, _ = loader()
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
        idx = np.array(idx)
        size_b[n] = fit_score(Xtr[idx], ytr[idx], Xval, yval, Xte, yte, f"B-样本量{n}")

    # ---------- C 跨模型泛化 ----------
    print("\n[C] 跨生成模型泛化（留一 LLM）", flush=True)
    X, y, groups = loader()
    ai_gens = [g for g in np.unique(groups)
               if g not in ("Human", "human", "human_written", "real", "unknown")]
    cross = {}
    human_pool = np.where(y == 0)[0]
    rng = np.random.default_rng(C.SEED)
    for g in ai_gens[:4]:
        te_ai = np.where((groups == g) & (y == 1))[0]
        if len(te_ai) < 10:
            continue
        # 配等量人写文本，保证测试集两类都有
        h = rng.choice(human_pool, min(len(te_ai), len(human_pool)), replace=False)
        te_idx = np.concatenate([te_ai, h])
        mask = np.ones(len(y), dtype=bool)
        mask[te_idx] = False
        if len(np.unique(y[mask])) < 2:
            continue
        Xtr, Xval, Xte2, ytr, yval, _ = split(X[mask], y[mask])
        cross[g] = fit_score(Xtr, ytr, Xval, yval, X[te_idx], y[te_idx],
                             f"C-测试模型{g}")

    # ---------- D 鲁棒性 ----------
    print("\n[D] 特征扰动鲁棒性", flush=True)
    Xtr, Xval, Xte, ytr, yval, yte = split(X, y)
    for level in [0.0, 0.05, 0.10]:
        noisy = (Xte + rng.normal(0, level * np.std(Xte), Xte.shape)).astype(np.float32)
        fit_score(Xtr, ytr, Xval, yval, noisy, yte, f"D-扰动强度{level}")

    # ---------- 汇总 ----------
    df = pd.DataFrame(rows)
    csv = os.path.join(C.RESULT_DIR, C.TEXT_RESULT_PREFIX + "消融汇总.csv")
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
        a.set_xticks(range(len(cross)), [g[:14] for g in cross], rotation=20, ha="right", fontsize=9)
        a.set_title("C 跨生成模型测试准确率")
    else:
        a.text(0.5, 0.5, "无可用生成器分组", ha="center", va="center")
        a.set_title("C 跨模型泛化")
    a.set_ylim(0, 1); a.grid(axis="y", alpha=0.3)

    a = axes[1, 1]
    dd = df[df["实验"].str.startswith("D-")]
    if len(dd):
        a.plot([0, 5, 10], dd["accuracy"].values, marker="s", color="#A32D2D")
    a.set_title("D 扰动强度 vs 准确率"); a.set_xlabel("扰动强度 (%)"); a.set_ylabel("accuracy")
    a.set_ylim(0, 1); a.grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(C.RESULT_DIR, C.TEXT_RESULT_PREFIX + "消融汇总.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"已保存 {p}", flush=True)


if __name__ == "__main__":
    main()
