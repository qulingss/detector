"""
中英通用的 8 维风格统计特征（无需训练、无需模型，可解释）。

原文字侧 text_extract_features.style_features 用 [A-Za-z']+ 提词，
对中文完全失效（词数恒为 1、平均词长恒为 0），是本侧"改进"
无法用于中文的根因。这里改成字符/词混合口径，中英文都能产出有意义的值：

  1 字符数(log1p)        2 词数(log1p，中文按汉字、英文按单词)
  3 平均词长              4 标点密度（含中文标点）
  5 词汇多样性 TTR        6 大写比例
  7 数字比例              8 平均句长（含中文句号/问号/换行）

归一化参数在**双语训练集**上拟合一次并存盘，训练与推理复用同一份，
避免按 split 各自 zscore 造成的训练/推理不一致。
"""
import re
import numpy as np

_WORD = re.compile(r"[A-Za-z']+|[\u4e00-\u9fff]")
_PUNCT = re.compile(r"[,\.。;；:：!！\?？、，\"'“”‘’（）()\-\—…]")
_SENT = re.compile(r"[.!?。！？\n]+")


def style_features(text):
    s = str(text).strip()
    n = max(len(s), 1)
    words = _WORD.findall(s)
    nw = max(len(words), 1)
    sents = [x for x in _SENT.split(s) if x.strip()]
    return [
        np.log1p(n),                                        # 1 字符数
        np.log1p(nw),                                       # 2 词数
        np.mean([len(w) for w in words]) if words else 0,    # 3 平均词长
        len(_PUNCT.findall(s)) / n,                         # 4 标点密度
        len(set(w.lower() for w in words)) / nw,             # 5 词汇多样性 TTR
        sum(c.isupper() for c in s) / n,                    # 6 大写比例
        sum(c.isdigit() for c in s) / n,                    # 7 数字比例
        nw / max(len(sents), 1),                            # 8 平均句长
    ]


def fit_norm(texts):
    a = np.asarray([style_features(t) for t in texts], dtype=np.float32)
    return {"mean": a.mean(0), "std": (a.std(0) + 1e-6)}


def transform(texts, norm):
    a = np.asarray([style_features(t) for t in texts], dtype=np.float32)
    return ((a - norm["mean"]) / norm["std"]).astype(np.float32)
