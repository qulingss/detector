"""
双语 · 第 1 步：合并中文与英文公开数据集，产出带 language 标签的样本。

中文：AnxForever/chinese-ai-detection-dataset（2026，MIT）
      人写来自知乎/百科/THUCNews 新闻；AI 文本由 GPT-4.1-mini、DeepSeek-V3.2、
      Kimi-K2、Gemini-2.5-Flash、Claude-4.5、GPT-5、Qwen-Max 等新模型生成。
      只取纯人写/纯 AI（排除 C2/C3/C4 混合文本，保证标签干净）。
英文：Defactify_Text_Dataset（2025），完全沿用已有的 data/text/*.jsonl，不改动。

输出：data/text_bi/{train,test}.jsonl，字段 text / label / generator / language
      label: 0=人写, 1=AI 生成；language: zh / en

运行： python bilingual_prepare_data.py
"""
import os
import csv
import json
import random
from collections import defaultdict

import config as C

random.seed(C.SEED)
MIN_LEN, MAX_LEN = 40, 2000


def load_chinese():
    src = os.path.join(C.BI_PACKED_DIR, "train.csv")
    if not os.path.exists(src):
        raise FileNotFoundError(f"缺 {src}，请先下载中文数据集")
    buckets = defaultdict(list)
    with open(src, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cat = (row.get("category") or "").strip()
            if cat and cat != "Human":        # 排除混合文本 C2/C3/C4
                continue
            try:
                lab = int(row["label"])
            except (KeyError, ValueError):
                continue
            if lab not in (0, 1):
                continue
            t = str(row["text"]).strip().replace("\r", " ")
            if not (MIN_LEN <= len(t) <= MAX_LEN):
                continue
            g = "zh_" + (row.get("source") or "unknown").strip()
            buckets[(lab, g)].append({"text": t, "label": lab,
                                      "generator": g, "language": "zh"})
    return buckets


def sample_balanced(buckets, per_class):
    """按生成器分层轮转取样，避免某个生成器独占一类"""
    out = []
    for lab in (0, 1):
        keys = sorted(k for k in buckets if k[0] == lab)
        pools = {k: list(buckets[k]) for k in keys}
        for pool in pools.values():
            random.shuffle(pool)
        got, exhausted = 0, False
        while got < per_class and not exhausted:
            exhausted = True
            for k in keys:
                if pools[k] and got < per_class:
                    out.append(pools[k].pop())
                    got += 1
                    exhausted = False
    return out


def load_english():
    out = []
    for split in ("train", "test"):
        p = os.path.join(C.TEXT_DATA_DIR, split + ".jsonl")
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺 {p}，英文侧数据被移动了")
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                t = str(r["text"]).strip()
                if len(t) < MIN_LEN:
                    continue
                out.append({"text": t[:MAX_LEN], "label": int(r["label"]),
                            "generator": "en_" + str(r.get("generator", "unknown")),
                            "language": "en"})
    return out


def split_stratified(rows, test_ratio=0.25):
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["language"], r["label"])].append(r)
    tr, te = [], []
    for k, pool in buckets.items():
        random.shuffle(pool)
        n = max(1, int(round(len(pool) * test_ratio)))
        te += pool[:n]
        tr += pool[n:]
    random.shuffle(tr)
    random.shuffle(te)
    return tr, te


def main():
    os.makedirs(C.BI_DATA_DIR, exist_ok=True)
    zh = sample_balanced(load_chinese(), C.BI_MAX_PER_CLASS)
    en = load_english()
    rows = zh + en
    print(f"中文 {len(zh)} 条（人写 {sum(1 for r in zh if r['label']==0)} / "
          f"AI {sum(1 for r in zh if r['label']==1)}，"
          f"{len(set(r['generator'] for r in zh))} 个来源）")
    print(f"英文 {len(en)} 条（沿用原有 Defactify 数据，未改动）")
    tr, te = split_stratified(rows)
    for name, part in (("train", tr), ("test", te)):
        p = os.path.join(C.BI_DATA_DIR, name + ".jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stat = {}
        for r in part:
            stat[r["language"]] = stat.get(r["language"], 0) + 1
        print(f"  {p}: {len(part)} 条  {stat}")


if __name__ == "__main__":
    main()
