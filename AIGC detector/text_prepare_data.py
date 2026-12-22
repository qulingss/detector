"""
文字侧 · 第 1 步：准备公开文本数据集（不训练，只是把数据摆好）

来源：Defactify_Text_Dataset（2025，arXiv 2510.22874）
      https://hf-mirror.com/datasets/Rajarshi-Roy-research/Defactify_Text_Dataset
      真实文本 = 纽约时报人工撰写；AI 文本 = 6 个 LLM 生成
      （Gemma-2-9b / Mistral-7B / Qwen-2-72B / LLaMA-8B / Yi-Large / GPT-4-o）
      自带 Label_A（人写/AI 二分类）与 Label_B（具体生成器），Apache 类公开数据

输出：data/text/train.jsonl、data/text/test.jsonl
      每行 {"text": ..., "label": 0/1, "generator": ...}
      label: 0 = 人写（真实），1 = AI 生成

运行： python text_prepare_data.py
"""
import os
import json
import urllib.request
import socket

import config as C

FILES = {
    "train": "train-00000-of-00001.parquet",
    "validation": "validation-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}
BASE = "https://hf-mirror.com/datasets/" + C.TEXT_DATASET_REPO + "/resolve/main/data/"


def ensure_downloaded():
    os.makedirs(C.TEXT_PACKED_DIR, exist_ok=True)
    for f in FILES.values():
        out = os.path.join(C.TEXT_PACKED_DIR, f)
        if os.path.exists(out) and os.path.getsize(out) > 1000:
            continue
        print(f"下载 {f} ...", flush=True)
        socket.setdefaulttimeout(300)
        req = urllib.request.Request(BASE + f, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=600) as r, open(out + ".part", "wb") as w:
            while True:
                c = r.read(1024 * 1024)
                if not c:
                    break
                w.write(c)
        os.replace(out + ".part", out)
        print(f"  OK {os.path.getsize(out)/1e6:.1f} MB", flush=True)


def read_parquet(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    return t.to_pydict()


def main():
    ensure_downloaded()
    os.makedirs(C.TEXT_DATA_DIR, exist_ok=True)

    # 训练集用 train split，测试集用 test split（数据集自带划分，不自己编）
    for split, fname in [("train", FILES["train"]), ("test", FILES["test"])]:
        d = read_parquet(os.path.join(C.TEXT_PACKED_DIR, fname))
        cols = {k.lower(): k for k in d}
        tk, lk, gk = cols["text"], cols["label_a"], cols["label_b"]
        texts, labels, gens = d[tk], d[lk], d[gk]

        # 确认标签含义：Label_A 里 0/1 与 Label_B 的 "Human" 对齐
        lab_of_human = {}
        for i in range(min(len(gens), 5000)):
            if str(gens[i]).strip().lower() in ("human", "human_written", "real"):
                lab_of_human[int(labels[i])] = lab_of_human.get(int(labels[i]), 0) + 1
        print(f"[{split}] 共 {len(texts)} 条；'Human' 对应的 Label_A 取值：{lab_of_human}")

        # 类别平衡 + 按生成器分层轮询取样（CPU 友好，且保证多个 LLM 都出现）
        cap = C.TEXT_MAX_PER_SPLIT // 2
        buckets = {0: {}, 1: {}}
        for t, l, g in zip(texts, labels, gens):
            l = int(l)
            if l not in (0, 1) or not t or not str(t).strip():
                continue
            txt = str(t).strip().replace("\n", " ")
            if len(txt) < 40:          # 太短的文本没有鉴别价值
                continue
            g = str(g).strip() if g else "unknown"
            buckets[l].setdefault(g, []).append({"text": txt[:2000], "label": l,
                                                 "generator": g})
        out = []
        for lab in (0, 1):
            keys = sorted(buckets[lab])
            ptr, got = 0, 0
            while got < cap:
                added = False
                for k in keys:
                    if got >= cap:
                        break
                    if ptr < len(buckets[lab][k]):
                        out.append(buckets[lab][k][ptr])
                        got += 1
                        added = True
                ptr += 1
                if not added:
                    break
        count = {0: sum(1 for r in out if r["label"] == 0),
                 1: sum(1 for r in out if r["label"] == 1)}

        p = os.path.join(C.TEXT_DATA_DIR, split + ".jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        gs = {}
        for r in out:
            gs[r["generator"]] = gs.get(r["generator"], 0) + 1
        print(f"[{split}] 导出 {len(out)} 条 → {p}")
        print(f"  人写 {count[0]} / AI 生成 {count[1]}；生成器分布 {gs}")


if __name__ == "__main__":
    main()
