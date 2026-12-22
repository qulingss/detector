"""
文字侧 · 一键入口（与图片侧 run_all.py 完全独立，互不影响）

    python text_run_all.py

串起：检查权重 → 准备数据 → 抽特征 → 训练文字分类头 → 四组消融 → 推理自检
不会覆盖图片侧 results/ 里的任何文件（文字侧产物统一加"文字_"前缀）。
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("1/6 检查文字侧权重", "text_download_model.py"),
    ("2/6 准备公开文本数据集", "text_prepare_data.py"),
    ("3/6 抽取文本特征（最耗时）", "text_extract_features.py"),
    ("4/6 训练文字鉴别分类头", "text_train.py"),
    ("5/6 四组消融实验", "text_experiments.py"),
    ("6/6 推理自检", "text_predict.py"),
]


def main():
    t0 = time.time()
    for title, script in STEPS:
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60, flush=True)
        subprocess.check_call([sys.executable, script], cwd=ROOT)
    print(f"\n文字侧全部完成，总耗时 {time.time()-t0:.1f}s")
    print("成果在 results/文字_*，独立权重 results/文字_mlp_head.pt")


if __name__ == "__main__":
    main()
