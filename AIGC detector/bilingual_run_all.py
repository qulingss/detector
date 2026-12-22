"""一键跑中英双语文字鉴别全流程： python bilingual_run_all.py"""
import os
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
steps = [
    ("1/5 合并中英文公开数据集", ["bilingual_prepare_data.py"]),
    ("2/5 抽取中英文特征（扩容后约 30 分钟，纯 CPU）", ["bilingual_extract_features.py"]),
    ("3/5 训练双语分类头并评测", ["bilingual_train.py"]),
    ("4/5 消融实验与汇总图表", ["bilingual_experiments.py"]),
    ("5/5 语义维度对照消融（384 vs 1024）", ["bilingual_dim_ablation.py"]),
]
for title, argv in steps:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60, flush=True)
    subprocess.check_call([sys.executable] + [os.path.join(HERE, a) for a in argv], cwd=HERE)

print("\n完成！结果在 results/双语_* ，前端文字页签已可判中文与英文。")
