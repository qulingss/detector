"""一键跑中英双语文字鉴别全流程： python bilingual_run_all.py"""
import os
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
steps = [
    ("1/4 合并中英文公开数据集", ["bilingual_prepare_data.py"]),
    ("2/4 抽取中英文特征（本机约 15 分钟，纯 CPU）", ["bilingual_extract_features.py"]),
    ("3/4 训练双语分类头并评测", ["bilingual_train.py"]),
    ("4/4 消融实验与汇总图表", ["bilingual_experiments.py"]),
]
for title, argv in steps:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60, flush=True)
    subprocess.check_call([sys.executable] + [os.path.join(HERE, a) for a in argv], cwd=HERE)

print("\n完成！结果在 results/双语_* ，前端文字页签已可判中文与英文。")
