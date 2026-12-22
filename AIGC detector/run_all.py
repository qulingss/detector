"""一键跑完整流程： python run_all.py  （没数据时先 python run_all.py --demo 验证环境）"""
import os
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
demo = "--demo" in sys.argv

steps = [
    ("0/4 下载 DINOv3 权重（约 86MB，仅首次）", ["download_model.py"]),
    ("1/4 提取图片特征", ["extract_features.py"] + (["--demo"] if demo else [])),
    ("2/4 训练分类器并评测", ["train_and_eval.py"]),
    ("3/4 消融实验与汇总图表", ["run_experiments.py"]),
]
for title, argv in steps:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    subprocess.check_call([sys.executable] + [os.path.join(HERE, a) for a in argv], cwd=HERE)

print("\n完成！结果在 results/ 目录：训练曲线.png、评测_*.png、模型对比.png、消融汇总.png、消融汇总.csv")
