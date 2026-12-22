# AIGC detector

AI 生成内容鉴别：**图片** + **中英双语文字**（人工智能课程大作业）。

冻结大模型做特征提取，只训练一个小 MLP 分类头，纯 CPU 可跑完整个数据→模型→训练→测试闭环。

## 仓库里有什么

- 全部 Python 代码（数据下载、特征提取、训练、评测、消融、单样本预测）
- `AIGC detector/results/` 里的实验图表、指标 CSV，以及训练好的分类头 `.pt`
- `AIGC detector/webapp/` 演示前端（原生 HTML/JS + Python 标准库 HTTP 服务，无外部依赖）

**不含**模型权重和原始数据集：它们合计约 2.5 GB，且含单个 475 MB 的 parquet，超过 GitHub 单文件 100 MB 上限。按下面步骤重新下载即可（脚本都已写好，`config.py` 里已固定走 `hf-mirror.com` 镜像）。

## 环境准备

Python 3.10+，CPU 即可，建议先建虚拟环境。

```bash
cd "AIGC detector"
pip install -r requirements.txt
```

## 首次：下载模型与数据

在 `AIGC detector/` 目录下依次执行（重复运行会自动跳过已存在文件）：

```bash
# 1) 图片数据集，二选一
python download_data.py                              # Mirage-Test / GenImage，逐张下载，产出 data/train、data/test
# 或：python download_packed.py && python import_packed_dataset.py --switch   # Tiny-GenImage 打包版（2 个分片约 950 MB，导出每类 1600 张）

# 2) 图片侧模型 DINOv3 ViT-S/16（86 MB，自动完成权重格式转换）
python download_model.py

# 3) 文字侧模型 Qwen3-Embedding-0.6B（1.2 GB）
python text_download_model.py

# 4) 中文数据集（手动一步）
#    从 https://hf-mirror.com/datasets/AnxForever/chinese-ai-detection-dataset
#    下载 train.csv / val.csv / test.csv，放到 AIGC detector/weights/packed_cn/
#    英文数据集由 text_prepare_data.py 自动下载，无需手动操作
```

产出目录：`weights/`（模型）、`data/`（图片与文本）、`features/`（特征缓存）、`results/`（结果）。这些目录已在 `.gitignore` 中，**请勿强制提交**。

## 跑训练

```bash
python run_all.py --demo      # 没数据时先验证环境是否装好
python run_all.py             # 图片线：提特征 → 训练分类头 → 评测 → 消融（产出 results/）
python text_run_all.py        # 英文文字线（保留，产物前缀 文字_）
python bilingual_run_all.py   # 中英双语文字线（最终版，扩容后纯 CPU 约 30 分钟，含 384 vs 1024 维度消融，产物前缀 双语_）
python predict_one.py         # 单张图片预测自检
```

训练细节：`nn.CrossEntropyLoss` + `torch.optim.AdamW`，30 epoch，batch 32，seed 42，训练/验证/测试 60/20/20，全部写在 `config.py`，改一处即可生效。

## 演示前端

```bash
python webapp/server.py       # 浏览器打开 http://127.0.0.1:8000
```

前端动态读取 `results/` 下的 CSV 和 PNG，训练完刷新页面即可看到新结果；若更换了 `.pt` 权重，需重启服务。前端只做展示，算法训练全在命令行完成。

## 结果与模型

| 模态 | 骨干（冻结） | 特征 | 测试准确率 |
|---|---|---|---|
| 图片 | DINOv3 ViT-S/16（Meta 2025.8） | 384 维 CLS / 1536 维多层 | 0.8412（多层融合 0.8856，AUC 0.9515） |
| 中英双语文字 | Qwen3-Embedding-0.6B（阿里 2025.6） | 384 维语义 + 8 维中英通用风格统计 | 0.9453（AUC 0.9881），中文 0.9641 / 英文 0.9266 |

公开数据集：Tiny-GenImage、Yunncheng/Mirage-Test、Defactify_Text_Dataset、AnxForever/chinese-ai-detection-dataset。

`results/` 内含训练曲线、混淆矩阵、模型对比、消融汇总（含仅语义 vs 语义+风格、跨语言泛化等对照），
以及 `双语_维度消融.csv`：在相同划分与超参下对比 256/384/512/1024 维语义，用实验说明为什么取 384 维。
结论：1024 维（0.9445 / 参数 132,482）并不比 384 维（0.9453 / 参数 50,562）更准，参数量却是 2.6 倍；384 维是最优折中。

## 局限与未来扩展

- **泛化边界**：跨生成器、跨语言实验的分数明显低于留出测试集，见 `results/消融汇总.csv` 与 `results/双语_消融汇总.csv`，说明离开训练域会掉分；报告结果时应同时给出这些低分。
- **图画 / 动漫插画鉴别（未来扩展，本期未做）**：训练集只有「真实照片 vs 生成图像」，没有人手绘插画、板绘、矢量图这一域，因此**不能可靠鉴别插画**。插画没有相机传感器噪声，有效线索换成笔触、线条一致性、色块边界、上采样痕迹，与照片域不同。
  - 扩展方案：**共用冻结的 DINOv3 骨干与同一套 MLP 代码**，新增带标签插画数据后单独训练一份分类头，前端按「照片 / 插画」路由，不影响现有照片侧成绩。
  - 不建议把插画直接混进照片数据训同一个头：两套规律冲突（域冲突），通常两边都掉分，与已观测到的跨语言、跨生成器掉分是同一类问题。
  - 前置条件：需要含「人画插画 vs AI 生成插画」的公开带标签数据集，本项目目前没有；课程作业不要求自采数据。
