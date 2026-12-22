# 全局配置：改这里就能控制整个实验，不用动其他文件
import os

# 本机网络下 huggingface.co 不通，统一走 hf-mirror.com 镜像
# （transformers / huggingface_hub 都读这个环境变量，放在这里保证所有脚本生效）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(ROOT, "data")
FEATURE_DIR = os.path.join(ROOT, "features")
RESULT_DIR = os.path.join(ROOT, "results")

SEED = 42
IMAGE_SIZE = 224
DEVICE = "cpu"

# 主干网络：把图片变成特征向量的"翻译器"（冻结不训练）
# "dinov3"    = Meta 2025年8月的视觉基础模型，推荐
# "resnet18"  = 兜底方案，权重小、下载快，作为对比基线也很有价值
BACKBONE = "dinov3"

# DINOv3 权重。国内下不动 HuggingFace 时，把 HF_MODEL 换成
# ModelScope 镜像里的本地目录即可（例如把权重下载到 ./weights/dinov3-vits16）
HF_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
LOCAL_MODEL_DIR = os.path.join(ROOT, "weights", "dinov3-vits16")

# 每个 split 每类最多用多少张图（CPU 友好，先小后大）
# 2026-12-22 扩容：Tiny-GenImage 下 2 个分片，训练图每类 800 → 1600
MAX_PER_CLASS = 1600

# 分类头训练超参（这里就是"训练"发生的地方）
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIM = 128

# 消融实验的样本量梯度（扩容后多一档，用实验曲线证明加样本仍有效）
SAMPLE_SIZES = [100, 200, 400, 800, 1600]

# ============ 文字模态（AI 生成文字鉴别）：与图片侧共用分类头，独立训练 ============
# 冻结骨干：Qwen3-Embedding-0.6B（阿里 2025.6，Apache 2.0，MRL 支持自定义维度）
# 取 384 维，正好和 DINOv3 ViT-S/16 的 384 维对齐，
# 因此 MLPHead / train_mlp / predict_proba 三个函数可以原样复用。
TEXT_MODEL_DIR = os.path.join(ROOT, "weights", "qwen3-embedding-0.6b")
TEXT_EMBED_DIM = 384          # MRL：从 1024 维里取前 384 维
# 以下三个值是在本机实测过的 CPU 最优组合（32 条/批、截断 64 token ≈ 0.31 s/条）
TEXT_MAX_LENGTH = 64          # 每条文本最多 64 个 token（两侧同样截断，公平）
TEXT_BATCH_SIZE = 32          # 抽特征时的批大小
TEXT_MAX_PER_SPLIT = 1600     # 每个 split 1600 条（扩容），双语线英文语料随之翻倍

# 文字侧结果统一加前缀，绝不覆盖图片侧的成果
TEXT_RESULT_PREFIX = "文字_"
TEXT_FEATURE_TRAIN = os.path.join(FEATURE_DIR, "text_train.npz")
TEXT_FEATURE_TEST = os.path.join(FEATURE_DIR, "text_test.npz")

# 公开数据集：Defactify_Text_Dataset（2025，arXiv 2510.22874）
# 真实文本来自纽约时报，AI 文本由 6 个 LLM 生成，自带二分类标签与生成器标签
TEXT_DATASET_REPO = "Rajarshi-Roy-research/Defactify_Text_Dataset"
TEXT_PACKED_DIR = os.path.join(ROOT, "weights", "packed_text")
TEXT_DATA_DIR = os.path.join(DATA_ROOT, "text")

# ============ 中英双语文字鉴别（2026 中文公开数据集 + 保留英文数据集） ============
# 新增中文公开数据集：AnxForever/chinese-ai-detection-dataset（2026，MIT，66k 条）
#   人类文本来自知乎/百科/THUCNews 新闻/论文，AI 文本由 GPT-4.1-mini、DeepSeek-V3.2、
#   Kimi-K2、Gemini-2.5-Flash、Claude-4.5、GPT-5、Qwen-Max 等 2025-2026 新模型生成
# 英文侧完全保留（data/text/、features/text_*.npz、results/文字_* 均不覆盖）
BI_RESULT_PREFIX = "双语_"
BI_PACKED_DIR = os.path.join(ROOT, "weights", "packed_cn")
BI_DATA_DIR = os.path.join(DATA_ROOT, "text_bi")
BI_FEATURE_TRAIN = os.path.join(FEATURE_DIR, "bi_train.npz")
BI_FEATURE_TEST = os.path.join(FEATURE_DIR, "bi_test.npz")
BI_STYLE_NORM = os.path.join(FEATURE_DIR, "bi_style_norm.npz")
BI_MAX_PER_CLASS = 1600         # 每种语言、每个类别最多取多少条（扩容翻倍）
BI_STYLE_DIM = 8                # 中英通用的 8 维风格统计特征

os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
