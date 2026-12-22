"""
把 DINOv3 官方 .pth 权重转成 transformers 能直接读的 model.safetensors。

背景：Meta 官方 facebook/dinov3-vits16-pretrain-lvd1689m 在 HuggingFace 上是 gated
（需要申请授权），镜像下载返回 403。但同样的权重有公开的第三方复刻
`xysun917/dinov3-vits16`（.pth 官方格式，非 gated），配置来自
`onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX`（transformers 格式 config）。

本脚本做键名映射：
    cls_token / storage_tokens / patch_embed.proj   -> embeddings.*
    blocks.i.attn.qkv (合并)                        -> layer.i.attention.q/k/v_proj
    blocks.i.attn.proj                              -> layer.i.attention.o_proj
    blocks.i.ls1/ls2.gamma                          -> layer.i.layer_scale1/2.lambda1
    blocks.i.mlp.fc1/fc2                            -> layer.i.mlp.up_proj/down_proj
    norm                                           -> norm

产出：weights/dinov3-vits16/model.safetensors
运行：python convert_weights.py
"""
import os
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel

import config as C

PTH = os.path.join(C.LOCAL_MODEL_DIR, "dinov3_vits16.pth")
OUT = os.path.join(C.LOCAL_MODEL_DIR, "model.safetensors")
D = 384


def convert(sd):
    out = {}
    out["embeddings.cls_token"] = sd["cls_token"]
    out["embeddings.register_tokens"] = sd["storage_tokens"]
    out["embeddings.mask_token"] = sd["mask_token"].unsqueeze(0)
    out["embeddings.patch_embeddings.weight"] = sd["patch_embed.proj.weight"]
    out["embeddings.patch_embeddings.bias"] = sd["patch_embed.proj.bias"]
    out["norm.weight"] = sd["norm.weight"]
    out["norm.bias"] = sd["norm.bias"]

    for i in range(12):
        p, q = f"blocks.{i}.", f"layer.{i}."
        g = lambda k: sd[p + k]
        out[q + "norm1.weight"] = g("norm1.weight")
        out[q + "norm1.bias"] = g("norm1.bias")
        out[q + "norm2.weight"] = g("norm2.weight")
        out[q + "norm2.bias"] = g("norm2.bias")

        # 官方把 q/k/v 拼在一个矩阵里，顺序 q, k, v
        w = g("attn.qkv.weight")
        b = g("attn.qkv.bias")
        for name, j in [("q_proj", 0), ("k_proj", 1), ("v_proj", 2)]:
            sl = slice(j * D, (j + 1) * D)
            out[q + f"attention.{name}.weight"] = w[sl].contiguous()
            if name != "k_proj":      # config 里 key_bias=false
                out[q + f"attention.{name}.bias"] = b[sl].contiguous()

        out[q + "attention.o_proj.weight"] = g("attn.proj.weight")
        out[q + "attention.o_proj.bias"] = g("attn.proj.bias")
        out[q + "layer_scale1.lambda1"] = g("ls1.gamma")
        out[q + "layer_scale2.lambda1"] = g("ls2.gamma")
        out[q + "mlp.up_proj.weight"] = g("mlp.fc1.weight")
        out[q + "mlp.up_proj.bias"] = g("mlp.fc1.bias")
        out[q + "mlp.down_proj.weight"] = g("mlp.fc2.weight")
        out[q + "mlp.down_proj.bias"] = g("mlp.fc2.bias")
    return {k: v.float().contiguous() for k, v in out.items()}


def main():
    if not os.path.exists(PTH):
        print(f"[缺少] {PTH}，请先运行 python download_model.py")
        return
    sd = torch.load(PTH, map_location="cpu", weights_only=True)
    print(f"读到官方权重 {len(sd)} 个张量")
    mapped = convert(sd)
    print(f"映射后 {len(mapped)} 个张量")

    cfg = AutoConfig.from_pretrained(C.LOCAL_MODEL_DIR)
    model = AutoModel.from_config(cfg)
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    print(f"缺失 {len(missing)} 个: {missing[:6]}")
    print(f"多余 {len(unexpected)} 个: {unexpected[:6]}")
    if missing:
        print("[警告] 有缺失参数，模型会用随机初始化补全，特征不可用！")

    save_file(mapped, OUT)
    print(f"已保存 {OUT} ({os.path.getsize(OUT)/1e6:.1f} MB)")

    # 端到端验证：真的能用 from_pretrained 加载并前向
    m = AutoModel.from_pretrained(C.LOCAL_MODEL_DIR, output_hidden_states=True).eval()
    x = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        h = m(x).hidden_states
    print(f"验证通过：{len(h)} 层 hidden states，最后一层 cls 向量 {tuple(h[-1][:,0].shape)}")


if __name__ == "__main__":
    main()
