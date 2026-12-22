"""
本地演示前端的后端（Python 标准库，无需额外装包）。

启动： python webapp/server.py
然后浏览器打开 http://127.0.0.1:8000

提供的接口：
  GET  /                 首页 HTML
  GET  /api/info           图片侧模型与数据信息
  GET  /api/summary        图片侧消融汇总（读 results/消融汇总.csv）
  GET  /api/samples        图片侧测试集示例图列表
  GET  /api/text_info      英文侧（保留）模型与数据信息
  GET  /api/text_summary   英文侧（保留）消融汇总
  GET  /api/text_samples   英文侧（保留）测试文本示例
  GET  /api/bi_info        中英双语模型信息（含分语言准确率）
  GET  /api/bi_summary     双语消融汇总（读 results/双语_消融汇总.csv）
  GET  /api/bi_dim         语义维度对照消融（读 results/双语_维度消融.csv）
  GET  /api/bi_samples     双语测试文本示例（中英各若干条）
  GET  /img/<name>         results/ 下的结果图（白名单，防目录穿越）
  GET  /sample/<name>      data/test/ 下的示例图
  POST /api/predict        上传图片或指定示例图，返回真假概率
  POST /api/predict_text   输入一段文字，返回人写/AI 生成概率

图片侧推理复用 predict_one.build() 的 DINOv3 冻结骨干 + results/mlp_head.pt。
文字侧推理已切换为 bilingual_predict：Qwen3-Embedding-0.6B 冻结骨干
+ results/双语_mlp_head.pt（392 维：384 语义 + 8 风格），**支持中文、英文**；
英文单语版 results/文字_mlp_head.pt 与 text_predict.py 仍完整保留。
"""
import os
import sys
import io
import csv
import json
import time
import base64
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import config as C
from predict_one import build

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8000

print("加载模型中 ...", flush=True)
PROC, BACKBONE, HEAD = build()
print("模型就绪\n", flush=True)

IMAGES = ["训练曲线.png", "消融汇总.png", "模型对比.png",
          "评测_MLP分类头.png", "评测_逻辑回归基线.png",
          "文字_训练曲线.png", "文字_消融汇总.png", "文字_模型对比.png",
          "文字_评测_MLP分类头.png", "文字_评测_逻辑回归基线.png",
          "双语_训练曲线.png", "双语_消融汇总.png", "双语_模型对比.png",
          "双语_评测_MLP分类头.png", "双语_评测_逻辑回归基线.png",
          "双语_维度消融.png"]


def infer_pil(img):
    import torch
    from PIL import Image
    img = img.convert("RGB").resize((C.IMAGE_SIZE, C.IMAGE_SIZE))
    inputs = PROC(images=img, return_tensors="pt").to(C.DEVICE)
    with torch.no_grad():
        hs = BACKBONE(**inputs).hidden_states
        feat = hs[-1][:, 0].float().cpu()
        prob = torch.softmax(HEAD(feat), 1).numpy()[0]
    return float(prob[0]), float(prob[1])


def list_samples():
    out = []
    base = os.path.join(C.DATA_ROOT, "test")
    for lab, folder in [(0, "0_real"), (1, "1_fake")]:
        d = os.path.join(base, folder)
        if not os.path.isdir(d):
            continue
        fs = sorted(f for f in os.listdir(d)
                    if f.lower().endswith((".jpg", ".jpeg", ".png")))[:12]
        for f in fs:
            out.append({"name": f"{folder}/{f}", "label": "真实照片" if lab == 0 else "AI 生成"})
    return out


def read_summary():
    p = os.path.join(C.RESULT_DIR, "消融汇总.csv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_text_summary():
    p = os.path.join(C.RESULT_DIR, C.TEXT_RESULT_PREFIX + "消融汇总.csv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_bi_dim():
    p = os.path.join(C.RESULT_DIR, C.BI_RESULT_PREFIX + "维度消融.csv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_bi_summary():
    p = os.path.join(C.RESULT_DIR, C.BI_RESULT_PREFIX + "消融汇总.csv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def bi_samples():
    """双语测试集示例：中英文、人写/AI 各取若干条"""
    import numpy as np
    p = C.BI_FEATURE_TEST
    if not os.path.exists(p):
        return []
    d = np.load(p, allow_pickle=True)
    texts, y, langs, groups = list(d["texts"]), d["y"], d["langs"], d["groups"]
    out = []
    for lg in ("zh", "en"):
        for lab, name in [(0, "人写"), (1, "AI 生成")]:
            idx = np.where((langs == lg) & (y == lab))[0][:4]
            for i in idx:
                out.append({"text": str(texts[i]), "label": name,
                            "generator": str(groups[i]), "language": lg, "id": int(i)})
    return out


def text_samples():
    """从文字侧测试集特征里取若干条原文，做现场演示的示例"""
    import numpy as np
    p = C.TEXT_FEATURE_TEST
    if not os.path.exists(p):
        return []
    d = np.load(p, allow_pickle=True)
    texts, y, groups = list(d["texts"]), d["y"], d["groups"]
    out = []
    for lab, name in [(0, "人写"), (1, "AI 生成")]:
        idx = np.where(y == lab)[0][:5]
        for i in idx:
            out.append({"text": str(texts[i]), "label": name,
                        "generator": str(groups[i]), "id": int(i)})
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code=200):
        self.send(code, json.dumps(obj, ensure_ascii=False))

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        path = urllib.parse.unquote(path)
        if path in ("/", "/index.html"):
            p = os.path.join(HERE, "index.html")
            with open(p, "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/info":
            rows = read_summary()
            def val(tag, key, default):
                for r in rows:
                    if r.get("实验") == tag:
                        try:
                            return float(r[key])
                        except (KeyError, ValueError):
                            pass
                return default
            self.json({
                "backbone": "DINOv3 ViT-S/16（Meta 2025.8，冻结）",
                "head": "MLP 分类头 384→128→2",
                "params": 49538,
                "train_data": "Tiny-GenImage（2023 代老生成器）1600 张",
                "test_data": "Mirage-Test（2025.11 新生成器）514 张",
                "split": "训练 1268 / 验证 423 / 测试 423",
                "baseline": val("A-仅最后一层", "accuracy", 0.8180),
                "improved": val("A-多层特征融合", "accuracy", 0.8534),
                "baseline_auc": val("A-仅最后一层", "AUC", 0.8952),
                "improved_auc": val("A-多层特征融合", "AUC", 0.9423),
            })
        elif path == "/api/summary":
            self.json(read_summary())
        elif path == "/api/samples":
            self.json(list_samples())
        elif path == "/api/text_summary":
            self.json(read_text_summary())
        elif path == "/api/text_samples":
            self.json(text_samples())
        elif path == "/api/bi_summary":
            self.json(read_bi_summary())
        elif path == "/api/bi_dim":
            self.json(read_bi_dim())
        elif path == "/api/bi_samples":
            self.json(bi_samples())
        elif path == "/api/bi_info":
            rows = read_bi_summary()
            def val(tag, key, default):
                for r in rows:
                    if r.get("实验") == tag:
                        try:
                            return float(r[key])
                        except (KeyError, ValueError):
                            pass
                return default
            zh_acc = en_acc = 0.0
            try:
                p = os.path.join(C.RESULT_DIR, C.BI_RESULT_PREFIX + "分语言准确率.csv")
                with open(p, encoding="utf-8-sig", newline="") as f:
                    for r in csv.DictReader(f):
                        if r["language"] == "中文":
                            zh_acc = float(r["accuracy"])
                        elif r["language"] == "英文":
                            en_acc = float(r["accuracy"])
            except Exception:
                pass
            import numpy as np
            n, xt = 0, ""
            try:
                tr = np.load(C.BI_FEATURE_TRAIN, allow_pickle=True)
                te = np.load(C.BI_FEATURE_TEST, allow_pickle=True)
                total = len(tr["y"]) + len(te["y"])
                n = int(total * 0.6)
                xt = f"训练 {n} / 验证 {int(total*0.2)} / 测试 {int(total*0.2)}"
            except Exception:
                xt = "训练/验证/测试 60/20/20"
            self.json({
                "backbone": "Qwen3-Embedding-0.6B（阿里 2025.6，冻结）",
                "head": "MLP 分类头 392→128→2（384 语义 + 8 风格）",
                "params": 50562,
                "languages": "中文、英文",
                "train_data": "Chinese AI Detection Dataset(2026) + Defactify_Text_Dataset(2025)",
                "split": xt,
                "baseline": val("A-仅语义特征", "accuracy", 0.0),
                "improved": val("A-语义加风格特征融合", "accuracy", 0.0),
                "baseline_auc": val("A-仅语义特征", "AUC", 0.0),
                "improved_auc": val("A-语义加风格特征融合", "AUC", 0.0),
                "zh_acc": zh_acc, "en_acc": en_acc,
            })
        elif path == "/api/text_info":
            rows = read_text_summary()
            def val(tag, key, default):
                for r in rows:
                    if r.get("实验") == tag:
                        try:
                            return float(r[key])
                        except (KeyError, ValueError):
                            pass
                return default
            n, xt = 0, ""
            try:
                import numpy as np
                tr = np.load(C.TEXT_FEATURE_TRAIN, allow_pickle=True)
                te = np.load(C.TEXT_FEATURE_TEST, allow_pickle=True)
                total = len(tr["y"]) + len(te["y"])
                n = int(total * 0.6)
                xt = f"训练 {n} / 验证 {int(total*0.2)} / 测试 {int(total*0.2)}"
            except Exception:
                xt = "训练/验证/测试 60/20/20"
            self.json({
                "backbone": "Qwen3-Embedding-0.6B（阿里 2025.6，冻结）",
                "head": "MLP 分类头 384→128→2（独立训练的第二份权重）",
                "params": 49538,
                "train_data": "Defactify_Text_Dataset（2025，NYT 人写 + 6 个 LLM 生成）",
                "split": xt,
                "baseline": val("A-仅语义特征", "accuracy", 0.0),
                "improved": val("A-语义加风格特征融合", "accuracy", 0.0),
                "baseline_auc": val("A-仅语义特征", "AUC", 0.0),
                "improved_auc": val("A-语义加风格特征融合", "AUC", 0.0),
            })
        elif path.startswith("/img/"):
            name = path[len("/img/"):]
            if name not in IMAGES:
                return self.json({"error": "not allowed"}, 404)
            p = os.path.join(C.RESULT_DIR, name)
            if not os.path.exists(p):
                return self.json({"error": "missing"}, 404)
            with open(p, "rb") as f:
                self.send(200, f.read(), "image/png")
        elif path.startswith("/sample/"):
            rel = path[len("/sample/"):]
            p = os.path.normpath(os.path.join(C.DATA_ROOT, "test", rel))
            if not p.startswith(os.path.join(C.DATA_ROOT, "test")) or not os.path.exists(p):
                return self.json({"error": "missing"}, 404)
            with open(p, "rb") as f:
                self.send(200, f.read(), "image/jpeg")
        else:
            self.json({"error": "not found"}, 404)

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/predict_text":
            return self.predict_text()
        if path != "/api/predict":
            return self.json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            from PIL import Image
            t = time.time()
            if data.get("image"):
                raw = data["image"]
                if "," in raw:
                    raw = raw.split(",", 1)[1]
                img = Image.open(io.BytesIO(base64.b64decode(raw)))
                name = data.get("name", "上传图片")
            elif data.get("sample"):
                rel = data["sample"]
                p = os.path.normpath(os.path.join(C.DATA_ROOT, "test", rel))
                if not p.startswith(os.path.join(C.DATA_ROOT, "test")):
                    return self.json({"error": "bad path"}, 400)
                img = Image.open(p)
                name = rel
            else:
                return self.json({"error": "no image"}, 400)
            pr, pf = infer_pil(img)
            self.json({
                "name": name, "real": round(pr, 4), "fake": round(pf, 4),
                "pred": "AI 生成图" if pf > 0.5 else "真实照片",
                "elapsed": round(time.time() - t, 3),
            })
        except Exception as e:
            self.json({"error": f"{type(e).__name__}: {e}"}, 500)

    def predict_text(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            text = (data.get("text") or "").strip()
            if len(text) < 10:
                return self.json({"error": "文字太短，请至少输入 10 个字符"}, 400)
            from bilingual_predict import predict_text
            t = time.time()
            pr, pf = predict_text(text[:3000])
            self.json({
                "name": data.get("name", "输入的文字"),
                "real": round(pr, 4), "fake": round(pf, 4),
                "pred": "AI 生成" if pf > 0.5 else "人写",
                "elapsed": round(time.time() - t, 3),
                "first_load": time.time() - t > 5,
            })
        except Exception as e:
            self.json({"error": f"{type(e).__name__}: {e}"}, 500)


if __name__ == "__main__":
    print(f"演示界面： http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
