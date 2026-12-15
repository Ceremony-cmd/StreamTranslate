"""全局配置：设备、OCR 语言、翻译模型。"""
import torch

# ── 设备 ──────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── OCR（EasyOCR）────────────────────────────────────────────
# 日语模式：easyocr 的日文模型只允许和英文组合
# 注意：中日文不能共用同一个模型，需要中文请改成 ["ch_sim", "en"]
OCR_LANGS = ["ja", "en"]

# 置信度过滤阈值（0-1）；低于此值的碎片会被丢掉
# 如果 OCR 漏字多就调低到 0.3，噪音多就调到 0.6~0.7
OCR_CONF_THRESHOLD = 0.5

# ── 翻译（Ollama）────────────────────────────────────────────
OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:7b"   # 本地模型名，部署后 ollama pull qwen2.5:7b
