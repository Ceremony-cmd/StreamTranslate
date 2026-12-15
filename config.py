"""全局配置：设备、OCR 语言、翻译模型、模型来源。"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

# ── 设备 ──────────────────────────────────────────────────────
# torch 可能不存在（比如 rapidocr-onnxruntime 版不依赖 torch），延迟探测
def _detect_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"

DEVICE = _detect_device()

# ── OCR（EasyOCR）────────────────────────────────────────────
# 英文字幕：只跑英语模型，最快最准
# 需要中文改 ["ch_sim", "en"]，需要日文改 ["ja", "en"]
OCR_LANGS = ["en"]

# 置信度过滤阈值（0-1）；低于此值的碎片会被丢掉
# 如果 OCR 漏字多就调低到 0.3，噪音多就调到 0.6~0.7
OCR_CONF_THRESHOLD = 0.35

# 是否做图像预处理（灰度 + CLAHE + 小图放大），能明显提升低分辨率字幕识别率
OCR_PREPROCESS = True

# ── 跨帧投票（电影字幕在运动背景下的识别稳定性）──────────────
# 同一句字幕静止多帧，运动背景会带来单帧抖动/模糊；连抓多帧做共识投票，
# 出现次数最多的文本才是正确结果。攒够共识才锁死输出，锁死后直到下一句前都不变。
OCR_VOTE_MIN_AGREEMENT = 1   # 1=首帧直出（最快）；越大越稳、越慢
OCR_VOTE_MAX_FRAMES = 4      # 本轮最多攒几帧就强制出结果（避免一直等不到共识）

# ── 翻译（Ollama 本地部署）───────────────────────────────────
OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:7b"   # 本地模型名，部署后 ollama pull qwen2.5:7b

# portable zip 解压出来的 ollama.exe 路径；正式 winget 安装则保持 None
OLLAMA_BIN: Path | None = None

# 启动 ollama serve 时额外注入的环境变量（国内镜像加速拉模型）
OLLAMA_ENV_EXTRA = {
    "OLLAMA_MODEL_SERVER": "https://mirror.ollama.com",
}

# ── 调用外部大模型 API（OpenAI 兼容 /chat/completions）───────
API_BASE_URL = "https://api.deepseek.com"
API_MODEL = "deepseek-chat"


def resolve_ollama_bin() -> Path | None:
    """按 OLLAMA_BIN → 当前项目目录 → PATH → 常见安装目录 依次找 ollama.exe。

    当前项目目录的扫描深度为 2 层（避免遍历整个磁盘）：
      <项目根>/ollama.exe
      <项目根>/ollama/ollama.exe
    """
    if OLLAMA_BIN is not None:
        p = Path(OLLAMA_BIN)
        if p.exists():
            return p

    here = Path(__file__).resolve().parent
    project_candidates = [
        here / "ollama.exe",
        here / "ollama" / "ollama.exe",
        here.parent / "ollama.exe",
        here.parent / "ollama" / "ollama.exe",
    ]
    for c in project_candidates:
        if c.exists():
            return c

    which = shutil.which("ollama")
    if which:
        return Path(which)

    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Ollama" / "ollama.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None
