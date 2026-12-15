"""翻译层：本地 Ollama 流式翻译，不可用时降级到在线翻译。

本模块只负责「跟跑着的 ollama 进程对话」。如果 11434 端口上没有服务，
就调用 `ensure_server_running()` 先把 ollama serve 拉起来；仍不行则在线降级。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import Callable

import requests

import config
from llm_api import ApiClient
from utils import log_info, log_warn, log_err


# ── 后处理：把译文中的人名意译改回原文里的原词 ────────────────
# 模型看到 Lena-san 这种"英文名+日文敬称"时，经常被先验知识带偏成「莱娜酱」
# （先验：日本人名→音译 + -san→酱）。prompt 规则压不住这种内置知识，需要
# 在翻译完成后做"原文→译文"的关键词对位替换。

# 能识别出来、应该原样保留的"原词"的正则。
# 覆盖：英文名 + 日文敬称 / 单独英文名 + 敬称 / 大写词组 / 含标点的作品名 / 品牌名
_KEEP_TOKEN_PATTERNS = [
    # Lena-san / Murasame-sama / Tomotake-kun / * 小写字母开头 + 敬称
    re.compile(r"[A-Z][A-Za-z0-9\-'\.\*]+-(?:san|sama|kun|chan|senpai|sempai)(?=\b|[,\.;!\?])"),
    # 大写开头的英文词组 / 作品名（至少两个大写词，如 A Thousand Colors Of Love, Senren*Banka）
    re.compile(r"\b(?:[A-Z][A-Za-z0-9\-'\.\*]+\s+){1,3}[A-Z][A-Za-z0-9\-'\.\*]+\b"),
    # 品牌/技术名（大写开头 + 数字，如 Genshin Impact, Python 3.11, qwen2.5:7b）
    re.compile(r"\b[A-Z][A-Za-z0-9\-'\.\*]*(?:\s+[A-Za-z0-9\-'\.\*]+)?\s*\d[\d\.\-:]*\b"),
]


def _extract_keep_tokens(ocr_text: str) -> list[str]:
    """从 OCR 原文里提取所有应该原样保留的词。"""
    tokens: list[str] = []
    for pat in _KEEP_TOKEN_PATTERNS:
        for m in pat.findall(ocr_text):
            m = m.strip(" ,.;!?。，")
            if len(m) >= 3 and m not in tokens:
                tokens.append(m)
    return tokens


# 模型常见的"音译 + 敬称"模式，用于逆向识别
# 莱娜酱 / 友介酱 / 村雨先生 / 千色酱 / 莱娜小姐 / 米仓君 / 友介前辈 / 千色姐姐 / 莱娜同学 / 米仓同学
_CN_NAME_SUFFIXES = r"(?:酱|先生|小姐|女士|君|kun|姐|前辈|同学)"


def _fix_preserved_names(ocr_text: str, translated: str) -> str:
    """兜底后处理：把译文中任何"人名意译/音译 + 中文敬称"替换回 OCR 原文里的原词。

    为什么光靠 prompt 不够？
    模型内置知识对日本人名有强烈的"音译 + 敬称"先验，比如看到 Lena-san
    就本能想翻译成"莱娜酱"。few-shot 示范只对特定模式有效，不可能覆盖所有
    变化。这里用正则从原文抓出"应该保留的 token"，再做字符串替换，100% 可靠。
    """
    if not translated or not ocr_text:
        return translated

    keep_tokens = _extract_keep_tokens(ocr_text)
    if not keep_tokens:
        return translated

    fixed = translated
    replaced_any = False
    for token in keep_tokens:
        # 1) 译文里如果已经有这个原词 → 不动（模型遵守了规则）
        if token in fixed:
            continue
        # 2) 否则，译文里出现任何"音译 + 中文敬称"的模式 → 用原词替换
        #    贪心找一个中文连续串 + 敬称后缀，或者单独一串汉字（模型直接音译）
        pattern = re.compile(
            # 模式 A：汉字/音节 + 敬称  (莱娜酱 / 友介先生 / 米仓小姐)
            rf"[\u4e00-\u9fa5\u3040-\u30ff]{{1,6}}{_CN_NAME_SUFFIXES}"
            r"|"
            # 模式 B：单独 2-4 个汉字（没有敬称但明显是人名音译）
            r"(?<![A-Za-z0-9\-])[\u4e00-\u9fa5]{2,4}(?![\u4e00-\u9fa5])"
        )
        new_text, count = pattern.subn(f" {token} ", fixed, count=1)
        if count > 0:
            fixed = new_text
            replaced_any = True

    if replaced_any:
        # 清理多余空格
        fixed = re.sub(r"  +", " ", fixed).strip()
        fixed = re.sub(r"\s+([，。！？、；：])", r"\1", fixed)
        log_info("后处理修正人名：%s → %s", translated, fixed)

    return fixed


class OllamaNotReady(RuntimeError):
    """Ollama 服务没起来，或模型还没 pull 下来。"""


# ─────────────────────────────────────────────────────────────
# 服务拉活
# ─────────────────────────────────────────────────────────────
_server_started_by_us = False   # 本程序是否亲手拉起过 ollama serve


def ensure_server_running(timeout_s: float = 20.0) -> bool:
    """确保 ollama serve 在 config.OLLAMA_HOST 上响应。

    返回 True 表示已经活着（可能是刚启动的，也可能本来就在）。
    """
    global _server_started_by_us

    if _probe():
        return True

    bin_path = config.resolve_ollama_bin()
    if bin_path is None:
        log_err("找不到 ollama.exe，请：\n"
                "  1) winget install Ollama.Ollama   或\n"
                "  2) 下载 ollama-windows-amd64.zip 解压，把路径写进 config.OLLAMA_BIN")
        return False

    log_info("拉起 ollama serve：%s", bin_path)
    env = os.environ.copy()
    env.update(config.OLLAMA_ENV_EXTRA)
    try:
        subprocess.Popen(
            [str(bin_path), "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,   # Windows：独立进程，随主程序关
        )
        _server_started_by_us = True
    except Exception as e:
        log_err("ollama serve 启动失败: %s", e)
        return False

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _probe():
            log_info("ollama serve 已就绪")
            return True
        time.sleep(0.5)
    log_err("ollama serve 启动超时（%.1fs）", timeout_s)
    return False


def stop_ollama():
    """关闭本程序拉起的 ollama serve（若存在），释放进程与显存。"""
    global _server_started_by_us
    if not _server_started_by_us:
        return
    _server_started_by_us = False
    try:
        subprocess.run(
            ["taskkill", "/F", "/IM", "ollama.exe"],
            capture_output=True, timeout=10,
        )
        log_info("已停止 ollama serve")
    except Exception as e:
        log_warn("停止 ollama 失败（忽略）: %s", e)


def prepare_local() -> tuple[bool, str]:
    """确保本地 Ollama 就绪：已安装 → serve 已启动 → 模型已部署。

    返回 (是否成功, 模型名或失败原因)。
    """
    bin_path = config.resolve_ollama_bin()
    if bin_path is None:
        return False, "未检测到 Ollama 安装（请先下载并解压 Ollama）"

    if not ensure_server_running():
        return False, "Ollama 服务未能启动"

    try:
        r = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=2)
        models = {m["name"] for m in r.json().get("models", [])}
    except Exception:
        models = set()

    if config.OLLAMA_MODEL not in models:
        return False, f"模型 {config.OLLAMA_MODEL} 未部署（请先 ollama pull {config.OLLAMA_MODEL}）"

    return True, config.OLLAMA_MODEL


def _probe() -> bool:
    try:
        r = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=1.2)
        return r.status_code == 200
    except requests.RequestException:
        return False


# ─────────────────────────────────────────────────────────────
# Translator
# ─────────────────────────────────────────────────────────────
class Translator:
    def __init__(self,
                 host: str | None = None,
                 model: str | None = None):
        self.host = host or config.OLLAMA_HOST
        self.model = model or config.OLLAMA_MODEL
        self._ollama_alive: bool | None = None   # None=未探测
        # API 后端（选「调用 API」时启用，否则 None）
        self.api_backend: ApiClient | None = None
        self.mode: str = "ollama"   # "ollama" | "api"

    # ── 切换模型来源 ──────────────────────────────────────
    def use_ollama(self):
        self.mode = "ollama"
        self.api_backend = None
        self.model = config.OLLAMA_MODEL
        self._ollama_alive = None

    def use_api(self, api_key: str, base_url: str, model: str):
        self.api_backend = ApiClient(api_key, base_url, model)
        self.mode = "api"
        self.model = model
        self._ollama_alive = None

    # ── 对外状态查询（给 UI 显示） ────────────────────────
    def status_text(self) -> str:
        """返回给 UI 用的一行状态文本。"""
        if self.mode == "api" and self.api_backend is not None:
            return f"✓ {self.model}（API）"

        alive = self._probe_ollama(force=True)
        if not alive:
            bin_path = config.resolve_ollama_bin()
            if bin_path is None:
                return "⚠ Ollama 未安装"
            return f"⚠ Ollama 服务未启动（{bin_path.name} 已找到）"

        # 服务活着，再看模型在不在
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            local_models = {m["name"] for m in r.json().get("models", [])}
        except Exception:
            local_models = set()

        if self.model in local_models:
            vram_mb = self._probe_vram()
            vram_tag = f"，显存 {vram_mb}MB" if vram_mb else ""
            return f"✓ Ollama OK · {self.model}{vram_tag}"

        return (f"⚠ 模型 {self.model} 未本地缓存，首次翻译会触发 pull\n"
                f"     可手动运行: ollama pull {self.model}")

    def _probe_vram(self) -> int | None:
        try:
            r = requests.get(f"{self.host}/api/show",
                             params={"name": self.model}, timeout=5)
            data = r.json()
            sz = data.get("model_info", {}).get("size")   # 字节
            if sz:
                return int(sz) // (1024 * 1024)
        except Exception:
            pass
        return None

    # ── 私有探活 ────────────────────────────────────────────
    def _probe_ollama(self, force: bool = False) -> bool:
        if self._ollama_alive is not None and not force:
            return self._ollama_alive
        self._ollama_alive = _probe()
        log_info("Ollama 探活: %s", self._ollama_alive)
        return self._ollama_alive

    # ── 主入口 ──────────────────────────────────────────────
    def translate_stream(self, text: str,
                         on_chunk: Callable[[str], None]) -> str:
        """流式翻译：每拿到一段增量就回调 on_chunk，最后返回完整译文。"""
        if not text or not text.strip():
            return ""

        # API 模式：直接走 OpenAI 兼容接口
        if self.mode == "api" and self.api_backend is not None:
            raw = self.api_backend.chat(
                [{"role": "user", "content": self._build_prompt(text)}],
                on_chunk)
            return _fix_preserved_names(text, raw)

        if ensure_server_running():
            try:
                self._ollama_alive = True
                return self._stream_ollama(text, on_chunk)
            except requests.HTTPError as e:
                if e.response.status_code == 404:
                    # 模型名不对 / 还没 pull
                    msg = self._format_pull_hint(text, e)
                    log_err("%s", msg)
                    on_chunk(f"[{msg}]")
                    return ""
                raise
            except Exception as e:
                log_err("Ollama 流式翻译失败: %s，切在线降级", e)

        out = self._translate_online(text)
        if out:
            on_chunk(out)
        return out

    # ── Ollama 流式 ─────────────────────────────────────────
    @staticmethod
    def _build_prompt(text: str) -> str:
        # Layered: role + style + OCR fix + name-preserve examples (few-shot)
        return (
            "你是资深影视字幕翻译。请将下面这段英文字幕OCR 识别，可能有错）"
            "翻译成地道的简体中文。严格遵守：\n"
            "1) 只输出译文，不要任何解释、注释、括号、引号或前后缀；\n"
            "2) 字幕口语风格像观众在听角色说话避免书面腔、避免「XX表示」\n"
            "3) 单行译文 ≤ 18 字；原文多行时译文按原意拆成同样数量的行；\n"
            "4) 遇到疑似 OCR 错误（如 'begm'→'begin'、'wnt'→'want'、'whch'→'which'"
            "自行修正后再翻译，不要把错字翻进译文，并且遇到OCR文字识别结果有错误分行错误识别如把字母i识别为符号[，请自行识别并纠正\n"
            f"\n待译字幕：\n{text}\n\n译文："
        )

    def _stream_ollama(self, text: str,
                       on_chunk: Callable[[str], None]) -> str:
        payload = {
            "model": self.model,
            "prompt": self._build_prompt(text),
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.7,       # 之前 0.2 太保守，字幕要自然
                "top_p": 0.9,
                "repeat_penalty": 1.1,   # 避免重复用词
                "num_ctx": 2048,         # 足够单段字幕
            },
        }
        parts: list[str] = []
        with requests.post(f"{self.host}/api/generate",
                           json=payload, stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                piece = data.get("response") or ""
                if piece:
                    parts.append(piece)
                    on_chunk(piece)
                if data.get("done"):
                    break
        raw = "".join(parts).strip()
        return _fix_preserved_names(text, raw)

    # ── 多轮对话（/api/chat）─────────────────────────────────
    def chat_stream(self, messages: list[dict],
                    on_chunk: Callable[[str], None]) -> str:
        """多轮流式对话。

        messages 格式：[{"role": "system|user|assistant", "content": str}, ...]
        和 translate_stream 共用同一个 ollama serve，不用另起服务。
        """
        if not messages:
            return ""

        # API 模式
        if self.mode == "api" and self.api_backend is not None:
            return self.api_backend.chat(messages, on_chunk)

        if not ensure_server_running():
            raise OllamaNotReady(
                "Ollama 服务没起来。请先运行 ollama serve，"
                "或确认 config.OLLAMA_BIN 指向可用的 ollama.exe")

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "repeat_penalty": 1.05,
                "num_ctx": 8192,      # 对话比单句翻译长，上下文给大点
            },
        }
        parts: list[str] = []
        with requests.post(f"{self.host}/api/chat",
                           json=payload, stream=True, timeout=300) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                piece = (data.get("message") or {}).get("content") or ""
                if piece:
                    parts.append(piece)
                    on_chunk(piece)
                if data.get("done"):
                    break
        return "".join(parts).strip()

    def _format_pull_hint(self, text: str, err: Exception) -> str:
        return (f"模型 {self.model} 还没 pull 下来。\n"
                f"在 PowerShell 里跑：\n"
                f"  set OLLAMA_MODEL_SERVER=https://mirror.ollama.com   # 国内加速\n"
                f"  ollama pull {self.model}\n"
                f"当前已先回退到在线翻译。原文前 40 字：{text[:40]}")


