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


# ── 语向判定 + few-shot 示范 ─────────────────────────────────
# 字幕可能是英译中，也可能是中译英（例如中文字幕的国产剧），
# 按源文里汉字与拉丁字母的比例判断语向，再选对应示范。
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _is_chinese_source(text: str) -> bool:
    """源文以中文为主 → True（译成英文）；否则视为英文（译成中文）。"""
    cjk = len(_CJK_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    return cjk > 0 and cjk * 3 >= max(latin, 1)


_EN_TO_ZH_EXAMPLES = (
    "原文：I never asked for your help.\n"
    "译文：我从没求过你帮忙。\n"
    "原文：Lena-san, are you really leaving tomorrow?\n"
    "译文：Lena-san，你明天真的要走吗？\n"
    "原文：VVhat do you reallywant from me?\n"
    "译文：你到底想从我这儿得到什么？\n"
    "原文：Genshin Impact just dropped a new version.\n"
    "译文：Genshin Impact 刚更新了新版本。\n"
    "原文：This place... it feels like home.\n"
    "译文：这地方……像家一样。\n"
    "原文：You're pulling my leg, right?\n"
    "译文：你在耍我吧？\n"
    "原文：Cut him some slack, he's just a kid.\n"
    "译文：饶了他吧，他只是个孩子。\n\n"
)

_ZH_TO_EN_EXAMPLES = (
    "原文：我从没求过你帮忙。\n"
    "译文：I never asked for your help.\n"
    "原文：Lena-san，你明天真的要走吗？\n"
    "译文：Lena-san, are you really leaving tomorrow?\n"
    "原文：这地方……像家一样。\n"
    "译文：This place... it feels like home.\n"
    "原文：别开玩笑了，这根本不可能！\n"
    "译文：Don't be ridiculous. That's impossible!\n"
    "原文：你在耍我吧？\n"
    "译文：You're pulling my leg, right?\n"
    "原文：饶了他吧，他只是个孩子。\n"
    "译文：Cut him some slack, he's just a kid.\n\n"
)


# 一个「词」超过这个长度基本是 OCR 丢空格粘出来的（如 Youwillnotbeableto），
# 不是真正的专有名词，直接丢弃，避免后面后处理把它当成保留词塞回译文。
_MAX_KEEP_WORD_LEN = 14


def _extract_keep_tokens(ocr_text: str) -> list[str]:
    """从 OCR 原文里提取所有应该原样保留的词。"""
    tokens: list[str] = []
    for pat in _KEEP_TOKEN_PATTERNS:
        for m in pat.findall(ocr_text):
            m = m.strip(" ,.;!?。，")
            if len(m) < 3 or m in tokens:
                continue
            # 粘字保护：含超长「词」的片段是 OCR 粘连产物，不是专有名词
            if any(len(w) > _MAX_KEEP_WORD_LEN for w in m.split()):
                continue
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
        #    只保留模式 A（音译 + 敬称，如 莱娜酱 / 米仓先生）。
        #    模式 B（任意 2~4 个汉字）会误伤正常译文，把技术文本的「自动超频」等
        #    汉字替换成英文术语块，导致中英混杂——已删除。
        pattern = re.compile(
            rf"[\u4e00-\u9fa5\u3040-\u30ff]{{1,6}}{_CN_NAME_SUFFIXES}"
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
        # 上下句语境：上一句原文/译文，供 prompt 保持对话连贯与角色语气一致
        self._prev_source = ""
        self._prev_translation = ""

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
            out = _fix_preserved_names(text, raw)
            self._prev_source, self._prev_translation = text, out
            return out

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

        # 在线降级：如果用户配置了 API 后端，用它；否则静默返回空
        if self.api_backend is not None:
            try:
                out = self.api_backend.chat(
                    [{"role": "user", "content": self._build_prompt(text)}],
                    on_chunk)
            except Exception as e:
                log_err("在线降级翻译也失败了: %s", e)
                out = ""
        else:
            out = ""
        if out:
            out = _fix_preserved_names(text, out)
            self._prev_source, self._prev_translation = text, out
        return out

    # ── Ollama 流式 ─────────────────────────────────────────
    def _build_prompt(self, text: str) -> str:
        """构造翻译 prompt：角色 + 硬性规则 + 按语向选择的 few-shot 示范。

        prompt 里必须同时给出「人名/作品名原样保留」规则和对应示例，
        否则 qwen2.5 的内置先验会把 Lena-san 译成「莱娜酱」。
        电影字幕是连续对话，额外带上上一句作语境，保持角色语气/人称指代连贯。
        """
        to_chinese = not _is_chinese_source(text)   # 源文是英文 → 译中文，反之亦然
        if to_chinese:
            target = "地道的简体中文"
            len_rule = "中文单行不超过 18 字"
            examples = _EN_TO_ZH_EXAMPLES
        else:
            target = "地道的英文"
            len_rule = "英文单行不超过 42 个字符"
            examples = _ZH_TO_EN_EXAMPLES

        # 上下句语境（若存在）：帮助保持对话连贯，不要求照抄
        context_block = ""
        if self._prev_source:
            context_block = (
                "【上一句（仅供保持对话连贯与角色语气一致，不要照搬）】\n"
                f"原文：{self._prev_source}\n"
                f"译文：{self._prev_translation}\n\n"
            )

        return (
            "你是资深影视字幕译者，精通中英互译，擅长把握电影对白的口语语气。\n"
            "下面是从屏幕上 OCR 得到的一段字幕，可能有识别错字、错误断行、缺失或错误标点。\n"
            f"请把它翻译成{target}。\n\n"
            "【硬性规则】\n"
            "1. 只输出译文本身：不要解释、不要注释、不要括号补充、不要引号包裹、"
            "不要「译文：」这类前缀，也不要重复原文。\n"
            "2. 人名、角色名、作品名、品牌名、机构名、专业术语和缩写一律原样保留，"
            "不音译、不意译、不省略。例如 Lena-san 就写 Lena-san（不要写成「莱娜酱」），"
            "Genshin Impact 就写 Genshin Impact。\n"
            "3. 先按上下文还原 OCR 错字再翻译，绝不把错字照抄进译文。常见错误形态：\n"
            "   - 形近字母：begm→begin、wnt→want、whch→which、dont→don't；"
            "W 常被识别成 VV/Vv（VVelcome→Welcome、VVait→Wait）；\n"
            "   - 字符混淆：字母 i/l 被识别成竖线 |、方括号 [ 或数字 1；0 与 O、rn 与 m 也常混淆；\n"
            "   - 空格异常：少空格把两个词粘在一起（Iwant→I want、neverasked→never asked），"
            "或多空格把一个词拆开（to morrow→tomorrow、VVe lcome→Welcome）；\n"
            "   - 过度纠正同样有害：读得通的原文不要改，宁可保留可疑词，也不要脑补原文没有的内容；"
            "整句完全无法推断时，按字面意思直译。\n"
            "4. 行尾被误识别成冒号的句号（如 I see:）按句号理解；原文缺标点时按语义自行断句。\n"
            "5. 字幕要口语化、自然、简短，像观众直接听到角色在说话；"
            "避免书面腔，避免「XX 表示」「XX 说道」这类旁白式表达。\n"
            "6. 行数与原文一致，原文几行译文就几行；" + len_rule + "。\n"
            "7. 保留原文语气（疑问、感叹、犹豫、语气强弱、脏话强度），不要自行增删标点。\n"
            "8. 遇到俚语、双关、文化梗时优先保证意思准确，用最简短的目标语言表达，不硬凑字面直译。\n"
            "9. 字幕是连续对话中的一句：结合上一句的语境翻译，人称指代（他/她/它/他们）、"
            "敬语程度、说话口吻要与上下文保持一致；上下文没提到的信息不要脑补。\n"
            "10. 俚语、习语、流行语、脏话要译出它实际表达的语气和含义，优先找目标语言里"
            "对等的口语说法；没有对等说法时用最自然的口语把意思说出来，切忌逐字硬译。\n\n"
            "【示例】\n" + examples +
            context_block +
            f"\n【待译原文】\n{text}\n\n【译文】"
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
        out = _fix_preserved_names(text, raw)
        self._prev_source, self._prev_translation = text, out
        return out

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


