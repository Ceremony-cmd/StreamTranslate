"""图形界面入口 —— 极简版。

链路：框选区域 → 每 400ms 抓一次图 → OCR → Ollama 流式翻译 → 显示。
OCR / 翻译都跑在 QThread 里，GUI 不会卡。
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
from difflib import SequenceMatcher

# ── 关键：onnxruntime 必须在导入任何 PyQt5 模块之前加载 ──
# onnxruntime 的原生扩展 onnxruntime.capi._pybind_state 在 Qt 的 DLL 已经
# 加载之后再去 import，会在 Windows 上触发 Access Violation (0xC0000005)。
# RapidOCR 底层依赖 onnxruntime，所以这里抢先把它导入，让它的 DLL 先落地，
# 后面 OcrEngine 在后台线程里再 import rapidocr_onnxruntime 就不会崩。
try:
    import onnxruntime  # noqa: F401
except ImportError:
    onnxruntime = None  # 未装 RapidOCR 依赖时也能正常启动到界面

import mss
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal, QPoint
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QTextEdit, QCheckBox,
    QVBoxLayout, QHBoxLayout, QSplitter, QLabel, QSlider,
    QRadioButton, QFileDialog, QStyle, QStyleOptionSlider,
)
from PyQt5.QtGui import QFont, QIcon, QPainter, QPixmap

import config
from screen_capture import RegionSelector, Region, get_dpi_ratio
from ocr_engine import OcrEngine
from translator import Translator
from llm_api import ApiClient
from model_source import ModelSourcePanel
from utils import log_err


class ClickSlider(QSlider):
    """支持点击滑轨任意位置直接跳转取值，同时保留拖动操作。"""

    def __init__(self, orientation=Qt.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self._click_drag = False

    def _value_at(self, x: int) -> int:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
        handle = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
        span = groove.width() - handle.width()
        if span <= 0:
            return self.minimum()
        ratio = (x - groove.x() - handle.width() / 2.0) / span
        ratio = max(0.0, min(1.0, ratio))
        return int(round(self.minimum() + ratio * (self.maximum() - self.minimum())))

    def mousePressEvent(self, event):
        if (event.button() == Qt.LeftButton
                and self.maximum() > self.minimum()):
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            handle = self.style().subControlRect(
                QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
            if handle.contains(event.pos()):
                super().mousePressEvent(event)
            else:
                self.setValue(self._value_at(event.pos().x()))
                self._click_drag = True
                event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._click_drag:
            self.setValue(self._value_at(event.pos().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._click_drag:
            self._click_drag = False
            event.accept()
            return
        super().mouseReleaseEvent(event)


def icon_path() -> str | None:
    """定位应用图标：源码运行时取项目 resources/，打包后取 _MEIPASS/resources/。"""
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
    for name in ("app_new.ico", "app_icon.png", "app.ico"):
        p = os.path.join(base, "resources", name)
        if os.path.exists(p):
            return p
    return None


# ─────────────────────────────────────────────────────────────
# 设置持久化
# ─────────────────────────────────────────────────────────────
def _settings_path() -> str:
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    folder = os.path.join(base, "StreamTranslate")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "settings.json")


def load_settings() -> dict:
    try:
        with open(_settings_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_settings(data: dict) -> None:
    try:
        with open(_settings_path(), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log_err("保存设置失败: %s", e)


# ─────────────────────────────────────────────────────────────
# 结果层去抖：归一化精确匹配 + 编辑距离阈值
# ─────────────────────────────────────────────────────────────
# 帧差分只能过滤"整幅画面没变"的情况；只要背景有动态（视频/动画），
# OCR 每帧都会跑，同一个句子的结果会在空格数量、标点、个别字符上抖动，
# 导致界面闪烁并反复触发翻译。这里在拿到 OCR 文本后再做一层判定：
#   1) 归一化后完全一致 → 同一句，丢弃
#   2) 编辑距离 ≤ 15% 长度 → 同一句的抖动，丢弃
#   3) 一方包含另一方（字幕正在逐字出现/折行补全）→ 视为新内容，保留
_PUNCT_RE = re.compile(r"\s*([,.!?;:，。！？；：、…])\s*")
_TRIM_CHARS = " ,.!?;:，。！？；：、…\"'"


def _normalize_for_compare(text: str) -> str:
    """去掉空格/大小写/标点差异，只比较"实质文字"。"""
    t = text.strip().lower()
    t = _PUNCT_RE.sub(r"\1", t)     # 标点两侧空格抹平
    t = re.sub(r"\s+", "", t)       # 空格差异（中英混排抖动的主要来源）
    return t.strip(_TRIM_CHARS)


def _levenshtein(a: str, b: str) -> int:
    """编辑距离，用于判断两段文本是否只差一两个字符。"""
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _is_same_sentence(prev_norm: str, cur_norm: str,
                      dist_ratio: float = 0.15) -> bool:
    """归一化后的两段文本是否应当视为同一句（只抖动、无实质变化）。"""
    if not prev_norm or not cur_norm:
        return False
    if prev_norm == cur_norm:
        return True
    # 包含关系：字幕在逐字出现或折行补全 → 是有新内容，不能当成重复
    if cur_norm in prev_norm or prev_norm in cur_norm:
        return False
    limit = max(1, int(len(prev_norm) * dist_ratio))
    return _levenshtein(prev_norm, cur_norm) <= limit


class SubtitleStabilizer:
    """跨帧共识投票：把同一句字幕的多帧 OCR 结果做众数投票。

    电影字幕在运动背景下，单帧可能受运动模糊 / 画面闪烁 / 压缩伪影影响
    而识别出错；但同一句字幕静止不动，正确文本在连续多帧里出现次数最多，
    随机错误每帧都不同。攒到共识（或帧数用尽）才一次性锁死输出，
    锁死后直到下一句出现前都不再变化——既"识别正确一次"，又"保持不变"。

    滞回（hysteresis）：一旦某句锁死，后续 OCR 必须连续出现 ≥2 次
    不同的新句子才能真正解锁，避免"下一句刚锁好，下下一帧又被上一句
    的残留读回、瞬间解锁"的跳变现象。
    """

    # 解锁门槛：已锁定时，下一句至少需要多少票才能真正替换掉旧句
    _UNSET_BAR = 2

    def __init__(self, min_agreement: int | None = None,
                 max_frames: int | None = None):
        self.min_agreement = min_agreement or config.OCR_VOTE_MIN_AGREEMENT
        self.max_frames = max_frames or config.OCR_VOTE_MAX_FRAMES
        self.reset()

    def reset(self):
        self._locked_norm = ""
        self._locked_raw = ""
        self._votes: dict[str, list] = {}   # norm -> [raw, count, conf_sum]
        self._frames = 0

    def feed(self, raw: str, norm: str, conf: float) -> str | None:
        """喂入一帧 OCR 结果，返回 (锁定的文本 | None)。

        None 表示还没到输出时机：要么还在攒票，要么就是当前已锁定的同一句
        （含空格/标点抖动），此时调用方应保持上一句显示不变。
        """
        if self._locked_norm and _is_same_sentence(self._locked_norm, norm):
            return None   # 还是同一句（或它的抖动）→ 维持锁定，不重新投票

        entry = self._votes.get(norm)
        if entry is None:
            entry = [raw, 0, 0.0]
            self._votes[norm] = entry
        entry[1] += 1
        entry[2] += conf
        self._frames += 1

        # 票数优先，票数相同取平均置信度更高者（更可信）
        _best_norm, (_best_raw, cnt, _conf_sum) = max(
            self._votes.items(),
            key=lambda kv: (kv[1][1], kv[1][2] / kv[1][1]))

        # 滞回：已锁定时需要更高门槛才能换句，防止 OCR 偶尔读回上一句
        # 导致"跳变到上句再跳回来"。max_frames 兜底始终有效。
        bar = self._UNSET_BAR if self._locked_norm else self.min_agreement
        if cnt >= bar or self._frames >= self.max_frames:
            return self._settle()
        return None

    def force(self) -> str | None:
        """画面静止（帧差分跳过后续帧）时，把已攒的票强制结算。

        否则静态画面下帧差分从第 2 帧起全跳过 OCR，投票永远凑不满，
        第一帧已识别到的正确字幕会卡住不显示。
        """
        if self._locked_norm:
            return None   # 已锁定，无需重复输出
        return self._settle()

    def _settle(self) -> str | None:
        """把当前票数最多（票数相同取置信度更高）的那条锁死并返回。"""
        if not self._votes:
            return None
        best_norm, (best_raw, _cnt, _conf_sum) = max(
            self._votes.items(),
            key=lambda kv: (kv[1][1], kv[1][2] / kv[1][1]))
        self._locked_norm = best_norm
        self._locked_raw = best_raw
        self._votes.clear()
        self._frames = 0
        return best_raw


# ─────────────────────────────────────────────────────────────
# 两个后台 Worker
# ─────────────────────────────────────────────────────────────
class OcrWorker(QThread):
    done = pyqtSignal(str, float)   # (文本, 平均置信度)
    failed = pyqtSignal(str)

    def __init__(self, engine: OcrEngine, arr: np.ndarray):
        super().__init__()
        self.engine = engine
        self.arr = arr

    def run(self):
        try:
            text, conf = self.engine.extract_arr_with_conf(self.arr)
            self.done.emit(text or "(无文字)", conf)
        except Exception as e:
            log_err("OCR 崩: %s", e)
            self.failed.emit(str(e))


class TranslateWorker(QThread):
    chunk = pyqtSignal(str)     # 流式增量，边生成边刷新界面
    done = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, translator: Translator, text: str):
        super().__init__()
        self.translator = translator
        self.text = text

    def run(self):
        try:
            out = self.translator.translate_stream(self.text, self.chunk.emit)
            self.done.emit(out)
        except Exception as e:
            log_err("翻译崩: %s", e)
            self.failed.emit(str(e))


class LocalSetupWorker(QThread):
    """本地部署：搜本机 Ollama → 启动 → 校验模型，返回 (成功?, 模型名/原因)。"""
    done = pyqtSignal(bool, str)

    def run(self):
        try:
            import translator as _t
            ok, msg = _t.prepare_local()
            self.done.emit(ok, msg)
        except Exception as e:
            log_err("本地模型准备失败: %s", e)
            self.done.emit(False, str(e))


class ApiValidateWorker(QThread):
    """调用 API：用密钥打一次最小请求校验可用性，返回 (成功?, 模型名/原因)。"""
    done = pyqtSignal(bool, str)

    def __init__(self, api_key: str):
        super().__init__()
        self.api_key = api_key

    def run(self):
        try:
            c = ApiClient(self.api_key, config.API_BASE_URL, config.API_MODEL)
            ok, msg = c.validate()
            if ok:
                self.done.emit(True, config.API_MODEL)
            else:
                self.done.emit(False, msg)
        except Exception as e:
            log_err("API 校验失败: %s", e)
            self.done.emit(False, str(e))


# ─────────────────────────────────────────────────────────────
# 主窗口
# ─────────────────────────────────────────────────────────────
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("MainWindow")
        self.setWindowTitle("流式屏幕翻译器")
        icon = icon_path()
        if icon:
            self.setWindowIcon(QIcon(icon))
        self.resize(520, 800)
        self.setMinimumSize(420, 300)

        # ── 引擎 ──
        self.ocr = OcrEngine(langs=config.OCR_LANGS, device=config.DEVICE)
        self.translator = Translator(host=config.OLLAMA_HOST,
                                     model=config.OLLAMA_MODEL)

        # ── 运行时状态 ──
        self._region: Region | None = None
        self._selector: RegionSelector | None = None   # 显式保活
        self._ocr_worker: OcrWorker | None = None
        self._translate_worker: TranslateWorker | None = None
        self._float_mode = False
        self._dragging = False
        self._drag_offset = QPoint()
        self._local_worker = None         # 本地部署线程（关窗时等它结束）
        self._api_worker = None           # API 校验线程（关窗时等它结束）
        self._pending_api_key = ""        # 校验期间暂存的密钥

        self._last_ocr_text = ""          # 界面去抖：文本没变就不刷新
        self._last_ocr_norm = ""          # 结果层去抖：归一化后的上一句（判重基准）
        self._last_translated = ""        # 最近一次送去翻译的原文，避免重复调 LLM
        self._last_translated_norm = ""   # 上面那句的归一化形式（判重用）
        self._last_frame_hash: bytes | None = None   # 帧差分：背景没变就跳过 OCR
        self._diff_skip_count = 0                    # 连续帧差分跳过计数（到阈值强制跑一次）
        self._stabilizer = SubtitleStabilizer()      # 跨帧共识投票，识别一次正确并锁死
        self._pending_translate = ""      # 已确认待翻译的句子（worker 忙时下一帧重试）
        self._pending_arr: np.ndarray | None = None  # OCR Worker 忙时暂存的最新一帧（不丢）

        self._dpi_ratio = get_dpi_ratio()

        # ── 设置项（后端状态，从上次保存恢复）──
        saved = load_settings()
        try:
            self._float_opacity = max(20, min(100, int(saved.get("float_opacity", 85))))
        except Exception:
            self._float_opacity = 85
        try:
            self._content_opacity = max(0, min(100, int(saved.get("content_opacity", 100))))
        except Exception:
            self._content_opacity = 100
        self._titlebar_acrylic = bool(saved.get("titlebar_acrylic", False))
        theme = saved.get("theme", "light")
        self._theme = theme if theme in ("light", "dark") else "light"
        self._bg_path = saved.get("background", "") or ""
        self._bg_pixmap: QPixmap | None = None   # 自定义背景图
        if self._bg_path and os.path.exists(self._bg_path):
            pm = QPixmap(self._bg_path)
            if not pm.isNull():
                self._bg_pixmap = pm
        self._settings_open = False
        self._chat_before_settings = False

        self.setAttribute(Qt.WA_StyledBackground, True)
        self._build_ui()
        self._apply_content_opacity(self._content_opacity)
        self._apply_theme(self._theme)

    # ──────────────────────────────────────────────────────
    def _build_ui(self):
        # 顶部按钮行（顺序：框选/实时监控 → 停止 → 状态）
        # 合并"框选"和"实时监控"成一个 Checkable 按钮：
        #   - 未选中 → 文字"框选" → 点击进框选模式
        #   - 选中   → 文字"实时监控" → 框选完自动置为选中；再点一下关掉监控
        self.btn_select = QPushButton("框选")
        self.btn_select.setCheckable(True)
        self.btn_select.setMinimumWidth(72)   # 最小宽度够装 4 个中文字（实时监控）
        self.btn_select.setToolTip("进入框选模式；框选完自动进入实时监控")
        self.btn_select.clicked.connect(self.on_select_clicked)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setMinimumWidth(72)   # 与 btn_select 同最小宽度
        self.btn_stop.setEnabled(False)
        self.btn_stop.setToolTip("停止监控 / 取消框选 / 清空区域（一键三用）")
        self.btn_stop.clicked.connect(self.on_stop)

        self.btn_settings = QPushButton("设置")
        self.btn_settings.setCheckable(True)   # 选中 → 蓝底白字高亮（同实时监控）
        self.btn_settings.setMinimumWidth(72)
        self.btn_settings.setToolTip("打开设置页面")
        self.btn_settings.toggled.connect(self._on_settings_toggled)

        self.chk_chat = QCheckBox("对话框")
        self.chk_chat.setChecked(False)   # 默认隐藏对话面板, 专注翻译时界面更清爽
        self.chk_chat.setToolTip("显示/隐藏下方对话面板")
        self.chk_chat.toggled.connect(self._on_chat_toggled)

        self.chk_float = QCheckBox("悬浮窗")
        self.chk_float.toggled.connect(self.on_float_toggled)

        # 统一间距常量：所有元素之间、元素到窗口边缘都用这个值
        _GAP = 6

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(_GAP)
        # 左：按钮们；右：checkbox 紧挨（对话框 → 悬浮窗）
        top.addWidget(self.btn_select)
        top.addWidget(self.btn_stop)
        top.addWidget(self.btn_settings)
        top.addStretch(1)
        top.addWidget(self.chk_chat)
        top.addWidget(self.chk_float)

        # 模型来源面板（首次启动显示「选择模型来源」，选完显示状态）
        self.source_panel = ModelSourcePanel()
        self.source_panel.local_requested.connect(self._on_local_requested)
        self.source_panel.api_requested.connect(self._on_api_requested)
        self.source_panel.api_key_submitted.connect(self._on_api_key_submitted)
        self.source_panel.back_requested.connect(self._on_back_requested)

        # OCR 原文（只读，因为结果来自实时识别）
        # 不设 maximumHeight：高度交给下面嵌套的 QSplitter，用户可拖动调整
        self.ocr_edit = QTextEdit()
        self.ocr_edit.setObjectName("ocrEdit")
        self.ocr_edit.setReadOnly(True)
        self.ocr_edit.setPlaceholderText("框选一个区域后会自动识别")

        # 翻译结果
        self.trans_edit = QTextEdit()
        self.trans_edit.setObjectName("transEdit")
        self.trans_edit.setReadOnly(True)
        self.trans_edit.setPlaceholderText("流式翻译结果会边生成边显示")

        # 原文 / 译文之间可拖动分隔：与下面 翻译区 / 对话区 的分隔条行为一致
        self.text_splitter = QSplitter(Qt.Vertical)
        self.text_splitter.addWidget(self.ocr_edit)
        self.text_splitter.addWidget(self.trans_edit)
        self.text_splitter.setChildrenCollapsible(False)
        self.text_splitter.setHandleWidth(6)
        # OCR 原文 / 翻译结果两栏启动时严格等高，后续拖动窗口也保持 1:1
        self.text_splitter.setStretchFactor(0, 1)
        self.text_splitter.setStretchFactor(1, 1)
        self.text_splitter.setSizes([180, 180])

        # ── 上：字幕翻译区 ──
        self.translate_panel = QWidget(self)
        tp = QVBoxLayout(self.translate_panel)
        tp.setContentsMargins(0, 0, 0, 0)
        tp.setSpacing(6)
        tp.addWidget(self.source_panel, stretch=0)
        tp.addWidget(self.text_splitter, stretch=1)

        # ── 下：对话区 ──
        from chat_panel import ChatPanel
        self.chat_panel = ChatPanel(self.translator, parent=self)
        self.chat_panel.view.setObjectName("chatView")

        self.splitter = QSplitter(Qt.Vertical, self)
        self.splitter.addWidget(self.translate_panel)
        self.splitter.addWidget(self.chat_panel)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 4)
        self.splitter.setSizes([360, 480])

        # 设置页面：默认隐藏，打开时独占顶部按钮行以下的所有区域
        self.settings_panel = self._build_settings_panel()
        self.settings_panel.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(top)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(self.settings_panel, 1)

        self._monitor_timer = QTimer(self)
        self._monitor_timer.setInterval(200)
        self._monitor_timer.timeout.connect(self.tick_monitor)

        # 悬浮窗拖动手柄
        self.btn_drag = QPushButton("⋯", self)
        self.btn_drag.setFixedSize(22, 22)
        self.btn_drag.move(self.width() - 30, 4)
        self.btn_drag.setStyleSheet(
            "QPushButton{border:none;background:transparent;color:#888;}"
            "QPushButton:hover{color:#555;}"
        )
        self.btn_drag.setCursor(Qt.SizeAllCursor)
        self.btn_drag.setAttribute(Qt.WA_TransparentForMouseEvents)

        # 应用对话框勾选初始状态
        # setChecked 在 connect 之前, 信号漏发了; 另外此时 Qt 还没把 resize(520,800)
        # 真正应用到布局, self.height() 是默认的 100px —— 必须延迟到主事件循环跑完
        # 当前事件后才能拿到正确的窗口 / widget 高度.
        QTimer.singleShot(0, lambda: self._on_chat_toggled(self.chk_chat.isChecked()))

    # ──────────────────────────────────────────────────────
    # 设置页
    # ──────────────────────────────────────────────────────
    def _build_settings_panel(self) -> QWidget:
        panel = QWidget(self)
        panel.setObjectName("settingsPanel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        title = QLabel("设置")
        title.setStyleSheet("font-weight: 600; font-size: 12pt;")
        lay.addWidget(title)

        # 1) 悬浮窗透明度：20%（轻微可见）~ 100%
        row_op = QHBoxLayout()
        row_op.setSpacing(6)
        lbl_op = QLabel("悬浮窗透明度")
        lbl_op.setMinimumWidth(90)
        self.slider_opacity = ClickSlider(Qt.Horizontal)
        self.slider_opacity.setRange(20, 100)
        self.slider_opacity.setValue(self._float_opacity)
        self.slider_opacity.setToolTip("悬浮窗透明度：最低 20%（轻微可见），最高 100%")
        self.slider_opacity.valueChanged.connect(self._on_opacity_changed)
        self.lbl_opacity = QLabel(f"{self._float_opacity}%")
        self.lbl_opacity.setFixedWidth(48)
        row_op.addWidget(lbl_op)
        row_op.addWidget(self.slider_opacity, 1)
        row_op.addWidget(self.lbl_opacity)
        lay.addLayout(row_op)

        # 1.5) 对话框透明度：0% ~ 100%
        row_content = QHBoxLayout()
        row_content.setSpacing(6)
        lbl_content = QLabel("对话框透明度")
        lbl_content.setMinimumWidth(90)
        self.slider_content = ClickSlider(Qt.Horizontal)
        self.slider_content.setRange(0, 100)
        self.slider_content.setValue(self._content_opacity)
        self.slider_content.setToolTip(
            "OCR窗 / 翻译窗 / 对话窗的背景透明度（文字与下方按钮不受影响）")
        self.slider_content.valueChanged.connect(self._on_content_opacity_changed)
        self.lbl_content_opacity = QLabel(f"{self._content_opacity}%")
        self.lbl_content_opacity.setFixedWidth(48)
        row_content.addWidget(lbl_content)
        row_content.addWidget(self.slider_content, 1)
        row_content.addWidget(self.lbl_content_opacity)
        lay.addLayout(row_content)

        # 1.6) 标题栏半透明（Win11 亚克力系统效果；精确透明度由系统控制）
        row_title = QHBoxLayout()
        row_title.setSpacing(6)
        self.chk_titlebar = QCheckBox("标题栏半透明（Win11 亚克力效果）")
        self.chk_titlebar.setToolTip(
            "调用 Windows DWM 亚克力背景，让原生标题栏半透明。\n"
            "具体透明度由 Windows 系统统一控制，无法逐级调节。")
        self.chk_titlebar.setChecked(self._titlebar_acrylic)
        self.chk_titlebar.toggled.connect(self._on_titlebar_toggled)
        row_title.addWidget(self.chk_titlebar)
        row_title.addStretch(1)
        lay.addLayout(row_title)

        # 2) 主题颜色：黑 / 白
        row_theme = QHBoxLayout()
        row_theme.setSpacing(6)
        lbl_theme = QLabel("主题颜色")
        lbl_theme.setMinimumWidth(90)
        self.radio_light = QRadioButton("白色")
        self.radio_dark = QRadioButton("黑色")
        if self._theme == "dark":
            self.radio_dark.setChecked(True)
        else:
            self.radio_light.setChecked(True)
        self.radio_light.toggled.connect(
            lambda on: self._apply_theme("light") if on else None)
        self.radio_dark.toggled.connect(
            lambda on: self._apply_theme("dark") if on else None)
        row_theme.addWidget(lbl_theme)
        row_theme.addWidget(self.radio_light)
        row_theme.addWidget(self.radio_dark)
        row_theme.addStretch(1)
        lay.addLayout(row_theme)

        # 3) 自定义背景：选图铺满窗口（参考 PCL）
        row_bg = QHBoxLayout()
        row_bg.setSpacing(6)
        lbl_bg = QLabel("自定义背景")
        lbl_bg.setMinimumWidth(90)
        self.btn_bg_pick = QPushButton("选择图片…")
        self.btn_bg_pick.setToolTip("选择一张图片作为窗口背景（等比铺满窗口）")
        self.btn_bg_pick.clicked.connect(self._on_choose_bg)
        self.btn_bg_clear = QPushButton("清除背景")
        self.btn_bg_clear.clicked.connect(self._on_clear_bg)
        self.lbl_bg = QLabel(
            os.path.basename(self._bg_path)
            if self._bg_pixmap is not None else "未设置")
        row_bg.addWidget(lbl_bg)
        row_bg.addWidget(self.btn_bg_pick)
        row_bg.addWidget(self.btn_bg_clear)
        row_bg.addWidget(self.lbl_bg, 1)
        lay.addLayout(row_bg)

        lay.addStretch(1)
        return panel

    def _on_settings_toggled(self, on: bool):
        """打开设置时隐藏主内容区，设置页独占顶部按钮行以下区域。"""
        if on:
            self._chat_before_settings = self.chk_chat.isChecked()
            self._settings_open = True
            self.splitter.hide()
            self.settings_panel.show()
        else:
            self._settings_open = False
            self.settings_panel.hide()
            self.splitter.show()
            # 设置页期间改动了「对话框」勾选 → 退出后按常规逻辑恢复/加长窗口
            if self.chk_chat.isChecked() != self._chat_before_settings:
                self._apply_chat_layout(self.chk_chat.isChecked(), from_settings=True)

    def _persist_settings(self):
        save_settings({
            "float_opacity": self._float_opacity,
            "content_opacity": self._content_opacity,
            "titlebar_acrylic": self._titlebar_acrylic,
            "theme": self._theme,
            "background": self._bg_path,
        })

    def _on_opacity_changed(self, value: int):
        self._float_opacity = value
        self.lbl_opacity.setText(f"{value}%")
        if self._float_mode:
            self.setWindowOpacity(value / 100.0)
        self._persist_settings()

    def _on_content_opacity_changed(self, value: int):
        self.lbl_content_opacity.setText(f"{value}%")
        self._apply_content_opacity(value)
        self._persist_settings()

    def _apply_content_opacity(self, value: int):
        """只调整 OCR 窗 / 翻译窗 / 对话窗的背景透明度，文字与按钮保持不透明。"""
        self._content_opacity = value
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(self._current_qss())

    def _on_titlebar_toggled(self, on: bool):
        self._titlebar_acrylic = on
        self._apply_window_chrome()
        self._persist_settings()

    def _apply_window_chrome(self):
        """Windows 11 DWM：主题跟随深/浅色标题栏 + 可选亚克力半透明。"""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            dwmapi = ctypes.windll.dwmapi
            dark = ctypes.c_int(1 if self._theme == "dark" else 0)
            # DWMWA_USE_IMMERSIVE_DARK_MODE = 20
            dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
            # DWMWA_SYSTEMBACKDROP_TYPE = 38; 1=none 2=mica 3=acrylic
            backdrop = ctypes.c_int(3 if self._titlebar_acrylic else 1)
            dwmapi.DwmSetWindowAttribute(hwnd, 38, ctypes.byref(backdrop), ctypes.sizeof(backdrop))
        except Exception as e:
            log_err("设置窗口标题栏外观失败: %s", e)

    def _apply_theme(self, theme: str):
        self._theme = theme
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(self._current_qss())
        self._apply_window_chrome()
        self._persist_settings()

    def _current_qss(self) -> str:
        qss = DARK_QSS if self._theme == "dark" else WIN11_QSS
        # 仅调整三个窗格的背景 alpha（0~100%），字体不参与透明变化
        alpha = int(round(255 * max(0, min(100, self._content_opacity)) / 100.0))
        if self._theme == "dark":
            rgba = f"rgba(38, 38, 38, {alpha})"
        else:
            rgba = f"rgba(255, 255, 255, {alpha})"
        qss += (
            "\nQTextEdit#ocrEdit, QTextEdit#transEdit, QTextEdit#chatView "
            f"{{ background-color: {rgba}; }}\n"
        )
        if self._bg_pixmap is not None and not self._bg_pixmap.isNull():
            # 有背景图时其他文本输入框也半透明，让背景透出来
            if self._theme == "dark":
                qss += "\nQTextEdit, QPlainTextEdit { background: rgba(28, 28, 28, 215); }\n"
            else:
                qss += "\nQTextEdit, QPlainTextEdit { background: rgba(255, 255, 255, 215); }\n"
        return qss

    def _on_choose_bg(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择背景图片", "",
            "图片 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not path:
            return
        pm = QPixmap(path)
        if pm.isNull():
            return
        self._bg_pixmap = pm
        self._bg_path = path
        self.lbl_bg.setText(os.path.basename(path))
        self._apply_theme(self._theme)
        self.update()

    def _on_clear_bg(self):
        self._bg_pixmap = None
        self._bg_path = ""
        self.lbl_bg.setText("未设置")
        self._apply_theme(self._theme)
        self.update()

    def paintEvent(self, e):
        if self._bg_pixmap is not None and not self._bg_pixmap.isNull():
            painter = QPainter(self)
            pm = self._bg_pixmap.scaled(
                self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            x = (self.width() - pm.width()) // 2
            y = (self.height() - pm.height()) // 2
            painter.drawPixmap(x, y, pm)
            painter.end()
            return
        super().paintEvent(e)

    # ──────────────────────────────────────────────────────
    # 拖动（悬浮窗模式下允许拖动整窗）
    # ──────────────────────────────────────────────────────
    def mousePressEvent(self, e):
        if self._float_mode and e.button() == Qt.LeftButton:
            self._dragging = True
            self._drag_offset = e.globalPos() - self.pos()
            e.accept()

    def mouseMoveEvent(self, e):
        if self._dragging:
            self.move(e.globalPos() - self._drag_offset)
            e.accept()

    def mouseReleaseEvent(self, e):
        self._dragging = False

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.btn_drag.move(self.width() - 30, 4)

    # ──────────────────────────────────────────────────────
    def on_select_clicked(self):
        """单按钮两态：空闲态点“框选”立刻进入框选；“实时监控”高亮时点击无反应。"""
        if self._monitor_timer.isActive():
            # 蓝色“实时监控”按钮：点击无反应，保持选中高亮状态
            self.btn_select.blockSignals(True)
            self.btn_select.setChecked(True)
            self.btn_select.blockSignals(False)
            return
        # 点击前是“框选”（未选中），Qt 自动翻转为选中态：
        # 立即恢复未选中并开始框选，不依赖旧区域，也不等待第二次点击
        self.btn_select.blockSignals(True)
        self.btn_select.setChecked(False)
        self.btn_select.blockSignals(False)
        self.btn_select.setText("框选")
        self._start_select_mode()

    def on_start_select(self):
        """兼容旧调用：框选入口。"""
        self._start_select_mode()

    def _start_select_mode(self):
        """框选一个区域，选完自动进入实时监控模式。"""
        # 先停掉旧监控（如果在跑），让状态机从空闲重新开始
        if self._monitor_timer.isActive():
            self.btn_select.blockSignals(True)
            self.btn_select.setChecked(False)
            self.btn_select.blockSignals(False)
            self._monitor_timer.stop()
        self._last_frame_hash = None   # 换区域必须重置帧差分基线
        self._diff_skip_count = 0
        self._pending_arr = None

        self.btn_stop.setEnabled(True)  # 框选中允许按停止取消

        self._hide_for_selector()

        self._selector = RegionSelector()
        self._selector.capture_background()
        self._selector.region_selected.connect(self._on_region)
        self._selector.cancelled.connect(self._on_select_cancelled)
        self._selector.show()

    def _on_select_toggled(self, checked: bool):
        """框选完成后由 _on_region 调用，置位按钮并启动实时监控。"""
        if self._region is None or self._monitor_timer.isActive():
            # 没有 region 或已经在跑 → 不应该置位，回滚
            self.btn_select.blockSignals(True)
            self.btn_select.setChecked(False)
            self.btn_select.blockSignals(False)
            self.btn_select.setText("框选")
            return
        self.btn_select.setText("实时监控")
        self.btn_stop.setEnabled(True)
        self._last_frame_hash = None   # 启动时重置基线，第一帧永远跑
        self._diff_skip_count = 0
        self._pending_arr = None
        self._last_ocr_norm = ""       # 重置判重基准，重启后同一句也要能再显示
        self._last_translated_norm = ""
        self._stabilizer.reset()
        self._pending_translate = ""
        self._monitor_timer.start()
        self.tick_monitor()

    def on_stop(self):
        """一键三用：监控中=停止；空闲=清空区域。"""
        if self._monitor_timer.isActive():
            self.btn_select.blockSignals(True)
            self.btn_select.setChecked(False)
            self.btn_select.blockSignals(False)
            self.btn_select.setText("框选")
            self._monitor_timer.stop()
            self.btn_stop.setEnabled(False)
            self.ocr_edit.clear()
            self.trans_edit.clear()
            self._last_ocr_text = ""
            self._last_ocr_norm = ""
            self._last_translated = ""
            self._last_translated_norm = ""
            self._last_frame_hash = None
            self._diff_skip_count = 0
            self._pending_arr = None
            self._stabilizer.reset()
            self._pending_translate = ""
            return

        # 空闲状态：清空区域，回到刚启动
        self._region = None
        self.btn_select.blockSignals(True)
        self.btn_select.setChecked(False)
        self.btn_select.blockSignals(False)
        self.btn_select.setText("框选")
        self.btn_stop.setEnabled(False)
        self.ocr_edit.clear()
        self.trans_edit.clear()
        self._last_ocr_text = ""
        self._last_ocr_norm = ""
        self._last_translated = ""
        self._last_translated_norm = ""
        self._last_frame_hash = None
        self._stabilizer.reset()
        self._pending_translate = ""

    def _hide_for_selector(self):
        self.hide()
        QApplication.processEvents()

    def _on_select_cancelled(self):
        self._selector = None
        self.btn_stop.setEnabled(False)
        self.show()

    def _on_region(self, region: Region):
        self._selector = None
        self._region = region
        self._last_ocr_text = ""
        self._last_ocr_norm = ""
        self._last_translated = ""
        self._last_translated_norm = ""
        self._last_frame_hash = None
        self._stabilizer.reset()
        self._pending_translate = ""
        self.ocr_edit.clear()
        self.trans_edit.clear()
        self.btn_stop.setEnabled(True)
        self.show()

        # 框选完自动进入实时监控
        self.btn_select.blockSignals(True)
        self.btn_select.setChecked(True)
        self.btn_select.blockSignals(False)
        self.btn_select.setText("实时监控")
        self._on_select_toggled(True)  # 手动触发一次真正的监控启动逻辑

    # ──────────────────────────────────────────────────────
    def _capture_and_run(self):
        """按 self._region（逻辑像素）抓一次 → 帧差分 → OCR → 翻译。

        帧差分：先算灰度缩略图的哈希，和上一帧比。差异小于阈值（默认 0.5% 像素变了）
        就认为字幕没变，直接跳过 OCR。这对"视频背景动态 + 字幕静态"的场景至关重要，
        能把 OCR 调用频率从 2.5 Hz 降到 ~0.2 Hz，省 GPU 省时间。
        """
        if self._region is None:
            return
        try:
            phys = self._region.to_physical(self._dpi_ratio)
            with mss.mss() as sct:
                mon = {"left": phys.x, "top": phys.y, "width": phys.w, "height": phys.h}
                raw = sct.grab(mon)
                arr = np.frombuffer(raw.rgb, dtype=np.uint8).reshape((phys.h, phys.w, 3)).copy()
        except Exception as e:
            log_err("抓屏失败: %s", e)
            return

        # 帧差分检测
        diff_changed = self._frame_diff_changed(arr)
        if not diff_changed:
            # 画面静止：计数器++，到阈值强制跑一次兜底（字幕在静止画面里换字也能抓到）
            self._diff_skip_count += 1
            if self._diff_skip_count < 5:
                self._flush_pending_vote()
                return  # 没到兜底阈值，省掉这次 OCR
            # 到阈值了，强制放行一次
            self._diff_skip_count = 0
        else:
            self._diff_skip_count = 0

        self._run_ocr(arr)

    # ── 帧差分 ──────────────────────────────────────────────
    _DIFF_THRESHOLD = 0.005   # 0.5% 像素变化即视为有新字幕（视频字幕每秒变 ~10% 像素）
    _THUMB_MAX = 96           # 缩略图最长边，差分成本极低

    def _frame_diff_changed(self, arr: np.ndarray) -> bool:
        """灰度→缩略图→哈希，和上一帧比。省 GPU 的关键。"""
        try:
            import cv2
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            h, w = gray.shape
            scale = self._THUMB_MAX / max(h, w)
            if scale < 1.0:
                th = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))),
                                interpolation=cv2.INTER_AREA)
            else:
                th = gray
            # 全局 8x8 哈希（均值哈希，速度快，对轻微噪声不敏感）
            h_small = cv2.resize(th, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
            avg = h_small.mean()
            bits = (h_small > avg).astype(np.uint8).tobytes()
        except Exception:
            # cv2 没装或其他异常 → 不做差分，保守放行
            bits = arr.tobytes()[:1024]

        if self._last_frame_hash is None:
            self._last_frame_hash = bits
            return True   # 第一帧永远跑

        if bits == self._last_frame_hash:
            return False   # 完全一样 → 跳过

        # 有差异 → 简单估计一下变化量（汉明距离 / 总 bits）
        same = sum(a == b for a, b in zip(self._last_frame_hash, bits))
        diff_ratio = 1.0 - same / len(bits)
        self._last_frame_hash = bits
        return diff_ratio > self._DIFF_THRESHOLD

    # ──────────────────────────────────────────────────────
    def _run_ocr(self, arr: np.ndarray):
        # 上一轮还在跑 → 把最新一帧暂存，跑完立刻补一次（不丢）
        if self._ocr_worker and self._ocr_worker.isRunning():
            self._pending_arr = arr
            return

        self._ocr_worker = OcrWorker(self.ocr, arr)
        self._ocr_worker.done.connect(self._on_ocr_done)
        self._ocr_worker.failed.connect(self._on_ocr_failed)
        self._ocr_worker.start()

    # 编辑距离/相似度阈值：新结果和上一条稳定文本差异低于此值视为抖动，丢弃
    _SIM_THRESHOLD = 0.88   # SequenceMatcher ratio，≥ 此值就视为抖（短句单字符抖动需放宽）
    _LEV_RATIO = 0.12       # 编辑距离 / 较长长度，< 此比例视为抖

    def _on_ocr_done(self, text: str, conf: float = 0.0):
        text = (text or "").strip()
        if not text or text == "(无文字)":
            # 空帧不清屏：单帧漏检不应把上一句擦掉，否则界面会闪
            return

        cur_norm = _normalize_for_compare(text)

        # ── 编辑距离相似度过滤（方案 A 重加）───────────────────────────
        # 首帧直出模式下，OCR 每帧结果都过来，这里挡掉空格/标点/零星字符抖动
        if self._last_ocr_text:
            last_norm = _normalize_for_compare(self._last_ocr_text)
            # 层 1：归一化后完全相同 → 只有空格/标点/大小写差，抖
            if cur_norm == last_norm:
                return
            # 层 2：SequenceMatcher 相似度足够高 → 零星字符抖动
            ratio = SequenceMatcher(None, cur_norm, last_norm).ratio()
            if ratio >= self._SIM_THRESHOLD:
                return
            # 层 3：编辑距离相对长度比很小 → 只差 1~2 个字符
            max_len = max(len(cur_norm), len(last_norm))
            if max_len > 0 and _levenshtein(cur_norm, last_norm) / max_len < self._LEV_RATIO:
                return
        # ──────────────────────────────────────────────────────────────

        # 跨帧共识投票：同一句攒够共识才输出；未锁定时保持上一句显示不变
        confirmed = self._stabilizer.feed(text, cur_norm, conf)
        if confirmed is not None:
            self._commit_confirmed(confirmed)

        # 每帧都尝试触发翻译（上一句还在译则等待下一帧，避免丢句）
        self._try_translate()

        # ── 消费暂存帧：Worker 刚跑完，如果之前有排队的最新一帧，立刻跑 ──
        if self._pending_arr is not None:
            pending = self._pending_arr
            self._pending_arr = None
            self._run_ocr(pending)

    def _commit_confirmed(self, confirmed: str):
        """把投票器锁定的文本落到界面，并排队翻译。"""
        self.ocr_edit.setPlainText(confirmed)
        self._last_ocr_text = confirmed
        self._pending_translate = confirmed

    def _flush_pending_vote(self):
        """帧差分判定画面静止时调用：把投票器已攒的票强制结算并显示。"""
        confirmed = self._stabilizer.force()
        if confirmed:
            self._commit_confirmed(confirmed)
        self._try_translate()

    def _try_translate(self):
        if not self._pending_translate:
            return
        if self._translate_worker and self._translate_worker.isRunning():
            return
        text = self._pending_translate
        if text == self._last_translated:   # 防死循环 + 翻译失败时保住排队的新字幕
            return
        self._pending_translate = ""
        self._last_translated = text
        self._run_translate(text)

    def _on_ocr_failed(self, m: str):
        self.ocr_edit.setPlainText(f"(OCR 错误: {m})")

    # ──────────────────────────────────────────────────────
    # 模型来源选择
    # ──────────────────────────────────────────────────────
    def _on_local_requested(self):
        self.source_panel.show_loading("启动 Ollama 中…")
        if self._local_worker is not None and self._local_worker.isRunning():
            return
        self._local_worker = LocalSetupWorker()
        self._local_worker.done.connect(self._on_local_result)
        self._local_worker.start()

    def _on_local_result(self, ok: bool, msg: str):
        if ok:
            self.translator.use_ollama()
            self.source_panel.show_ok(f"✓ Ollama OK · {msg}")
        else:
            self.source_panel.show_fail(f"Ollama 探测失败：{msg}")

    def _on_api_requested(self):
        self.source_panel.show_api_input()

    def _on_api_key_submitted(self, key: str):
        key = (key or "").strip()
        if not key:
            self.source_panel.show_fail("请输入有效的 API Key")
            return
        self._pending_api_key = key
        self.source_panel.show_api_loading()
        if self._api_worker is not None and self._api_worker.isRunning():
            return
        self._api_worker = ApiValidateWorker(key)
        self._api_worker.done.connect(self._on_api_result)
        self._api_worker.start()

    def _on_api_result(self, ok: bool, msg: str):
        if ok:
            self.translator.use_api(self._pending_api_key, config.API_BASE_URL, msg)
            self.source_panel.show_ok(f"✓ {msg}")
        else:
            self.source_panel.show_fail(f"API 调用失败：{msg}")

    def _on_back_requested(self):
        """返回「选择模型来源」；若之前选了本地，则顺手关掉 ollama 释放资源。"""
        if self.translator.mode == "ollama":
            import translator as _t
            _t.stop_ollama()
        self.translator.use_ollama()
        self.source_panel.show_choose()

    # ──────────────────────────────────────────────────────
    def _run_translate(self, text: str):
        self.trans_edit.clear()
        self._translate_worker = TranslateWorker(self.translator, text)
        self._translate_worker.chunk.connect(self._on_translate_chunk)
        self._translate_worker.done.connect(self._on_translate_done)
        self._translate_worker.failed.connect(self._on_translate_failed)
        self._translate_worker.start()

    def _on_translate_chunk(self, piece: str):
        """流式增量：边生成边显示，首字出现更早。"""
        if piece:
            self.trans_edit.setPlainText(self.trans_edit.toPlainText() + piece)

    def _on_translate_done(self, t: str):
        if t and self.trans_edit.toPlainText() != t:
            self.trans_edit.setPlainText(t)
        # Worker 完成立刻消费下一句，不等 OCR 下一帧触发
        self._try_translate()

    def _on_translate_failed(self, m: str):
        # 什么都不清：_try_translate 里的 "text == _last_translated" 会挡住同一句死循环，
        # 排队的新字幕（_pending_translate）自然会被后续 confirm 覆盖并消费。
        self.trans_edit.setPlainText(f"(翻译错误: {m})")
        self._try_translate()

    # ──────────────────────────────────────────────────────
    # 实时监控（已合并进 _on_select_toggled）
    # ──────────────────────────────────────────────────────

    def tick_monitor(self):
        self._capture_and_run()

    # ──────────────────────────────────────────────────────
    # 悬浮窗
    # ──────────────────────────────────────────────────────
    def _on_chat_toggled(self, on: bool):
        """隐藏对话框时窗口整体变矮, 显示时恢复原大小.

        chat_panel 必须用 hide() / show() 控制可见性, 不要用 splitter.setSizes
        试图把它挤成 0 —— splitter 的 min-size / setChildrenCollapsible(False)
        会卡住不让 height=0. 用 hide() 直接把 widget 从 layout 里摘掉.
        """
        if self._settings_open:
            # 设置页显示时仅同步可见性，不动窗口高度/布局；
            # 退出设置页时由 _on_settings_toggled 统一按常规逻辑恢复尺寸
            self.chat_panel.setVisible(on)
            return
        self._apply_chat_layout(on)

    def _apply_chat_layout(self, on: bool, from_settings: bool = False):
        if on:
            self.chat_panel.show()
            # 恢复原 splitter stretch 比例
            self.splitter.setStretchFactor(0, 3)
            self.splitter.setStretchFactor(1, 4)
            self.splitter.setSizes([360, 480])
            # 恢复窗口原高度（加长显示对话框）
            if getattr(self, "_chat_hide_height", None) and self._chat_hide_height > 0:
                self.resize(self.width(), self._chat_hide_height)
        else:
            self.chat_panel.hide()
            if from_settings and hasattr(self, "_chat_hidden_height"):
                # 从设置页取消勾选：直接还原到之前隐藏对话框时的窗口高度
                self.resize(self.width(), self._chat_hidden_height)
                return
            # 记住当前窗口总高度, 方便恢复
            self._chat_hide_height = self.height()
            # 直接 hide: splitter 会自动让 translate_panel 占满
            # 窗口缩小: 让 translate_panel 保持它当前高度, 然后整体 resize
            tp_h = self.translate_panel.height() or 350
            extra = self.height() - self.splitter.height()
            self.resize(self.width(), tp_h + extra)
            self._chat_hidden_height = self.height()

    def on_float_toggled(self, on: bool):
        self._float_mode = on
        if on:
            self.setWindowFlags(self.windowFlags()
                                | Qt.FramelessWindowHint
                                | Qt.WindowStaysOnTopHint
                                | Qt.Tool)
            self.setWindowOpacity(self._float_opacity / 100.0)
            self.btn_drag.show()
            # 停靠到屏幕右下角
            screen = QApplication.primaryScreen().geometry()
            self.move(screen.right() - self.width() - 20,
                      screen.bottom() - self.height() - 60)
        else:
            self.setWindowFlags(self.windowFlags()
                                & ~Qt.FramelessWindowHint
                                & ~Qt.Tool)
            self.setWindowOpacity(1.0)
            self.btn_drag.hide()
        # setWindowFlags 之后必须 show
        self.show()
        # 窗口标志变化可能重建原生窗口，重新应用标题栏效果
        self._apply_window_chrome()

    # ──────────────────────────────────────────────────────
    def closeEvent(self, e):
        self._monitor_timer.stop()
        # 等后台线程收尾，避免 QThread 运行中被析构
        for w in (self._ocr_worker, self._translate_worker,
                  self._local_worker, self._api_worker):
            if w is not None and w.isRunning():
                w.wait(3000)
        self.chat_panel.shutdown()
        super().closeEvent(e)


# ──────────────────────────────────────────────────────────
# Win11 风格 QSS —— 轻量、原生感，与 Windows 11 自带应用一致
# ──────────────────────────────────────────────────────────
WIN11_QSS = """
QWidget {
    font-family: "Segoe UI", "Microsoft YaHei UI";
    font-size: 9pt;
}

QPushButton {
    padding: 1px 14px;
    border: 1px solid #d0d0d0;
    border-radius: 4px;
    background: #fafafa;
    color: #1f1f1f;
}
QPushButton:hover {
    background: #f0f0f0;
    border-color: #c0c0c0;
}
QPushButton:pressed {
    background: #e8e8e8;
}
QPushButton:checked {
    background: #0078d4;
    border-color: #0078d4;
    color: white;
}
QPushButton:checked:hover {
    background: #106ebe;
    border-color: #106ebe;
}
QPushButton:disabled {
    color: #a0a0a0;
    background: #f5f5f5;
    border-color: #d8d8d8;
}

QTextEdit, QPlainTextEdit {
    border: 1px solid #d0d0d0;
    border-radius: 4px;
    background: white;
    padding: 4px 6px;
    selection-background-color: #0078d4;
    selection-color: white;
}
QTextEdit:focus, QPlainTextEdit:focus {
    border-color: #0078d4;
}

QCheckBox {
    spacing: 6px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #a0a0a0;
    border-radius: 3px;
    background: white;
}
QCheckBox::indicator:hover {
    border-color: #0078d4;
}
QCheckBox::indicator:checked {
    background: #0078d4;
    border-color: #0078d4;
    image: none;
}

QSplitter::handle {
    background: transparent;
}
QSplitter::handle:horizontal {
    width: 2px;
}
QSplitter::handle:vertical {
    height: 6px;
}

QLabel {
    color: #1f1f1f;
}

QWidget#MainWindow {
    background-color: #f3f3f3;
}

QRadioButton {
    spacing: 6px;
}
QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #a0a0a0;
    border-radius: 8px;
    background: white;
}
QRadioButton::indicator:hover {
    border-color: #0078d4;
}
QRadioButton::indicator:checked {
    background: #0078d4;
    border-color: #0078d4;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #d0d0d0;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #0078d4;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #0078d4;
}
"""

# ──────────────────────────────────────────────────────────
# 黑色主题 QSS
# ──────────────────────────────────────────────────────────
DARK_QSS = """
QWidget {
    font-family: "Segoe UI", "Microsoft YaHei UI";
    font-size: 9pt;
    color: #e6e6e6;
}

QWidget#MainWindow {
    background-color: #1e1e1e;
}
QWidget#settingsPanel {
    background: transparent;
}

QPushButton {
    padding: 1px 14px;
    border: 1px solid #4a4a4a;
    border-radius: 4px;
    background: #333333;
    color: #e6e6e6;
}
QPushButton:hover {
    background: #3f3f3f;
    border-color: #5a5a5a;
}
QPushButton:pressed {
    background: #2a2a2a;
}
QPushButton:checked {
    background: #0078d4;
    border-color: #0078d4;
    color: white;
}
QPushButton:checked:hover {
    background: #106ebe;
    border-color: #106ebe;
}
QPushButton:disabled {
    color: #777777;
    background: #2a2a2a;
    border-color: #3a3a3a;
}

QTextEdit, QPlainTextEdit {
    border: 1px solid #4a4a4a;
    border-radius: 4px;
    background: #262626;
    color: #e6e6e6;
    padding: 4px 6px;
    selection-background-color: #0078d4;
    selection-color: white;
}
QTextEdit:focus, QPlainTextEdit:focus {
    border-color: #0078d4;
}

QCheckBox {
    spacing: 6px;
    color: #e6e6e6;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #666666;
    border-radius: 3px;
    background: #2a2a2a;
}
QCheckBox::indicator:hover {
    border-color: #0078d4;
}
QCheckBox::indicator:checked {
    background: #0078d4;
    border-color: #0078d4;
    image: none;
}

QRadioButton {
    spacing: 6px;
    color: #e6e6e6;
}
QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #666666;
    border-radius: 8px;
    background: #2a2a2a;
}
QRadioButton::indicator:hover {
    border-color: #0078d4;
}
QRadioButton::indicator:checked {
    background: #0078d4;
    border-color: #0078d4;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #4a4a4a;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #0078d4;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #0078d4;
}

QSplitter::handle {
    background: transparent;
}
QSplitter::handle:horizontal {
    width: 2px;
}
QSplitter::handle:vertical {
    height: 6px;
}

QLabel {
    color: #e6e6e6;
}
"""


def main():
    app = QApplication(sys.argv)
    icon = icon_path()
    if icon:
        app.setWindowIcon(QIcon(icon))
    # Win11 系统默认字体
    # Segoe UI 是 Win11 通用界面的标准西文字体；它不包含中文 glyph，
    # Qt 在 Windows (DirectWrite) 下会自动通过系统 font-linking
    # 为中文字符切到 Microsoft YaHei UI —— 这正是 Win11 原生应用的做法
    app.setFont(QFont("Segoe UI", 9))
    app.setStyleSheet(WIN11_QSS)
    w = MainWindow()
    w.show()
    w._apply_window_chrome()
    sys.exit(app.exec_())


if __name__ == "__main__":
    # ── DPI 感知在 main.py 顶部已经通过 ctypes + Qt attribute 设置好 ──
    main()
