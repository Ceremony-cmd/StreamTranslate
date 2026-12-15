"""图形界面入口 —— 极简版。

链路：框选区域 → 每 400ms 抓一次图 → OCR → Ollama 流式翻译 → 显示。
OCR / 翻译都跑在 QThread 里，GUI 不会卡。
"""
from __future__ import annotations

import sys

import mss
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal, QPoint
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QTextEdit, QCheckBox,
    QVBoxLayout, QHBoxLayout, QSplitter,
)
from PyQt5.QtGui import QFont

import config
from screen_capture import RegionSelector, Region, get_dpi_ratio
from ocr_engine import OcrEngine
from translator import Translator
from llm_api import ApiClient
from model_source import ModelSourcePanel
from utils import log_err


# ─────────────────────────────────────────────────────────────
# 两个后台 Worker
# ─────────────────────────────────────────────────────────────
class OcrWorker(QThread):
    done = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, engine: OcrEngine, arr: np.ndarray):
        super().__init__()
        self.engine = engine
        self.arr = arr

    def run(self):
        try:
            text = self.engine.extract_arr(self.arr)
            self.done.emit(text or "(无文字)")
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
        self.setWindowTitle("屏幕翻译器")
        self.resize(520, 720)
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
        self._last_translated = ""        # 最近一次送去翻译的原文，避免重复调 LLM
        self._last_frame_hash: bytes | None = None   # 帧差分：背景没变就跳过 OCR

        self._dpi_ratio = get_dpi_ratio()

        self._build_ui()

    # ──────────────────────────────────────────────────────
    def _build_ui(self):
        # 顶部按钮行（顺序：框选 → 停止 → 实时监控 → 状态）
        self.btn_select = QPushButton("框选")
        self.btn_select.setFixedHeight(28)
        self.btn_select.setToolTip("进入框选模式")
        self.btn_select.clicked.connect(self.on_start_select)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setFixedHeight(28)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setToolTip("停止监控 / 取消框选 / 清空区域（一键三用）")
        self.btn_stop.clicked.connect(self.on_stop)

        self.btn_monitor = QPushButton("实时监控")
        self.btn_monitor.setFixedHeight(28)
        self.btn_monitor.setCheckable(True)
        self.btn_monitor.setEnabled(False)
        self.btn_monitor.toggled.connect(self.on_monitor_toggled)

        self.chk_float = QCheckBox("悬浮窗")
        self.chk_float.toggled.connect(self.on_float_toggled)

        top = QHBoxLayout()
        top.addWidget(self.btn_select)
        top.addWidget(self.btn_stop)
        top.addWidget(self.btn_monitor)
        top.addStretch(1)
        top.addWidget(self.chk_float)

        # 模型来源面板（首次启动显示「选择模型来源」，选完显示状态）
        self.source_panel = ModelSourcePanel()
        self.source_panel.local_requested.connect(self._on_local_requested)
        self.source_panel.api_requested.connect(self._on_api_requested)
        self.source_panel.api_key_submitted.connect(self._on_api_key_submitted)
        self.source_panel.back_requested.connect(self._on_back_requested)

        # OCR 原文（只读，因为结果来自实时识别）
        self.ocr_edit = QTextEdit()
        self.ocr_edit.setReadOnly(True)
        self.ocr_edit.setPlaceholderText("【原文】框选一个区域后会自动识别")
        self.ocr_edit.setStyleSheet("background:#f5f5f5;")
        self.ocr_edit.setMaximumHeight(120)

        # 翻译结果
        self.trans_edit = QTextEdit()
        self.trans_edit.setReadOnly(True)
        self.trans_edit.setPlaceholderText("【译文】Ollama 流式翻译结果会边生成边显示")

        # ── 上：字幕翻译区 ──
        self.translate_panel = QWidget(self)
        tp = QVBoxLayout(self.translate_panel)
        tp.setContentsMargins(0, 0, 0, 0)
        tp.setSpacing(8)
        tp.addLayout(top)
        tp.addWidget(self.source_panel, stretch=0)
        tp.addWidget(self.ocr_edit, stretch=0)
        tp.addWidget(self.trans_edit, stretch=1)

        # ── 下：对话区 ──
        from chat_panel import ChatPanel
        self.chat_panel = ChatPanel(self.translator, parent=self)

        self.splitter = QSplitter(Qt.Vertical, self)
        self.splitter.addWidget(self.translate_panel)
        self.splitter.addWidget(self.chat_panel)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 4)
        self.splitter.setSizes([360, 480])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        layout.addWidget(self.splitter)

        self._monitor_timer = QTimer(self)
        self._monitor_timer.setInterval(400)
        self._monitor_timer.timeout.connect(self.tick_monitor)

        # 悬浮窗拖动手柄
        self.btn_drag = QPushButton("⋯", self)
        self.btn_drag.setFixedSize(22, 22)
        self.btn_drag.move(self.width() - 30, 4)
        self.btn_drag.setStyleSheet("QPushButton{border:none;color:#888;}")
        self.btn_drag.setCursor(Qt.SizeAllCursor)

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
    def on_start_select(self):
        """框选一个区域，选完自动进入实时监控模式。"""
        # 先停掉旧监控（如果在跑），让状态机从空闲重新开始
        if self._monitor_timer.isActive():
            self.btn_monitor.blockSignals(True)
            self.btn_monitor.setChecked(False)
            self.btn_monitor.blockSignals(False)
            self._monitor_timer.stop()
        self._last_frame_hash = None   # 换区域必须重置帧差分基线

        self.btn_stop.setEnabled(True)  # 框选中允许按停止取消

        self._hide_for_selector()

        self._selector = RegionSelector()
        self._selector.capture_background()
        self._selector.region_selected.connect(self._on_region)
        self._selector.cancelled.connect(self._on_select_cancelled)
        self._selector.show()

    def on_stop(self):
        """一键三用：监控中=停止；空闲=清空区域。"""
        if self._monitor_timer.isActive():
            self.btn_monitor.blockSignals(True)
            self.btn_monitor.setChecked(False)
            self.btn_monitor.blockSignals(False)
            self._monitor_timer.stop()
            self.btn_monitor.setEnabled(True)  # 允许再手动开
            self.btn_stop.setEnabled(False)
            self.ocr_edit.clear()
            self.trans_edit.clear()
            self._last_ocr_text = ""
            self._last_translated = ""
            self._last_frame_hash = None
            return

        # 空闲状态：清空区域，回到刚启动
        self._region = None
        self.btn_monitor.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.ocr_edit.clear()
        self.trans_edit.clear()
        self._last_ocr_text = ""
        self._last_translated = ""
        self._last_frame_hash = None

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
        self._last_translated = ""
        self._last_frame_hash = None
        self.ocr_edit.clear()
        self.trans_edit.clear()
        self.btn_stop.setEnabled(True)
        self.show()

        # 框选完自动进入实时监控
        self.btn_monitor.setEnabled(True)
        self.btn_monitor.setChecked(True)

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
        if not self._frame_diff_changed(arr):
            return   # 背景/字幕都没变，直接省掉这次 OCR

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
        # 上一轮还在跑就跳过这次（避免积压）
        if self._ocr_worker and self._ocr_worker.isRunning():
            return

        self._ocr_worker = OcrWorker(self.ocr, arr)
        self._ocr_worker.done.connect(self._on_ocr_done)
        self._ocr_worker.failed.connect(self._on_ocr_failed)
        self._ocr_worker.start()

    def _on_ocr_done(self, text: str):
        text = (text or "").strip()
        # 文本没变就不刷新界面，避免每帧闪一下
        if text != self._last_ocr_text:
            self.ocr_edit.setPlainText(text)
            self._last_ocr_text = text

        if not text or text == "(无文字)":
            return
        # 同一句字幕只翻译一次
        if text == self._last_translated:
            return
        if self._translate_worker and self._translate_worker.isRunning():
            return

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

    def _on_translate_failed(self, m: str):
        self._last_translated = ""    # 失败就允许下一帧重试
        self.trans_edit.setPlainText(f"(翻译错误: {m})")

    # ──────────────────────────────────────────────────────
    # 实时监控
    # ──────────────────────────────────────────────────────
    def on_monitor_toggled(self, on: bool):
        if on:
            if self._region is None:
                self.btn_monitor.blockSignals(True)
                self.btn_monitor.setChecked(False)
                self.btn_monitor.blockSignals(False)
                return
            self.btn_stop.setEnabled(True)
            self._last_frame_hash = None   # 启动时重置基线，第一帧永远跑
            self._monitor_timer.start()
            self.tick_monitor()
        else:
            self._monitor_timer.stop()
            self.btn_stop.setEnabled(False)
            # 用户手动关监控后，允许再手动开
            self.btn_monitor.setEnabled(True)

    def tick_monitor(self):
        self._capture_and_run()

    # ──────────────────────────────────────────────────────
    # 悬浮窗
    # ──────────────────────────────────────────────────────
    def on_float_toggled(self, on: bool):
        self._float_mode = on
        if on:
            self.setWindowFlags(self.windowFlags()
                                | Qt.FramelessWindowHint
                                | Qt.WindowStaysOnTopHint
                                | Qt.Tool)
            self.setWindowOpacity(0.85)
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


def main():
    app = QApplication(sys.argv)
    # Win11 系统默认字体
    # Segoe UI 是 Win11 通用界面的标准西文字体；它不包含中文 glyph，
    # Qt 在 Windows (DirectWrite) 下会自动通过系统 font-linking
    # 为中文字符切到 Microsoft YaHei UI —— 这正是 Win11 原生应用的做法
    app.setFont(QFont("Segoe UI", 9))
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    # ── DPI 感知在 main.py 顶部已经通过 ctypes + Qt attribute 设置好 ──
    main()
