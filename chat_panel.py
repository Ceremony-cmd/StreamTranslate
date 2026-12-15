"""对话模块：与本地 Ollama（qwen）多轮流式对话，支持上传图片 / 截屏附加。

图片为什么走 OCR？
    当前用的是 qwen2.5:7b，纯文本模型，没有视觉输入能力。所以附件不直接喂给
    模型，而是先用项目已有的 OCR 模块把图中文字提取出来，作为「图片中识别到的
    文字」拼进用户消息。这样既复用了已有 OCR 能力，又不用额外下载多模态模型。

图片识别用的语言是 ch_sim + en（贴图/截图里中文居多），与字幕监控的 en 模型
互相独立，避免多语言互相串字符的老问题。
"""
from __future__ import annotations

import os

import mss
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import (QColor, QFont, QImage, QPixmap, QTextCharFormat,
                         QTextCursor)
from PyQt5.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QPushButton,
                             QTextEdit, QVBoxLayout, QWidget)

import config
from ocr_engine import OcrEngine
from screen_capture import RegionSelector, get_dpi_ratio
from translator import OllamaNotReady, Translator
from utils import log_err

_SYSTEM_PROMPT = (
    "你是桌面字幕与文档助手。回答简洁准确，默认使用简体中文。"
    "如果用户消息里附带【图片中识别到的文字】，请优先结合该文本回答；"
    "OCR 文本可能有错字（如 begm→begin），请自行纠正理解，不要照抄错字。"
)

_MAX_HISTORY_MESSAGES = 12      # 送给模型的历史消息条数上限（一轮=2 条）
_THUMB_W, _THUMB_H = 96, 54


# ─────────────────────────────────────────────────────────────
# 后台线程
# ─────────────────────────────────────────────────────────────
class _ChatWorker(QThread):
    chunk = pyqtSignal(str)
    done = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, translator: Translator, messages: list[dict], parent=None):
        super().__init__(parent)
        self.translator = translator
        self.messages = messages

    def run(self):
        try:
            out = self.translator.chat_stream(self.messages, self.chunk.emit)
            self.done.emit(out)
        except OllamaNotReady as e:
            self.failed.emit(str(e))
        except Exception as e:
            log_err("对话崩: %s", e)
            self.failed.emit(str(e))


class _ImageOcrWorker(QThread):
    done = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, engine: OcrEngine, arr: np.ndarray, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.arr = arr

    def run(self):
        try:
            self.done.emit((self.engine.extract_arr(self.arr) or "").strip())
        except Exception as e:
            log_err("图片 OCR 失败: %s", e)
            self.failed.emit(str(e))


class _InputEdit(QTextEdit):
    """Enter 发送，Shift+Enter 换行（和主流聊天客户端一致）。"""
    submitted = pyqtSignal()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and not (e.modifiers() & Qt.ShiftModifier):
            self.submitted.emit()
            return
        super().keyPressEvent(e)


# ─────────────────────────────────────────────────────────────
# 对话面板
# ─────────────────────────────────────────────────────────────
class ChatPanel(QWidget):
    def __init__(self, translator: Translator, parent=None):
        super().__init__(parent)
        self.setWindowTitle("与 Qwen 对话")
        self.resize(640, 580)

        self.translator = translator
        # 图片识别专用引擎：中英混合（截图/文档图里中文多）
        self.ocr = OcrEngine(langs=["ch_sim", "en"], device=config.DEVICE)

        self._messages: list[dict] = []
        self._att_arr: np.ndarray | None = None
        self._att_name = ""
        self._pending_user_text = ""
        self._chat_worker: _ChatWorker | None = None
        self._image_worker: _ImageOcrWorker | None = None
        self._selector: RegionSelector | None = None
        self._dpi_ratio = get_dpi_ratio()

        self._build_ui()

    # ── UI ──────────────────────────────────────────────────
    def _build_ui(self):
        self.view = QTextEdit(self)
        self.view.setReadOnly(True)
        self.view.setPlaceholderText(
            "和本地 Qwen 对话，可以上传图片或截屏")

        # 附件预览条（有附件时才显示）
        self.att_bar = QWidget(self)
        att_layout = QHBoxLayout(self.att_bar)
        att_layout.setContentsMargins(0, 0, 0, 0)
        self.att_thumb = QLabel(self.att_bar)
        self.att_thumb.setFixedSize(_THUMB_W, _THUMB_H)
        self.att_thumb.setStyleSheet("border:1px solid #ccc; background:#fff;")
        self.att_thumb.setScaledContents(True)
        self.att_info = QLabel("未附加图片", self.att_bar)
        self.att_info.setStyleSheet("color:#666;")
        self.btn_att_remove = QPushButton("移除图片", self.att_bar)
        self.btn_att_remove.clicked.connect(self._clear_attachment)
        att_layout.addWidget(self.att_thumb)
        att_layout.addWidget(self.att_info, 1)
        att_layout.addWidget(self.btn_att_remove)
        self.att_bar.hide()

        self.input = _InputEdit(self)
        self.input.setPlaceholderText("输入问题，Enter 发送，Shift+Enter 换行")
        self.input.setFixedHeight(78)
        self.input.submitted.connect(self.on_send)

        self.btn_upload = QPushButton("上传图片", self)
        self.btn_upload.clicked.connect(self.on_upload_image)
        self.btn_shot = QPushButton("截屏", self)
        self.btn_shot.setToolTip("框选屏幕区域，作为图片附加到问题")
        self.btn_shot.clicked.connect(self.on_capture_region)
        self.btn_clear = QPushButton("清空历史", self)
        self.btn_clear.clicked.connect(self.on_clear_history)
        self.btn_send = QPushButton("发送", self)
        self.btn_send.clicked.connect(self.on_send)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_upload)
        btn_row.addWidget(self.btn_shot)
        btn_row.addWidget(self.btn_clear)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_send)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.att_bar)
        layout.addWidget(self.input)
        layout.addLayout(btn_row)

    # ── 文本追加（流式友好）──────────────────────────────────
    def _append_prefix(self, who: str, color: str):
        self.view.moveCursor(QTextCursor.End)
        cursor = self.view.textCursor()
        if self.view.toPlainText().strip():
            cursor.insertBlock()
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        fmt.setFontWeight(QFont.Bold)
        cursor.insertText(f"{who}：", fmt)
        self.view.setTextCursor(cursor)

    def _append_plain(self, text: str):
        if not text:
            return
        self.view.moveCursor(QTextCursor.End)
        cursor = self.view.textCursor()
        cursor.insertText(text)
        self.view.setTextCursor(cursor)

    def _set_busy(self, busy: bool, label: str = "生成中…"):
        for w in (self.btn_send, self.btn_upload, self.btn_shot, self.btn_clear):
            w.setEnabled(not busy)
        self.btn_send.setText(label if busy else "发送")

    # ── 附件 ────────────────────────────────────────────────
    def _set_attachment(self, arr: np.ndarray, name: str):
        self._att_arr = arr
        self._att_name = name
        pm = self._arr_to_pixmap(arr).scaled(
            _THUMB_W, _THUMB_H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.att_thumb.setPixmap(pm)
        self.att_info.setText(f"已附加：{name}（发送时先 OCR 取字）")
        self.att_bar.show()

    def _clear_attachment(self):
        self._att_arr = None
        self._att_name = ""
        self.att_thumb.clear()
        self.att_info.setText("未附加图片")
        self.att_bar.hide()

    def on_upload_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "",
            "图片 (*.png *.jpg *.jpeg *.bmp *.webp);;所有文件 (*.*)")
        if not path:
            return
        arr = self._load_image_arr(path)
        if arr is None:
            self._append_prefix("系统", "#b00020")
            self._append_plain("读取图片失败，请换一张试试。")
            return
        self._set_attachment(arr, os.path.basename(path))

    # ── 截屏附件 ────────────────────────────────────────────
    def on_capture_region(self):
        # 嵌入主窗口时 self.hide() 只会隐藏对话区，必须藏整个窗口
        self.window().hide()
        self._selector = RegionSelector()
        self._selector.capture_background()
        self._selector.region_selected.connect(self._on_region)
        self._selector.cancelled.connect(self._on_region_cancelled)
        self._selector.show()

    def _on_region_cancelled(self):
        self._selector = None
        self.window().show()

    def _on_region(self, region):
        self._selector = None
        self.window().show()
        try:
            phys = region.to_physical(self._dpi_ratio)
            with mss.mss() as sct:
                raw = sct.grab({"left": phys.x, "top": phys.y,
                                "width": phys.w, "height": phys.h})
                arr = np.frombuffer(raw.rgb, dtype=np.uint8).reshape(
                    (phys.h, phys.w, 3)).copy()
        except Exception as e:
            log_err("截屏失败: %s", e)
            self._append_prefix("系统", "#b00020")
            self._append_plain(f"截屏失败：{e}")
            return
        if arr.size == 0:
            return
        self._set_attachment(arr, "截屏")

    # ── 发送 ────────────────────────────────────────────────
    def on_send(self):
        if self._chat_worker is not None and self._chat_worker.isRunning():
            return
        text = self.input.toPlainText().strip()
        if not text and self._att_arr is None:
            return

        # 有图片 → 先 OCR，再带着识别结果提问
        if self._att_arr is not None:
            self._pending_user_text = text
            self._start_image_ocr()
            return

        self._send_with_content(text)

    def _start_image_ocr(self):
        if self._image_worker is not None and self._image_worker.isRunning():
            return
        self._set_busy(True, "识别图片中…")
        arr = self._att_arr.copy()
        name = self._att_name or "图片"
        self._image_worker = _ImageOcrWorker(self.ocr, arr, self)
        self._image_worker.done.connect(lambda t: self._on_image_ocr_done(t, name))
        self._image_worker.failed.connect(self._on_image_ocr_failed)
        self._image_worker.start()

    def _on_image_ocr_done(self, text: str, name: str):
        user_text = self._pending_user_text
        self._pending_user_text = ""
        self._set_busy(False)
        self._clear_attachment()
        content = self._compose_image_content(user_text, text)
        self._send_with_content(content, note=f"（附图片：{name}）")

    def _on_image_ocr_failed(self, msg: str):
        user_text = self._pending_user_text
        name = self._att_name or "图片"
        self._pending_user_text = ""
        self._set_busy(False)
        self._clear_attachment()
        content = ((user_text or "请描述这张图片。")
                   + f"\n\n（图片 OCR 失败：{msg}）")
        self._send_with_content(content, note=f"（附图片：{name} · 识别失败）")

    @staticmethod
    def _compose_image_content(user_text: str, ocr_text: str) -> str:
        q = user_text or "请解释图片中的内容。"
        ocr_text = (ocr_text or "").strip()
        if ocr_text and ocr_text != "(无文字)":
            return f"{q}\n\n【图片中识别到的文字】\n{ocr_text}"
        return f"{q}\n\n（图片中没有识别到文字）"

    def _send_with_content(self, content: str, note: str = ""):
        if not content.strip():
            return
        self.input.clear()
        self._append_prefix("你", "#1565c0")
        self._append_plain(content + (f"  {note}" if note else ""))

        self._messages.append({"role": "user", "content": content})
        payload = ([{"role": "system", "content": _SYSTEM_PROMPT}]
                   + self._messages[-_MAX_HISTORY_MESSAGES:])

        self._append_prefix("Qwen", "#2e7d32")
        self._set_busy(True, "生成中…")

        self._chat_worker = _ChatWorker(self.translator, payload, self)
        self._chat_worker.chunk.connect(self._append_plain)
        self._chat_worker.done.connect(self._on_chat_done)
        self._chat_worker.failed.connect(self._on_chat_failed)
        self._chat_worker.start()

    def _on_chat_done(self, text: str):
        self._set_busy(False)
        text = (text or "").strip()
        if text:
            self._messages.append({"role": "assistant", "content": text})
        else:
            self._append_plain("（模型没有返回内容）")

    def _on_chat_failed(self, msg: str):
        self._set_busy(False)
        # 回滚这条用户消息，避免历史里出现「有问无答」把上下文带歪
        if self._messages and self._messages[-1]["role"] == "user":
            self._messages.pop()
        self._append_plain(f"\n[出错] {msg}")

    # ── 清空历史 ────────────────────────────────────────────
    def on_clear_history(self):
        if self._chat_worker is not None and self._chat_worker.isRunning():
            return
        self._messages.clear()
        self._clear_attachment()
        # 清空后回到「对话前」状态：视图为空，占位小字自动显示
        self.view.clear()

    # ── 工具 ────────────────────────────────────────────────
    @staticmethod
    def _load_image_arr(path: str) -> np.ndarray | None:
        try:
            import cv2
            buf = np.fromfile(path, dtype=np.uint8)   # 这样能读中文路径
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception as e:
            log_err("读取图片失败: %s", e)
            return None

    @staticmethod
    def _arr_to_pixmap(arr: np.ndarray) -> QPixmap:
        h, w = arr.shape[:2]
        img = QImage(arr.tobytes(), w, h, 3 * w, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(img)

    # ── 关闭 ────────────────────────────────────────────────
    def shutdown(self):
        """等后台线程收尾（嵌入主窗口时主窗关闭不会触发 closeEvent）。"""
        for w in (self._chat_worker, self._image_worker):
            if w is not None and w.isRunning():
                w.wait(3000)

    def closeEvent(self, e):
        self.shutdown()
        super().closeEvent(e)
