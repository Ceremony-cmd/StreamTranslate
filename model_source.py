"""模型来源选择面板：首次启动时让用户选「本地部署」或「调用 API」。"""
from __future__ import annotations

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget,
)


class ModelSourcePanel(QWidget):
    local_requested = pyqtSignal()
    api_requested = pyqtSignal()
    api_key_submitted = pyqtSignal(str)
    back_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ModelSourcePanel")
        self._build_ui()
        self.show_choose()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.title = QLabel("")
        self.title.setWordWrap(True)
        layout.addWidget(self.title)

        # 可动态切换的动作区
        self._action = QHBoxLayout()
        self._action.setContentsMargins(0, 0, 0, 0)
        self._action.setSpacing(6)
        layout.addLayout(self._action)

        # 组件（按需 addWidget / 移除）
        self.btn_local = QPushButton("本地部署")
        self.btn_local.clicked.connect(self.local_requested.emit)

        self.btn_api = QPushButton("调用API")
        self.btn_api.clicked.connect(self.api_requested.emit)

        self.key_edit = QLineEdit()
        self.key_edit.setPlaceholderText("请输入 API Key")
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.returnPressed.connect(self._emit_key)

        self.btn_confirm = QPushButton("确认")
        self.btn_confirm.clicked.connect(self._emit_key)

        self.btn_back = QPushButton("返回")
        self.btn_back.clicked.connect(self.back_requested.emit)

    # ── 动作区清空 / 填充 ─────────────────────────────────────
    def _clear_action(self):
        while self._action.count():
            item = self._action.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)

    def _set_title(self, text: str, color: str):
        self.title.setText(text)
        self.title.setStyleSheet(
            "background:#fffbe6; border:1px solid #e6d6a6; border-radius:4px;"
            f"padding:4px; color:{color};"
        )

    # ── 对外状态 ──────────────────────────────────────────────
    def show_choose(self):
        self._set_title("选择模型来源", "#444")
        self._clear_action()
        self._action.addWidget(self.btn_local)
        self._action.addWidget(self.btn_api)

    def show_loading(self, text: str):
        self._set_title(text, "#b06000")
        self._clear_action()

    def show_ok(self, text: str):
        self._set_title(text, "#2e7d32")
        self._clear_action()
        self._action.addWidget(self.btn_back)

    def show_fail(self, text: str):
        self._set_title(text, "#b00020")
        self._clear_action()
        self._action.addWidget(self.btn_back)

    def show_api_input(self):
        self._set_title("调用 API：请输入API Key", "#444")
        self.key_edit.clear()
        self._clear_action()
        self._action.addWidget(self.key_edit, 1)
        self._action.addWidget(self.btn_confirm)
        self._action.addWidget(self.btn_back)

    def show_api_loading(self):
        self.show_loading("加载中…")

    def _emit_key(self):
        self.api_key_submitted.emit(self.key_edit.text())
