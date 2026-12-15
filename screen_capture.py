"""截屏 + 选区模块。

关键约定：
  - 所有 UI 坐标都是「逻辑像素」（Qt mouseEvent.pos() 返回的就是这个）
  - Region.to_physical() 把逻辑像素换成「物理像素」（mss 抓屏用）
  - 底图（给 RegionSelector 背景用）用 QScreen.grabWindow(0) 抓，拿到的是物理像素图
    且自带 devicePixelRatio；把 DPR 归一为 1.0 后在 paintEvent 里按
    物理/逻辑 比例映射回逻辑矩形，这样底图、遮罩、选框三者始终对齐。
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Tuple

from PyQt5.QtCore import Qt, QPoint, QRect, pyqtSignal
from PyQt5.QtGui import QPainter, QPen, QColor, QPixmap
from PyQt5.QtWidgets import QApplication, QWidget


# ─────────────────────────────────────────────────────────────
# DPI 工具
# ─────────────────────────────────────────────────────────────
def get_dpi_ratio() -> float:
    """逻辑像素 → 物理像素 的倍率（1.0=100%, 1.5=150%）。

    优先取 Qt 自己的 devicePixelRatio：screen.geometry() 与 mouseEvent.pos()
    都是 Qt 的逻辑像素，只有用同一个缩放因子换算，坐标体系才严格同源。
    （Qt 5.15 会自行开启 Windows DPI 感知，ctypes 拿到的值可能与之不一致。）
    """
    app = QApplication.instance()
    if app is not None:
        screen = app.primaryScreen()
        if screen is not None:
            return float(screen.devicePixelRatio())
    # 兜底：QApplication 还没创建时直接问系统
    user32 = ctypes.windll.user32
    hdc = user32.GetDC(0)
    dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)
    user32.ReleaseDC(0, hdc)
    return dpi / 96.0


# ─────────────────────────────────────────────────────────────
# Region（逻辑像素坐标）
# ─────────────────────────────────────────────────────────────
@dataclass
class Region:
    x: int
    y: int
    w: int
    h: int

    def to_physical(self, ratio: float | None = None) -> "Region":
        """转物理像素（供 mss 抓屏用）。"""
        if ratio is None:
            ratio = get_dpi_ratio()
        return Region(
            x=int(round(self.x * ratio)),
            y=int(round(self.y * ratio)),
            w=int(round(self.w * ratio)),
            h=int(round(self.h * ratio)),
        )


# ─────────────────────────────────────────────────────────────
# 全屏框选遮罩
# ─────────────────────────────────────────────────────────────
class RegionSelector(QWidget):
    """全屏遮罩 + 真实屏幕底图 + 鼠标框选。

    坐标系铁律：**这个类里所有坐标都是逻辑像素**。
      - screen.geometry()            → 逻辑像素 (1280×720)
      - self.setGeometry(geo)        → 逻辑像素窗口尺寸
      - mouseEvent.pos()             → 逻辑像素（Qt AA_EnableHighDpiScaling 开了之后给的就是逻辑）
      - Region emit 出去             → 逻辑像素

    唯一要跨体系的地方：
      - QScreen.grabWindow(0, geo)   → 返回物理像素 QPixmap（带 devicePixelRatio）
        这里把 DPR 归一成 1.0，paintEvent 里按 bg尺寸/窗口尺寸 的比例做映射，
        保证底图铺满窗口且与鼠标逻辑坐标严格对应。

    main.py 收到逻辑像素 Region 后，再用 region.to_physical() 统一转成物理喂给 mss。
    这样坐标转换点**只有一个**，整个 RegionSelector 内部完全不碰 DPI ratio。
    """
    region_selected = pyqtSignal(object)
    cancelled = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent,
                         Qt.FramelessWindowHint |
                         Qt.WindowStaysOnTopHint |
                         Qt.Tool |
                         Qt.NoDropShadowWindowHint)

        # 底图：物理像素原图，devicePixelRatio 被归一为 1.0，
        # 因此 bg.width() 就是真实物理宽度，paintEvent 里按比例映射到逻辑坐标。
        self._bg: QPixmap | None = None
        self._start: QPoint | None = None
        self._end: QPoint | None = None

    def capture_background(self):
        """抓当前屏幕作底图；必须在 show() 之前调。"""
        screen = QApplication.primaryScreen()
        geo = screen.geometry()               # 逻辑像素
        self._bg = screen.grabWindow(0,        # 物理像素原图（自带 devicePixelRatio）
                                     geo.x(), geo.y(),
                                     geo.width(), geo.height())
        # ★ 关键：把 DPR 归一成 1.0。否则 drawPixmap 会再按 DPR 缩一次，
        #   底图被压到窗口左上角，导致选区越往右下滑得越远。
        self._bg.setDevicePixelRatio(1.0)
        self.setGeometry(geo)
        self.setCursor(Qt.CrossCursor)

    def _bg_scale(self) -> Tuple[float, float]:
        """物理像素 / 逻辑像素 的缩放因子。"""
        if self._bg is None or self.width() <= 0 or self.height() <= 0:
            return 1.0, 1.0
        return (self._bg.width() / self.width(),
                self._bg.height() / self.height())

    # ──────────────────────────────────────────────────────
    def paintEvent(self, event):
        p = QPainter(self)

        # 1) 底图：物理像素原图 → 铺满逻辑尺寸窗口（Qt 自动做重采样）
        if self._bg is not None:
            p.drawPixmap(self.rect(), self._bg)
        else:
            p.fillRect(self.rect(), QColor(30, 30, 30))

        # 2) 半透明黑遮罩
        p.fillRect(self.rect(), QColor(0, 0, 0, 140))

        # 3) 选区挖洞（坐标全是逻辑像素）
        if self._start and self._end:
            rect = QRect(self._start, self._end).normalized()

            # 挖洞：擦掉遮罩 + 画回底图（选区里完整显示原屏幕）
            p.setCompositionMode(QPainter.CompositionMode_Source)
            p.fillRect(rect, QColor(0, 0, 0, 0))
            if self._bg is not None:
                # 逻辑矩形 → 物理像素源矩形，两边严格同比例，才不会错位
                sx, sy = self._bg_scale()
                src = QRect(int(round(rect.x() * sx)),
                            int(round(rect.y() * sy)),
                            int(round(rect.width() * sx)),
                            int(round(rect.height() * sy)))
                p.setCompositionMode(QPainter.CompositionMode_SourceOver)
                p.drawPixmap(rect, self._bg, src)

            # 选框边框
            pen = QPen(QColor(80, 220, 120), 2, Qt.SolidLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRect(rect)

            # 右下角尺寸提示（显示逻辑像素，选完 main.py 会转物理）
            if rect.width() > 30 and rect.height() > 15:
                p.setPen(QColor(255, 255, 255))
                hint = f"{rect.width()}×{rect.height()}"
                p.drawText(rect.right() - len(hint) * 9 - 6,
                           rect.bottom() - 6, hint)
        p.end()

    # ──────────────────────────────────────────────────────
    def mousePressEvent(self, e):
        """逻辑像素坐标，直接用，不乘 ratio！"""
        if e.button() == Qt.LeftButton:
            self._start = e.pos()
            self._end = self._start
            self.update()

    def mouseMoveEvent(self, e):
        if self._start is not None:
            self._end = e.pos()
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._start is not None and self._end is not None:
            rect = QRect(self._start, self._end).normalized()
            self._start = self._end = None
            if rect.width() > 3 and rect.height() > 3:
                # ★ emit 出去的是**逻辑像素** Region！
                # main.py 里会用 region.to_physical() 统一转成物理再喂给 mss
                self.region_selected.emit(Region(rect.x(), rect.y(), rect.width(), rect.height()))
            self.close()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.cancelled.emit()
            self.close()
