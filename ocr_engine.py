"""OCR 引擎：EasyOCR + OpenCV 预处理 + 置信度过滤 + 行合并。

修复复盘：
  1) ja+en 多语言联合时，EasyOCR 会在英文区域吐 conf≈0.00 的日文假名
     → 一种视频一种 lang，不要混
  2) EasyOCR.readtext 默认按碎片返回，长单行字幕会被切成多段
     → 按 y 行合并（y 差 < 阈值视为同一行）
  3) 结尾的句点、感叹号常被切成 conf 很低的独立碎片丢掉
     → 拼接后用正则再补一次标点
"""
from __future__ import annotations

import re

import numpy as np

import config
from utils import log_info, log_warn


_LANG_MAP = {"ch": "ch_sim", "en": "en", "ja": "ja"}

# 同一行判定：两条 OCR 结果的 y 中心差 < 该值即视为同行
# subtitle 区域像素通常 20~32px 高，取 15px 当阈值
_SAME_LINE_Y_TOLERANCE = 15


class OcrEngine:
    def __init__(self, langs=None, device: str = "cuda",
                 conf_threshold: float | None = None):
        self.langs = langs or config.OCR_LANGS
        self.device = device
        self.conf_threshold = conf_threshold if conf_threshold is not None else config.OCR_CONF_THRESHOLD
        self._reader = None

    def _lazy_init(self):
        if self._reader is not None:
            return
        try:
            import easyocr
        except ImportError as e:
            from utils import log_err
            log_err("EasyOCR 未安装: %s\n  pip install easyocr", e)
            raise

        easy_langs = [_LANG_MAP.get(l, l) for l in self.langs]
        log_info("初始化 EasyOCR langs=%s device=%s conf_threshold=%.2f",
                 easy_langs, self.device, self.conf_threshold)
        self._reader = easyocr.Reader(easy_langs, gpu=self.device.startswith("cuda"))
        log_info("EasyOCR 就绪")

    # ── 图片预处理 ────────────────────────────────────────────
    @staticmethod
    def _preprocess(arr: np.ndarray) -> np.ndarray:
        """字幕区域专用预处理：低分辨率字幕识别率提升 20~30%。"""
        try:
            import cv2
            if arr.ndim == 3 and arr.shape[2] >= 3:
                rgb = arr[:, :, :3]
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            else:
                gray = arr

            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
            h, w = clahe.shape
            if min(h, w) < 120:
                return cv2.resize(clahe, None, fx=2, fy=2,
                                  interpolation=cv2.INTER_CUBIC)
            return clahe
        except ImportError:
            log_warn("cv2 没装，跳过预处理。pip install opencv-python-headless")
            return arr
        except Exception as e:
            log_warn("预处理异常 %s，退回原图", e)
            return arr

    # ── 行合并 ──────────────────────────────────────────────
    @staticmethod
    def _merge_into_lines(raw_results: list,
                          y_tolerance: int = _SAME_LINE_Y_TOLERANCE
                          ) -> list[tuple[str, float]]:
        """按 y 中心把碎片合并成行。

        输入：EasyOCR.readtext(paragraph=False) 返回的 [(bbox, text, conf), ...]
        输出：[(line_text, avg_conf), ...]，按 y 坐标从顶到底排好
        """
        # 先按 y 中心排序
        def cy(r): return (r[0][0][1] + r[0][2][1]) / 2
        results = sorted(raw_results, key=cy)

        # 每行存 [(text, conf, cx), ...]
        rows: list[list[tuple[str, float, float]]] = []
        row_ys: list[list[float]] = []   # 对齐存每行各碎片的 cy，计算均值更准

        for bbox, text, conf in results:
            text = text.strip()
            if not text:
                continue
            y_center = cy((bbox, "", conf))
            x_center = (bbox[0][0] + bbox[2][0]) / 2

            if rows and abs(y_center - float(np.mean(row_ys[-1]))) < y_tolerance:
                rows[-1].append((text, conf, x_center))
                row_ys[-1].append(y_center)
            else:
                rows.append([(text, conf, x_center)])
                row_ys.append([y_center])

        out: list[tuple[str, float]] = []
        for row in rows:
            row.sort(key=lambda x: x[2])   # 同一行内按 x 从小到大
            line_text = " ".join(t for t, _, _ in row)
            avg_conf = float(np.mean([c for _, c, _ in row]))
            out.append((line_text, avg_conf))
        return out

    # ── 标点修复 ────────────────────────────────────────────
    # 只修"明显错"的、高置信度的 OCR 伪影，不做可能改错的推断
    #
    # 注：所有 pattern 都用 raw string r"..."，避免 \b \s \d 被 Python 转义
    # 注：字符类里用 "-" 作范围时必须放末尾，且 "\" 是特殊字符，
    #     为了避免 regex escape 地狱，这里用极简字符类：
    #     - 句尾单词/数字：[A-Za-z0-9]（覆盖 99% 情况）
    #     - 句尾引号/括号：["')] 单独处理
    _FIX_RULES = [
        # EasyOCR 在字幕场景下常把句号 . 识别成冒号 :
        # （字幕描边让底部单点被看成上下两点）。英语句尾的 : 99% 是 .
        # 只在行尾替换，这样不会误伤 "Chapter 1: start" "A:B plan" 这种真冒号
        (re.compile(r"([A-Za-z0-9])：\s*$"), r"\1."),
        (re.compile(r"([A-Za-z0-9]):\s*$"), r"\1."),
        (re.compile(r"([\"'\)]):\s*$"), r"\1."),
        (re.compile(r"([\"'\)])：\s*$"), r"\1."),
        # 多余句点堆：I am.. → I am.
        (re.compile(r"\.{2,}"), "."),
        # 把单词和误识别的句点隔开：结尾 ". "（误识别的碎片）
        (re.compile(r"\s+\."), "."),
        # " word " → "word"（引号两边空格清）
        (re.compile(r'"\s+(.+?)\s+"'), r'"\1"'),
    ]

    @classmethod
    def _fix_punct(cls, text: str) -> str:
        """只做肯定安全的修复：去掉连续句点、清理引号空格。

        ⚠ 关键行为：**永远不主动补句号**。
        之前尝试过在词尾自动补 .（[A-Za-z]\\s*$ → \\1.），但在屏幕折行场景下
        会把"with"这种词尾误当句点，插进去之后大模型整句意思反了。
        正确做法：把多行间的语义合并交给大模型，不在这里瞎猜标点。
        """
        if not text:
            return text
        out = text.strip()
        for pat, rep in cls._FIX_RULES:
            out = pat.sub(rep, out)
        return out.strip()

    # ── 主入口 ──────────────────────────────────────────────
    def extract_arr(self, arr: np.ndarray) -> str:
        """识别一帧，返回文本（不带置信度，兼容旧调用）。"""
        text, _conf = self.extract_arr_with_conf(arr)
        return text

    def extract_arr_with_conf(self, arr: np.ndarray) -> tuple[str, float]:
        """识别一帧，返回 (文本, 平均置信度)。

        平均置信度供上层做跨帧投票时加权：同一句字幕的多次识别里，
        置信度更高的那一版更可信。
        """
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"不支持的输入类型: {type(arr)}")
        self._lazy_init()

        target = self._preprocess(arr) if config.OCR_PREPROCESS else arr
        results = self._reader.readtext(target, detail=1, paragraph=False)

        # 置信度过滤
        kept = [(b, t, c) for b, t, c in results
                if c >= self.conf_threshold and t.strip()]

        if not kept and results:
            log_warn("OCR 全部低于 conf=%.2f，放宽到 0.3 重试", self.conf_threshold)
            kept = [(b, t, c) for b, t, c in results
                    if c >= 0.3 and t.strip()]

        # 按 y 合并成行（修复长单行被切成多段）
        merged = self._merge_into_lines(kept, _SAME_LINE_Y_TOLERANCE)

        # 同一帧内，可能同时抓到游戏字幕和 UI 浮窗（两者 y 接近）
        # → 按"这一帧里是否有另一条"去重：
        #    完全相同的行只留一个；一条是另一条的子串则留长的
        merged = _dedup_within_frame(merged)

        lines = [self._fix_punct(t) for t, _ in merged]

        avg_conf = (float(np.mean([c for _, c in merged]))
                    if merged else 0.0)

        log_info("OCR: %d 行 (raw=%d kept=%d conf=%.2f)",
                 len(lines), len(results), len(kept), avg_conf)
        return "\n".join(lines), avg_conf


# ── 同一帧去重 ──────────────────────────────────────────────
def _dedup_within_frame(lines: list[tuple[str, float]],
                        char_overlap_threshold: float = 0.8
                        ) -> list[tuple[str, float]]:
    """同一帧里可能同时识别出 UI 按钮和字幕（比如 over 500 同时是按钮又是字幕）。

    策略：若两行文本高度重叠（子串 / LCS 重合率 > 80%），保留更长且 conf 更高的那条。
    """
    from difflib import SequenceMatcher

    def _similarity(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a in b or b in a:
            return 1.0
        return SequenceMatcher(None, a, b).ratio()

    kept: list[tuple[str, float]] = []
    for text, conf in lines:
        # 已经在 kept 里了（相似度过高）→ 跳过短的那一条
        similar = [
            (idx, kt, kc) for idx, (kt, kc) in enumerate(kept)
            if _similarity(kt, text) >= char_overlap_threshold
        ]
        if not similar:
            kept.append((text, conf))
            continue
        # 取相似度最高的那一条，如果当前更长 / conf 更高，替换它
        best_idx, best_t, best_c = max(
            similar, key=lambda x: (len(x[1]), x[2])
        )
        if len(text) > len(best_t) or conf > best_c + 0.1:
            kept[best_idx] = (text, max(conf, best_c))
    return kept
