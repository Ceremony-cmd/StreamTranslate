"""OCR 引擎：RapidOCR + OpenCV 预处理 + 置信度过滤 + 行合并。

RapidOCR 基于 onnxruntime，无 torch 依赖，打包体积从 ~3GB 降到 ~600MB。
"""
from __future__ import annotations

import re

import numpy as np

import config
from utils import log_info, log_warn, log_err


_LANG_MAP = {"ch": "ch_sim", "en": "en", "ja": "ja"}

# 同一行判定：两条 OCR 结果的 y 中心差 < 该值即视为同行
_SUBTITLE_Y_TOLERANCE = 15


class OcrEngine:
    def __init__(self, langs=None, device: str = "cpu",
                 conf_threshold: float | None = None):
        self.langs = langs or config.OCR_LANGS
        self.device = device
        self.conf_threshold = conf_threshold if conf_threshold is not None else config.OCR_CONF_THRESHOLD
        self._ocr = None

    def _lazy_init(self):
        if self._ocr is not None:
            return
        try:
            from rapidocr_onnxruntime import RapidOCR
            log_info("初始化 RapidOCR conf_threshold=%.2f", self.conf_threshold)

            # onnxruntime CPU provider 在小模型场景下，算子级并行的线程调度开销 > 收益，
            # 强制单线程推理可稳定提速 ~15%。monkey-patch 仅限本次 RapidOCR 构造，
            # 不影响全局 ORT session。
            import rapidocr_onnxruntime.utils.infer_engine as _ie
            _orig_init_sess_opts = _ie.OrtInferSession._init_sess_opts

            @staticmethod
            def _patched_init_sess_opts(config):
                opts = _orig_init_sess_opts(config)
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                return opts

            _ie.OrtInferSession._init_sess_opts = _patched_init_sess_opts
            try:
                self._ocr = RapidOCR(
                    use_cls=False,                    # 字幕永远正立，关方向分类器
                    det_limit_type="max",             # 只卡长边，不再强制放大短边
                    det_limit_side_len=1500,          # 长边上限 1500px，保证精度
                )
            finally:
                _ie.OrtInferSession._init_sess_opts = _orig_init_sess_opts

            log_info("RapidOCR 就绪 (cls=off, det=max/1500, ort_threads=1)")
        except ImportError as e:
            from utils import log_err
            log_err("RapidOCR 未安装: %s\n  pip install rapidocr-onnxruntime", e)
            raise

    # ── 图片预处理 ────────────────────────────────────────────
    @staticmethod
    def _preprocess(arr: np.ndarray) -> np.ndarray:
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
            log_warn("cv2 没装，跳过预处理")
            return arr
        except Exception as e:
            log_warn("预处理异常 %s，退回原图", e)
            return arr

    # ── 行合并 ──────────────────────────────────────────────
    @staticmethod
    def _merge_into_lines(raw_results: list,
                          y_tolerance: int = _SUBTITLE_Y_TOLERANCE
                          ) -> list[tuple[str, float]]:
        """按 y 中心把碎片合并成行。"""
        # RapidOCR 返回: [bbox, text, conf]  bbox=[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
        def cy(r): return (r[0][0][1] + r[0][2][1]) / 2
        def cx(r): return (r[0][0][0] + r[0][2][0]) / 2

        results = sorted(raw_results, key=cy)
        rows: list[list[tuple[str, float, float]]] = []
        row_ys: list[list[float]] = []

        for bbox, text, conf in results:
            text = text.strip()
            if not text:
                continue
            y_center = cy((bbox, "", conf))
            x_center = cx((bbox, "", conf))

            if rows and abs(y_center - float(np.mean(row_ys[-1]))) < y_tolerance:
                rows[-1].append((text, conf, x_center))
                row_ys[-1].append(y_center)
            else:
                rows.append([(text, conf, x_center)])
                row_ys.append([y_center])

        out: list[tuple[str, float]] = []
        for row in rows:
            row.sort(key=lambda x: x[2])
            line_text = " ".join(t for t, _, _ in row)
            avg_conf = float(np.mean([c for _, c, _ in row]))
            out.append((line_text, avg_conf))
        return out

    # ── 标点修复 ────────────────────────────────────────────
    _FIX_RULES = [
        (re.compile(r"([A-Za-z0-9])：\s*$"), r"\1."),
        (re.compile(r"([A-Za-z0-9]):\s*$"), r"\1."),
        (re.compile(r"([\"'\)]):\s*$"), r"\1."),
        (re.compile(r"([\"'\)])：\s*$"), r"\1."),
        (re.compile(r"\.{2,}"), "."),
        (re.compile(r"\s+\."), "."),
        (re.compile(r'"\s+(.+?)\s+"'), r'"\1"'),
    ]

    @classmethod
    def _fix_punct(cls, text: str) -> str:
        if not text:
            return text
        out = text.strip()
        for pat, rep in cls._FIX_RULES:
            out = pat.sub(rep, out)
        return out.strip()

    # ── 主入口 ──────────────────────────────────────────────
    def extract_arr(self, arr: np.ndarray) -> str:
        text, _conf = self.extract_arr_with_conf(arr)
        return text

    def extract_arr_with_conf(self, arr: np.ndarray) -> tuple[str, float]:
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"不支持的输入类型: {type(arr)}")
        self._lazy_init()

        target = self._preprocess(arr) if config.OCR_PREPROCESS else arr

        # RapidOCR: 直接喂 numpy array 就行
        result, _ = self._ocr(target)  # result=[[bbox, text, conf], ...]

        if not result:
            return "", 0.0

        # 置信度过滤
        kept = [(b, t, c) for b, t, c in result
                if c >= self.conf_threshold and t.strip()]
        if not kept:
            log_warn("OCR 全部低于 conf=%.2f，放宽到 0.3 重试", self.conf_threshold)
            kept = [(b, t, c) for b, t, c in result
                    if c >= 0.3 and t.strip()]

        merged = self._merge_into_lines(kept, _SUBTITLE_Y_TOLERANCE)
        merged = _dedup_within_frame(merged)

        lines = [self._fix_punct(t) for t, _ in merged]
        avg_conf = float(np.mean([c for _, c in merged])) if merged else 0.0

        log_info("OCR(Rapid): %d 行 (raw=%d kept=%d conf=%.2f)",
                 len(lines), len(result), len(kept), avg_conf)
        return "\n".join(lines), avg_conf


# ── 同一帧去重 ──────────────────────────────────────────────
def _dedup_within_frame(lines: list[tuple[str, float]],
                        char_overlap_threshold: float = 0.8
                        ) -> list[tuple[str, float]]:
    from difflib import SequenceMatcher

    def _similarity(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a in b or b in a:
            return 1.0
        return SequenceMatcher(None, a, b).ratio()

    kept: list[tuple[str, float]] = []
    for text, conf in lines:
        similar = [
            (idx, kt, kc) for idx, (kt, kc) in enumerate(kept)
            if _similarity(kt, text) >= char_overlap_threshold
        ]
        if not similar:
            kept.append((text, conf))
            continue
        best_idx, best_t, best_c = max(
            similar, key=lambda x: (len(x[1]), x[2])
        )
        if len(text) > len(best_t) or conf > best_c + 0.1:
            kept[best_idx] = (text, max(conf, best_c))
    return kept
