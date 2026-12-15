"""日志工具。

打包后（console=False, sys.stderr 不存在）自动退回到 exe 同目录的 log 文件。
"""
import logging
import sys
import os

_logger = logging.getLogger("screen_translator")
_logger.setLevel(logging.INFO)

if not _logger.handlers:
    _fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")

    if sys.stderr is not None:
        # 源码运行 / console=True：写 stderr
        _h = logging.StreamHandler()
        _h.setFormatter(_fmt)
        _logger.addHandler(_h)
    else:
        # 打包后 console=False：写 exe 旁边的 log 文件
        try:
            if getattr(sys, 'frozen', False):
                _log_dir = os.path.dirname(sys.executable)
            else:
                _log_dir = os.path.dirname(os.path.abspath(__file__))
            _log_path = os.path.join(_log_dir, "stream_translator.log")
            _h = logging.FileHandler(_log_path, encoding="utf-8")
            _h.setFormatter(_fmt)
            _logger.addHandler(_h)
        except Exception:
            # 实在不行就用 NullHandler，别崩
            _logger.addHandler(logging.NullHandler())

log_info = _logger.info
log_warn = _logger.warning
log_err = _logger.error
