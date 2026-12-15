"""日志工具。"""
import logging

_logger = logging.getLogger("screen_translator")
_logger.setLevel(logging.INFO)
if not _logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    _logger.addHandler(_h)

log_info = _logger.info
log_warn = _logger.warning
log_err = _logger.error
