"""PyInstaller runtime hook：补 DLL 搜索路径。

onnxruntime / cv2 / shapely 的 DLL 都在各自子包里，PyInstaller 不会自动加。
不加的话 rapidocr_onnxruntime import 时 Access Violation (0xC0000005) 闪退。
"""
import os
import sys

if getattr(sys, 'frozen', False):
    if hasattr(sys, '_MEIPASS'):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(sys.executable)

    _dirs = ['onnxruntime', 'cv2', 'shapely.libs', 'numpy.libs']
    for d in _dirs:
        full = os.path.join(base, d)
        if os.path.isdir(full):
            try:
                os.add_dll_directory(full)
            except Exception:
                pass
