# PyInstaller spec — rapidocr-onnxruntime 版（无 torch，体积小）
# 打包产物：C:\Users\17039\Documents\Trae-CN\release\stream-translator-rapidocr\
#
# 切引擎（打包前必须）：
#   把 ocr_engine_rapid.py 复制/覆盖到 ocr_engine.py
#   （所有引用都是 from ocr_engine import OcrEngine，其他文件零改动）
#
# 构建命令：
#   python -m PyInstaller build_rapidocr.spec --noconfirm --clean ^
#     --distpath C:\Users\17039\Documents\Trae-CN\release ^
#     --workpath C:\Users\17039\Documents\Trae-CN\release\_build_rapidocr

import os
from PyInstaller.utils.hooks import collect_submodules

# ── 定位 rapidocr-onnxruntime 包（带 onnx/yaml 资源）──────────
import rapidocr_onnxruntime as _ro
_ro_path = os.path.dirname(_ro.__file__)
print(f"[spec] rapidocr-onnxruntime 路径: {_ro_path}")

# ── 收集依赖 ────────────────────────────────────────────────────
hiddenimports = [
    'PyQt5.QtCore', 'PyQt5.QtWidgets', 'PyQt5.QtGui', 'PyQt5.QtPrintSupport',
    'rapidocr_onnxruntime',
    'cv2', 'numpy', 'mss',
    'onnxruntime',
    'requests',
    'PIL', 'pyyaml', 'shapely', 'pyclipper',
]
hiddenimports += collect_submodules('PyQt5')

# ── 资源/数据文件 ─────────────────────────────────────────────
datas = [
    # rapidocr 的 onnx 权重 + yaml 配置（PyInstaller 扫不到二进制）
    # 整个包目录拷进去，保留子结构
    (_ro_path, 'rapidocr_onnxruntime'),
    # 图标
    ('resources/app_icon.png', 'resources'),
    ('resources/app.ico', 'resources'),
]

# ── 显式排除（减小体积，特别是排除 torch/easyocr）───────────────
excludes = [
    # PyQt 无关模块
    'PyQt5.QtWebEngineCore', 'PyQt5.QtWebEngineWidgets',
    'PyQt5.QtQuick', 'PyQt5.QtQml', 'PyQt5.QtMultimedia',
    'PyQt5.QtOpenGL', 'PyQt5.QtSql', 'PyQt5.QtTest',
    # 科学计算全家桶
    'matplotlib', 'scipy', 'sklearn', 'scikit-image',
    'pandas', 'jupyter', 'notebook', 'sphinx',
    # OCR 重型依赖（关键！）
    'easyocr', 'torch', 'torchvision', 'torchaudio', 'torchtext',
    'stanza',
    # 其他
    'tkinter', 'unittest', 'test', 'tests', 'doctest',
    'ninja', 'python_bidi',
]

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='stream_translator',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='resources/app.ico',
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='stream-translator-rapidocr',
)
