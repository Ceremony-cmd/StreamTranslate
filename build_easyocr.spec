# PyInstaller spec — easyocr + torch 版（完整 OCR 引擎，体积大但开箱即用）
# 打包产物：C:\Users\17039\Documents\Trae-CN\release\stream-translator-easyocr\
#
# 构建命令：
#   pyinstaller build_easyocr.spec --noconfirm --clean
#
# 打包完成后：
#   1) 把 resources/app.ico 复制到 dist\stream-translator-easyocr\
#      （exe 图标已嵌入，ico 也放一份让用户能替换）
#   2) 运行 dist\stream-translator-easyocr\stream_translator.exe 验证

import sys
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

# ── 收集依赖 ───────────────────────────────────────────────────────
hiddenimports = [
    'PyQt5.QtCore', 'PyQt5.QtWidgets', 'PyQt5.QtGui',
    'PyQt5.QtPrintSupport',
    'easyocr',
    'cv2', 'numpy', 'mss',
    'onnxruntime',
    'torch',
    'requests',
    'PIL',
]

# PyQt5 通常需要这些隐式导入
hiddenimports += collect_submodules('PyQt5')

# ── 资源/数据文件 ──────────────────────────────────────────────────
datas = []
# 图标（打包后 exe 同目录放一份，方便用户替换）
datas.append(('resources/app_icon.png', 'resources'))
datas.append(('resources/app.ico', 'resources'))

# ── 显式排除（减小体积）────────────────────────────────────────────
excludes = [
    # PyQt 用不着的模块
    'PyQt5.QtWebEngineCore', 'PyQt5.QtWebEngineWidgets',
    'PyQt5.QtQuick', 'PyQt5.QtQml', 'PyQt5.QtMultimedia',
    'PyQt5.QtOpenGL', 'PyQt5.QtSql', 'PyQt5.QtTest',
    # 科学计算全家桶
    'matplotlib', 'scipy.sparse', 'pandas', 'sklearn',
    # 其他
    'tkinter', 'unittest', 'test', 'tests', 'doctest',
    'jupyter', 'notebook', 'sphinx',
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
    console=False,           # ← 关键：不弹黑窗口
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='resources/app.ico',   # exe 文件图标
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='stream-translator-easyocr',   # 文件夹名
)
