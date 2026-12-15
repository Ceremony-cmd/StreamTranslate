# PyInstaller spec — rapidocr-onnxruntime 版（无 torch，体积小）
# 打包产物：C:\Users\17039\Documents\Trae-CN\release\stream-translator-rapidocr\
#
# 构建：
#   python -m PyInstaller build_rapidocr.spec --noconfirm --clean ^
#     --distpath C:\Users\17039\Documents\Trae-CN\release ^
#     --workpath C:\Users\17039\Documents\Trae-CN\release\_build_rapidocr

import os
from PyInstaller.utils.hooks import collect_data_files

# ── Patch：让 PyInstaller isolated 子进程跳过 onnxruntime ─────
# isolated subprocess import onnxruntime 会 Access Violation（0xC0000005）
import PyInstaller.building.build_main as _bm
_orig_find = _bm.find_binary_dependencies
def _patched_find(binaries, import_packages, symlink_suppression_patterns):
    safe_pkgs = [p for p in import_packages if 'onnxruntime' not in p.lower()]
    print(f"[spec] isolated patch: {len(import_packages)} → {len(safe_pkgs)} pkgs")
    return _orig_find(binaries, safe_pkgs, symlink_suppression_patterns)
_bm.find_binary_dependencies = _patched_find

# ── 主进程先加载 onnxruntime（确保主进程自己不崩）─────────────────
print("[spec] pre-importing onnxruntime...")
import onnxruntime  # noqa
import rapidocr_onnxruntime as _ro  # noqa
print(f"[spec] onnxruntime={onnxruntime.__version__}  rapidocr={os.path.dirname(_ro.__file__)}")

# ── 收 rapidocr 的 onnx/yaml 数据文件 ──────────────────────────
_ro_data = collect_data_files('rapidocr_onnxruntime', include_py_files=False)
print(f"[spec] rapidocr 数据: {len(_ro_data)} 项")

# ── hiddenimports ───────────────────────────────────────────────
hiddenimports = [
    'PyQt5.QtCore', 'PyQt5.QtWidgets', 'PyQt5.QtGui', 'PyQt5.QtPrintSupport',
    'rapidocr_onnxruntime', 'onnxruntime',
    'cv2', 'numpy', 'mss',
    'requests', 'PIL', 'yaml', 'shapely', 'pyclipper',
]

# ── datas ──────────────────────────────────────────────────────
datas = list(_ro_data)
datas.append(('resources/app_icon.png', 'resources'))
datas.append(('resources/app.ico', 'resources'))

# ── excludes ──────────────────────────────────────────────────
excludes = [
    'PyQt5.QtWebEngineCore', 'PyQt5.QtWebEngineWidgets',
    'PyQt5.QtQuick', 'PyQt5.QtQml', 'PyQt5.QtMultimedia',
    'PyQt5.QtOpenGL', 'PyQt5.QtSql', 'PyQt5.QtTest',
    'PyQt5.QtBluetooth', 'PyQt5.QtDBus', 'PyQt5.QtDesigner',
    'PyQt5.QtHelp', 'PyQt5.QtLocation',
    'easyocr', 'torch', 'torchvision', 'torchaudio', 'torchtext',
    'stanza',
    'matplotlib', 'scipy', 'sklearn', 'scikit-image',
    'pandas', 'pygame', 'pyo',
    'tensorflow', 'keras', 'IPython', 'notebook', 'jupyter',
    'sphinx', 'lark', 'rich', 'pygments', 'jedi', 'parso',
    'zmq', 'bcrypt', 'nacl',
    'tkinter', 'unittest', 'test', 'tests', 'doctest',
    'ninja', 'python_bidi', 'chardet',
]

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['runtime_hook.py'],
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
