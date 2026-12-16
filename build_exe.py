"""PyInstaller wrapper that pre-imports onnxruntime and disables isolated subprocess."""
import sys
import os

# 1. Pre-import onnxruntime so its DLLs land before PyQt5
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass

# 2. Monkey-patch PyInstaller isolated module to run functions in-process
import PyInstaller.isolated._parent as _parent

_original_call = _parent.call

def _inproc_call(function, *args, **kwargs):
    """Run the function in the current process instead of a subprocess."""
    return function(*args, **kwargs)

_parent.call = _inproc_call

# Also patch the Python.call method which is used by some code paths
_original_python_call = _parent.Python.call

def _inproc_python_call(self, function, *args, **kwargs):
    if self._already_isolated:
        return function(*args, **kwargs)
    return function(*args, **kwargs)

_parent.Python.call = _inproc_python_call

# 3. Now delegate to PyInstaller main
from PyInstaller.__main__ import run


def _patch_msvc_runtime():
    """PyQt5 自带的旧版 MSVCP140.dll (14.26) 会覆盖系统新版运行库，
    导致 onnxruntime 1.32 导入时在 MSVCP140.dll 内访问冲突 (0xC0000005)。
    打包后用系统 System32 里的新版运行库替换输出目录中的旧版。"""
    import glob
    import shutil

    sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    dist = "dist"
    argv = sys.argv
    if "--distpath" in argv:
        idx = argv.index("--distpath")
        if idx + 1 < len(argv):
            dist = argv[idx + 1]
    dist = os.path.abspath(dist)
    targets = {}
    for name in ("msvcp140.dll", "msvcp140_1.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll"):
        src = os.path.join(sys32, name)
        if os.path.exists(src):
            targets[name.lower()] = src
    if not os.path.isdir(dist):
        return
    for root, _dirs, files in os.walk(dist):
        for f in files:
            src = targets.get(f.lower())
            if src:
                dst = os.path.join(root, f)
                shutil.copy2(src, dst)
                print(f"[patch] replaced {dst}")


if __name__ == "__main__":
    run()
    _patch_msvc_runtime()
