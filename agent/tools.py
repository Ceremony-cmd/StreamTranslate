"""工具注册中心。

每个工具用 JSON Schema 风格的 description + parameters 描述，
供 LLM 在 tool_calls 模式下理解"能调什么、参数怎么传"。
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


# ─────────────────────────────────────────────────────────────
# 数据结构
# ─────────────────────────────────────────────────────────────

@dataclass
class Tool:
    """单个工具的元信息 + 执行函数。"""
    name: str
    description: str
    parameters: dict           # JSON Schema 风格的参数定义
    func: Callable[..., Any]   # 实际执行函数，返回 str（或能 str() 的对象）
    allowed: bool = True       # 紧急时刻可整体禁用（比如安全审计）


class ToolRegistry:
    """注册中心：装饰器注册 + 按名查找 + 导出给 LLM 的 schema 列表。"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str,
                 parameters: dict | None = None):
        """装饰器：把函数注册成工具。

        @registry.register(
            name="run_command",
            description="执行 PowerShell 命令",
            parameters={"cmd": {"type": "string", "description": "命令"}}
        )
        def run_command(cmd: str) -> str: ...
        """
        def _wrap(func: Callable) -> Callable:
            self._tools[name] = Tool(
                name=name,
                description=description,
                parameters=parameters or {"type": "object", "properties": {}},
                func=func,
            )
            return func
        return _wrap

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list(self) -> list[Tool]:
        return list(self._tools.values())

    def schemas(self) -> list[dict]:
        """导出给 LLM 的 tools 参数（OpenAI 格式）。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values() if t.allowed
        ]

    def execute(self, name: str, args: dict) -> str:
        """按名执行工具，返回 str 结果（含错误信息）。"""
        tool = self._tools.get(name)
        if tool is None:
            return f"[tool_not_found] {name}"
        if not tool.allowed:
            return f"[tool_disabled] {name}"
        try:
            result = tool.func(**args)
            s = str(result)
            # 截断过长输出（避免塞爆 LLM 上下文）
            if len(s) > 8000:
                s = s[:4000] + "\n... [truncated]\n" + s[-4000:]
            return s
        except Exception as e:
            return f"[tool_error] {name}: {type(e).__name__}: {e}"


# ─────────────────────────────────────────────────────────────
# 默认工具集合
# ─────────────────────────────────────────────────────────────

def default_tools() -> ToolRegistry:
    """返回一个预装好常用工具的注册中心。"""
    reg = ToolRegistry()

    # ── run_command ──────────────────────────────────────────
    @reg.register(
        name="run_command",
        description=(
            "执行一条 PowerShell 命令并返回 stdout/stderr。"
            "注意：不要执行会弹交互界面的命令（如 python 不带 -c 的 REPL）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "cmd": {"type": "string", "description": "要执行的 PowerShell 命令"},
                "timeout": {"type": "integer", "description": "超时秒数，默认 10", "default": 10},
            },
            "required": ["cmd"],
        },
    )
    def run_command(cmd: str, timeout: int = 10) -> str:
        try:
            cp = subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                capture_output=True, text=True, timeout=timeout,
                encoding="utf-8", errors="replace",
            )
            out = cp.stdout
            if cp.stderr:
                out += ("\n[stderr]\n" + cp.stderr) if out else cp.stderr
            return out.strip() or f"(exit {cp.returncode}, no output)"
        except subprocess.TimeoutExpired:
            return f"[timeout] {timeout}s 内没跑完"

    # ── read_file ────────────────────────────────────────────
    @reg.register(
        name="read_file",
        description="读取文本文件内容并返回。尽量一次读 500 行以内，大文件请指定 offset/limit。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "绝对或相对路径"},
                "offset": {"type": "integer", "description": "起始行号（从 1 开始），默认 1", "default": 1},
                "limit": {"type": "integer", "description": "最多读几行，默认 500", "default": 500},
            },
            "required": ["path"],
        },
    )
    def read_file(path: str, offset: int = 1, limit: int = 500) -> str:
        p = Path(path)
        if not p.exists():
            return f"[not_found] {path}"
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception as e:
            return f"[read_error] {e}"
        start = max(0, offset - 1)
        end = min(len(lines), start + limit)
        out = "\n".join(f"{i+1:4d} {lines[i]}" for i in range(start, end))
        return out or "(空文件)"

    # ── write_file ───────────────────────────────────────────
    @reg.register(
        name="write_file",
        description="把文本写入文件（覆盖）。会自动创建父目录。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "绝对或相对路径"},
                "content": {"type": "string", "description": "要写入的文本"},
            },
            "required": ["path", "content"],
        },
    )
    def write_file(path: str, content: str) -> str:
        p = Path(path)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"[ok] 写入 {len(content)} 字符到 {p.resolve()}"
        except Exception as e:
            return f"[write_error] {e}"

    # ── list_dir ─────────────────────────────────────────────
    @reg.register(
        name="list_dir",
        description="列出一个目录下的文件和子目录。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "目录路径，默认 '.'", "default": "."},
                "pattern": {"type": "string", "description": "glob 过滤，如 '*.py'；默认不过滤", "default": ""},
            },
            "required": [],
        },
    )
    def list_dir(path: str = ".", pattern: str = "") -> str:
        p = Path(path)
        if not p.exists() or not p.is_dir():
            return f"[not_dir] {path}"
        items = list(p.glob(pattern)) if pattern else list(p.iterdir())
        items.sort(key=lambda x: (not x.is_dir(), x.name.lower()))
        lines = []
        for it in items:
            tag = "[DIR] " if it.is_dir() else "      "
            size = f"{it.stat().st_size:>8}" if it.is_file() else "        -"
            lines.append(f"{tag}{size}  {it.name}")
        return "\n".join(lines) or "(空目录)"

    # ── ocr_region ───────────────────────────────────────────
    @reg.register(
        name="ocr_region",
        description="对屏幕指定矩形区域做 OCR 识别并返回识别到的文字。",
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "左上角 x 坐标"},
                "y": {"type": "integer", "description": "左上角 y 坐标"},
                "w": {"type": "integer", "description": "宽度（像素）"},
                "h": {"type": "integer", "description": "高度（像素）"},
            },
            "required": ["x", "y", "w", "h"],
        },
    )
    def ocr_region(x: int, y: int, w: int, h: int) -> str:
        try:
            import mss
            from ocr_engine import OcrEngine
            with mss.mss() as sct:
                mon = {"left": x, "top": y, "width": w, "height": h}
                shot = sct.grab(mon)
                import numpy as np
                arr = np.array(shot.rgb, dtype=np.uint8).reshape(h, w, 3)
            engine = OcrEngine()
            text = engine.extract_arr(arr) or ""
            return text.strip() or "(未识别到文字)"
        except Exception as e:
            return f"[ocr_error] {type(e).__name__}: {e}"

    return reg
