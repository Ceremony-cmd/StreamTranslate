"""Agent 模块 —— 工具注册中心 + ReAct 主循环。

独立于 UI 层，不依赖 PyQt。主循环跑在普通线程 / QThread 都行。

典型用法：
    from agent import Agent, default_tools
    a = Agent(tools=default_tools(), translator=my_translator)
    reply = a.run("帮我看看项目里有哪些 .py 文件")
"""
from __future__ import annotations

from agent.tools import ToolRegistry, Tool, default_tools
from agent.loop import Agent, AgentLoopError

__all__ = ["ToolRegistry", "Tool", "default_tools", "Agent", "AgentLoopError"]
