"""Agent 主循环 —— ReAct 风格的多步工具调用。

架构：
    Agent.run(user_input)
        → 调 LLM（带 tools schema）
        → 如果 LLM 返回 tool_calls → 逐个执行 → 把结果塞回 messages → 继续循环
        → 如果 LLM 返回纯文本 → 结束，返回文本
        → 超过 max_steps 强制结束，返回提示

    LLM 调用走 translator 对象（复用 Ollama / API 双后端）。
    不依赖 PyQt，可直接在普通线程 / QThread 里跑。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import requests


SYSTEM_PROMPT = (
    "你是一个能调用工具完成任务的 AI Agent。\n"
    "规则：\n"
    "1) 需要执行操作（跑命令、读文件、OCR 等）就调用 tool_calls，不要假装已经执行了。\n"
    "2) 不需要工具时，直接用文字回答用户。\n"
    "3) 一次可以并行调用多个工具。\n"
    "4) 读取文件时先 list_dir 再 read_file，不要猜文件路径。\n"
    "5) run_command 执行 PowerShell 命令。多条命令用 ; 连接。\n"
    "6) 工具结果要仔细看，错了就换方案重试。\n"
    "7) 禁止在回答文本里写'调用工具 xxx: {...}'或任何伪工具调用格式——"
    "工具调用必须且只能通过 tool_calls 字段实现。如果你需要调用工具，就只返回 tool_calls 字段，不要在 content 里重复写一遍。\n"
    "8) 判断任务是否完成：执行完工具后，必须用工具结果验证目标是否真正达成（例如说'启动了程序'就要先 Get-Process 确认进程存在），"
    "不要在验证完成前直接声称'已完成'。\n"
)


@dataclass
class _ToolCall:
    """LLM 返回的单次工具调用。"""
    name: str
    args: dict
    tool_call_id: str = ""   # LLM 原生返回的 id，用于和后续 role="tool" 消息匹配


@dataclass
class _AssistantReply:
    """LLM 的一次完整响应。"""
    content: str
    tool_calls: list[_ToolCall] | None = None


class AgentLoopError(Exception):
    """Agent 主循环里的可预期错误（LLM 不通、JSON 解析失败等）。"""


def _parse_arguments(raw) -> dict:
    """兼容 LLM 返回的 arguments 可能是 dict / JSON 字符串 / 空。"""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return {}


class Agent:
    """ReAct Agent —— 输入一句话，多步工具调用后返回最终回答。

    用法：
        from agent import Agent, default_tools
        from translator import Translator
        t = Translator()
        t.use_ollama()
        a = Agent(translator=t, tools=default_tools())
        reply = a.run("列出项目里所有 .py 文件")
    """

    def __init__(self, translator, tools,
                 system_prompt: str = SYSTEM_PROMPT,
                 max_steps: int = 15):
        """
        Args:
            translator: translator.Translator 实例（用于调 LLM）
            tools: ToolRegistry 实例
            system_prompt: 系统提示词（可覆盖默认）
            max_steps: 主循环最多迭代多少次防止死循环
        """
        self.translator = translator
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    # ── 主入口 ────────────────────────────────────────────────

    def run(self, user_input: str,
            on_step: Callable[[str], None] | None = None,
            on_tool: Callable[[str, dict, str], None] | None = None
            ) -> str:
        """跑一轮 Agent 循环。

        Args:
            user_input: 用户输入的一句话
            on_step: 每步 LLM 思考完成时回调（用于 UI 显示）
            on_tool: 每次工具执行完回调 (tool_name, args, result)
        Returns:
            最终回答文本（LLM 最后一轮的纯文本回复）
        Raises:
            AgentLoopError: LLM 不通 / JSON 解析失败等
        """
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]

        for step in range(1, self.max_steps + 1):
            reply = self._call_llm(messages, self.tools.schemas())
            if on_step:
                on_step(f"[step {step}] assistant: {reply.content or '(tool_calls)'}")

            # 有 tool_calls → 执行工具 + 把结果塞回 messages
            if reply.tool_calls:
                messages.append(self._assistant_message_with_tools(reply))

                for tc in reply.tool_calls:
                    result = self.tools.execute(tc.name, tc.args)
                    if on_tool:
                        on_tool(tc.name, tc.args, result)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": f"step{step}_{tc.name}",
                        "content": result,
                    })
                continue

            # 没有 tool_calls → 但 content 里可能藏了伪 tool_calls
            if self._looks_like_pseudo_tool_call(reply.content or ""):
                # LLM 想调工具但没走正规通道，给它一次纠正机会
                messages.append({
                    "role": "assistant",
                    "content": reply.content or "",
                })
                messages.append({
                    "role": "user",
                    "content": (
                        "你刚才试图调用工具，但没有使用 tool_calls 字段。"
                        "工具调用必须且只能通过 tool_calls 字段实现。"
                        "请重新输出：如果你需要调用工具，返回 tool_calls；"
                        "如果不需要工具了，直接给出最终回答。"
                    ),
                })
                continue

            # 真的最终回答
            return reply.content or "(LLM 没返回内容)"

        # 超过 max_steps
        messages.append({
            "role": "user",
            "content": "你已经连续多次调用工具仍未完成任务。请基于已有结果直接给出最终回答，不要再调用工具。",
        })
        try:
            final = self._call_llm(messages, [])
            return final.content or "(已到最大步数)"
        except AgentLoopError:
            return "(已到最大步数，且 LLM 不通)"

    # ── 伪 tool_calls 检测 ──────────────────────────────────

    def _looks_like_pseudo_tool_call(self, content: str) -> bool:
        """检测 LLM 是否在 content 里写了伪工具调用（而不是走正规 tool_calls 字段）。

        典型形态：
          "调用工具 run_command: {\"cmd\": \"Start-Process xxx\"}"
          "首先，我需要调用 run_command 来执行..."
          "{\"name\": \"run_command\", \"arguments\": {...}}"

        要精确，不能误伤正常回答（比如"我刚才调用了 run_command"是回顾）。
        """
        if not content:
            return False

        tool_names = [t.name for t in self.tools.list()]
        if not tool_names:
            return False

        # 模式 1: "调用工具 <name>" + 后面跟着 JSON 或参数描述（意图是下一步动作）
        for name in tool_names:
            # "调用工具 run_command:" / "调用工具 run_command" 后面跟 JSON 或 {
            pat1 = re.compile(
                rf"调用工具\s+{re.escape(name)}\s*[:：]?\s*[\[{{\"]",
                re.IGNORECASE
            )
            if pat1.search(content):
                return True

            # "我需要调用 <name>" / "执行 <name>" / "使用 <name>" + 明显的动作意图
            pat2 = re.compile(
                rf"(?:我需要|我将|我要|需要|执行|使用)\s*(?:调用)?\s*{re.escape(name)}\s*[\(\[]",
                re.IGNORECASE
            )
            if pat2.search(content):
                return True

        # 模式 2: 纯 JSON 格式的工具调用片段（{"name": "run_command", ...}）
        # 只匹配已知工具名，避免误伤正常 JSON 内容
        names_alt = "|".join(re.escape(n) for n in tool_names)
        pat3 = re.compile(
            rf'{{\s*["\']name["\']\s*:\s*["\']({names_alt})["\']',
            re.IGNORECASE
        )
        if pat3.search(content):
            return True

        return False

    # ── 内部：调 LLM + 解析 tool_calls ─────────────────────────

    def _assistant_message_with_tools(self, reply: _AssistantReply) -> dict:
        """把 AssistantReply 转成 OpenAI 兼容的 assistant message。"""
        tool_call_items = []
        for i, tc in enumerate(reply.tool_calls or []):
            tool_call_items.append({
                "id": f"tc_{i}",
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.args, ensure_ascii=False),
                },
            })
        msg: dict = {
            "role": "assistant",
            "content": reply.content or "",
        }
        if tool_call_items:
            msg["tool_calls"] = tool_call_items
        return msg

    def _call_llm(self, messages: list[dict],
                  tools_schemas: list[dict]) -> _AssistantReply:
        """发一次非流式请求，解析完整响应（content + tool_calls）。

        根据 self.translator.mode 自动选 Ollama 直连或 API 后端。
        """
        t = self.translator
        if t.mode == "api" and t.api_backend is not None:
            return self._call_api(messages, tools_schemas)
        return self._call_ollama(messages, tools_schemas)

    # ── Ollama 直连 ───────────────────────────────────────────

    def _call_ollama(self, messages: list[dict],
                     tools_schemas: list[dict]) -> _AssistantReply:
        import config as _cfg

        normalized = [self._normalize_message_for_chat(m) for m in messages]

        payload = {
            "model": _cfg.OLLAMA_MODEL,
            "messages": normalized,
            "stream": False,
            "options": {"temperature": 0.7, "num_ctx": 8192},
        }
        if tools_schemas:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": s["function"],
                }
                for s in tools_schemas
            ]

        try:
            r = requests.post(
                f"{_cfg.OLLAMA_HOST}/api/chat",
                json=payload, timeout=120,
            )
            if r.status_code >= 400:
                body = r.text[:2000] if r.text else "(无响应体)"
                msg_summary = "; ".join(
                    f"[{m.get('role')}] len={len(str(m.get('content', '')))}"
                    for m in messages
                )
                raise AgentLoopError(
                    f"Ollama {r.status_code} {_cfg.OLLAMA_HOST}: {body}\n"
                    f"[payload摘要] model={_cfg.OLLAMA_MODEL}  "
                    f"msgs={len(messages)}  tools={len(tools_schemas)}\n"
                    f"{msg_summary}"
                )
            r.raise_for_status()
            data = r.json()
        except AgentLoopError:
            raise
        except requests.RequestException as e:
            raise AgentLoopError(f"Ollama 请求失败: {e}") from e

        msg = data.get("message") or {}
        content = msg.get("content") or ""
        raw_calls = msg.get("tool_calls") or []

        tool_calls = []
        for tc in raw_calls:
            func = tc.get("function") if isinstance(tc, dict) else None
            if func is None:
                continue
            name = func.get("name", "")
            args = _parse_arguments(func.get("arguments", "{}"))
            tool_calls.append(_ToolCall(name=name, args=args))

        return _AssistantReply(content=content,
                               tool_calls=tool_calls or None)

    @staticmethod
    def _normalize_message_for_chat(m: dict) -> dict:
        """把 OpenAI function calling 风格的 message 降级成任何 API 都接受的纯格式。

        问题：不是所有 API 都认 role="tool" 和 assistant.tool_calls。
        做法：
          - role="tool" → role="user"，内容前加 [tool_result: 工具名]
          - role="assistant" 且有 tool_calls → 展开成纯文字 content，丢掉 tool_calls 字段
        """
        role = m.get("role", "user")
        content = m.get("content", "")

        if role == "tool":
            # tool_call_id 长这样："step2_run_command"
            tc_id = m.get("tool_call_id", "tool")
            tool_name = tc_id.split("_", 1)[1] if "_" in tc_id else tc_id
            return {
                "role": "user",
                "content": f"[tool_result: {tool_name}]\n{content}",
            }

        if role == "assistant" and m.get("tool_calls"):
            calls_text = ""
            for tc in m["tool_calls"]:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                args_obj = _parse_arguments(fn.get("arguments"))
                try:
                    args_str = json.dumps(args_obj, ensure_ascii=False)
                except Exception:
                    args_str = str(fn.get("arguments", "{}"))
                calls_text += f"调用工具 {fn.get('name', '')}: {args_str}\n"
            merged = (content + "\n" + calls_text).strip() if content else calls_text.strip()
            return {"role": "assistant", "content": merged}

        return {"role": role, "content": content}

    @staticmethod
    def _ollama_normalize_message(m: dict) -> dict:
        """兼容旧版 Ollama，和上面的通用 normalize 效果一样。"""
        return Agent._normalize_message_for_chat(m)

    # ── OpenAI 兼容 API 后端 ──────────────────────────────────

    def _call_api(self, messages: list[dict],
                  tools_schemas: list[dict]) -> _AssistantReply:
        api = self.translator.api_backend
        assert api is not None

        # 跟 _call_ollama 一样做消息降级：
        # DeepSeek / 多数 OpenAI "兼容" API 在 tool_call 多步链路里对
        # role="tool" 和 assistant.tool_calls 嵌套格式不完全兼容——
        # 实测第一轮 tools 正常，第二轮混入 role="tool" 后返回 400。
        # 降级成纯 user/assistant 格式最稳。
        normalized = [self._normalize_message_for_chat(m) for m in messages]

        payload = {
            "model": api.model,
            "messages": normalized,
            "stream": False,
            "temperature": 0.7,
        }
        if tools_schemas:
            payload["tools"] = tools_schemas

        try:
            r = requests.post(
                f"{api.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload, timeout=120,
            )
            if r.status_code >= 400:
                body = r.text[:2000] if r.text else "(无响应体)"
                # 请求 payload 摘要：model + messages 条数 + 每条 role + content 长度
                msg_summary = "; ".join(
                    f"[{m.get('role')}] len={len(str(m.get('content', '')))}"
                    for m in messages
                )
                summary = (
                    f"model={api.model}  msgs={len(messages)}  "
                    f"tools={len(tools_schemas)}\n{msg_summary}"
                )
                raise AgentLoopError(
                    f"API {r.status_code}  {api.base_url}: {body}\n"
                    f"[payload摘要] {summary}"
                )
            data = r.json()
        except AgentLoopError:
            raise
        except requests.RequestException as e:
            raise AgentLoopError(f"API 请求失败: {e}") from e

        choices = data.get("choices") or []
        if not choices:
            raise AgentLoopError(f"API 响应无 choices: {json.dumps(data)[:200]}")

        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        raw_calls = msg.get("tool_calls") or []

        tool_calls = []
        for tc in raw_calls:
            func = tc.get("function") if isinstance(tc, dict) else None
            if func is None:
                continue
            name = func.get("name", "")
            args = _parse_arguments(func.get("arguments", "{}"))
            tool_calls.append(_ToolCall(name=name, args=args))

        return _AssistantReply(content=content,
                               tool_calls=tool_calls or None)

