"""调用外部大模型 API（OpenAI 兼容的 /chat/completions 接口）。

这样除了本地 Ollama，还可以用 DeepSeek / OpenAI / Moonshot 等任何提供
OpenAI 兼容接口的服务来替代本地模型，用于翻译和对话。
"""
from __future__ import annotations

import json
from typing import Callable

import requests


class ApiClient:
    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def validate(self) -> tuple[bool, str]:
        """用一次最小请求验证密钥与模型是否可用。返回 (是否可用, 提示文案)。"""
        try:
            r = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                    "stream": False,
                },
                timeout=30,
            )
        except requests.RequestException as e:
            return False, f"网络错误：{e}"

        if r.status_code == 200:
            return True, ""

        body = r.text[:200]
        if r.status_code in (401, 403):
            return False, f"密钥无效（HTTP {r.status_code}），请检查 API Key"
        if r.status_code == 404:
            return False, f"接口或模型不存在（HTTP 404）：{self.model}"
        if r.status_code == 429:
            return False, "请求过于频繁或额度不足（HTTP 429）"
        return False, f"请求失败（HTTP {r.status_code}）：{body}"

    def chat(self, messages: list[dict],
             on_chunk: Callable[[str], None]) -> str:
        """流式对话，走 OpenAI 兼容的 SSE 返回。"""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": 0.7,
            "top_p": 0.9,
        }
        parts: list[str] = []
        with requests.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
            stream=True,
            timeout=300,
        ) as r:
            r.raise_for_status()
            for raw_line in r.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if delta:
                    parts.append(delta)
                    on_chunk(delta)
        return "".join(parts).strip()
