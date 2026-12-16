"""Chat model clients: local Ollama (default) or any OpenAI-compatible API.

Both clients can also offer the model *tools* (function calling): the model
answers either with text, or with a request such as
``web_search(query="wheat mandi price")``. The caller runs the tool and
sends the result back with :meth:`tool_messages`, and the model then writes
its final answer.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

Message = dict[str, Any]


class LLMError(RuntimeError):
    """Raised when the language model cannot produce an answer."""


@dataclass(frozen=True)
class ToolCall:
    """The model asking to run a tool."""

    name: str
    arguments: dict[str, Any]
    id: str = ""


@dataclass(frozen=True)
class ToolReply:
    """A model reply that is either text or a list of tool calls."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    """Anything that can answer a list of chat messages."""

    def chat(self, messages: list[Message]) -> str:
        """Return the assistant's reply text."""
        ...


class ToolChatModel(ChatModel, Protocol):
    """A chat model that can also request tools."""

    def chat_with_tools(self, messages: list[Message], tools: list[dict]) -> ToolReply:
        """Return text, or the tools the model wants to run (empty *tools*: text only)."""
        ...

    def tool_messages(self, reply: ToolReply, results: list[str]) -> list[Message]:
        """The messages that hand *results* (one per tool call) back to the model."""
        ...


def _arguments(raw: Any) -> dict[str, Any]:
    """Tool arguments arrive as a dict (Ollama) or a JSON string (OpenAI)."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


class OllamaChat:
    """Calls Ollama's ``/api/chat`` (non-streaming; replies are one or two sentences)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        temperature: float = 0.3,
        num_ctx: int = 4096,
        keep_alive: str = "30m",
        timeout_s: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """*transport* lets tests replace the network with ``httpx.MockTransport``."""
        self.model = model
        self._options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": 200}
        self._keep_alive = keep_alive
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport)
        self._think: bool | None = False

    def _body(
        self, messages: list[Message], tools: list[dict] | None = None, *, stream: bool = False
    ) -> dict:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self._keep_alive,
            "options": self._options,
        }
        if tools:
            body["tools"] = tools
        if self._think is not None:
            # Qwen 3.x "thinks" before answering by default; that only adds latency here.
            body["think"] = self._think
        return body

    def _post(self, messages: list[Message], tools: list[dict] | None = None) -> httpx.Response:
        return self._client.post("/api/chat", json=self._body(messages, tools))

    def stream_with_tools(
        self, messages: list[Message], tools: list[dict]
    ) -> Iterator[str | ToolReply]:
        """Stream the reply: text pieces as they are written, then one final :class:`ToolReply`.

        Speaking can start with the first sentence instead of waiting for the
        whole answer. Closing the iterator early closes the connection, which
        makes Ollama stop generating.
        """
        for attempt in range(2):
            body = self._body(messages, tools, stream=True)
            try:
                with self._client.stream("POST", "/api/chat", json=body) as response:
                    if response.status_code != 200:
                        text = response.read().decode("utf-8", "replace")
                        if (
                            response.status_code == 400
                            and "think" in text
                            and self._think is not None
                            and attempt == 0
                        ):
                            self._think = None  # this model rejects the flag; retry without it
                            continue
                        if response.status_code == 404:
                            raise LLMError(f"Model {self.model!r} is not installed in Ollama")
                        raise LLMError(f"Ollama error {response.status_code}: {text[:200]}")
                    content: list[str] = []
                    calls: list[ToolCall] = []
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        if chunk.get("error"):
                            raise LLMError(f"Ollama error: {chunk['error']}")
                        message = chunk.get("message") or {}
                        piece = message.get("content") or ""
                        if piece:
                            content.append(piece)
                            yield piece
                        calls += [
                            ToolCall(
                                name=str(c.get("function", {}).get("name", "")),
                                arguments=_arguments(c.get("function", {}).get("arguments")),
                            )
                            for c in message.get("tool_calls") or []
                        ]
                        if chunk.get("done"):
                            break
                    yield ToolReply("".join(content).strip(), calls)
                    return
            except httpx.HTTPError as exc:
                raise LLMError(f"Ollama is not reachable: {exc}") from exc

    def _message(self, messages: list[Message], tools: list[dict] | None = None) -> dict:
        try:
            response = self._post(messages, tools)
            if response.status_code == 400 and "think" in response.text and self._think is not None:
                self._think = None  # this model does not support the flag; stop sending it
                response = self._post(messages, tools)
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama is not reachable: {exc}") from exc
        if response.status_code == 404:
            raise LLMError(f"Model {self.model!r} is not installed in Ollama")
        if response.status_code != 200:
            raise LLMError(f"Ollama error {response.status_code}: {response.text[:200]}")
        return response.json().get("message") or {}

    def chat(self, messages: list[Message]) -> str:
        """Send *messages* and return the reply text."""
        return str(self._message(messages).get("content", "")).strip()

    def chat_with_tools(self, messages: list[Message], tools: list[dict]) -> ToolReply:
        """Send *messages* offering *tools*; the reply is text or tool calls."""
        message = self._message(messages, tools)
        calls = [
            ToolCall(
                name=str(c.get("function", {}).get("name", "")),
                arguments=_arguments(c.get("function", {}).get("arguments")),
            )
            for c in message.get("tool_calls") or []
        ]
        return ToolReply(str(message.get("content", "")).strip(), calls)

    def tool_messages(self, reply: ToolReply, results: list[str]) -> list[Message]:
        """Echo the tool calls, then one ``tool`` message per result (Ollama format)."""
        calls = [{"function": {"name": c.name, "arguments": c.arguments}} for c in reply.tool_calls]
        return [
            {"role": "assistant", "content": reply.content, "tool_calls": calls},
            *(
                {"role": "tool", "tool_name": c.name, "content": result}
                for c, result in zip(reply.tool_calls, results, strict=True)
            ),
        ]

    def warm_up(self) -> None:
        """Load the model into GPU memory so the first real question is fast."""
        self.chat([{"role": "user", "content": "नमस्ते"}])


class OpenAICompatChat:
    """Any OpenAI-compatible ``/chat/completions`` endpoint (cloud or self-hosted)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        *,
        temperature: float = 0.3,
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """*base_url* includes the version prefix, e.g. ``https://api.example.com/v1``."""
        self.model = model
        self._temperature = temperature
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url, headers=headers, timeout=timeout_s, transport=transport
        )

    def _message(self, messages: list[Message], tools: list[dict] | None = None) -> dict:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": 200,
        }
        if tools:
            body["tools"] = tools
        try:
            response = self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM API is not reachable: {exc}") from exc
        if response.status_code != 200:
            raise LLMError(f"LLM API error {response.status_code}: {response.text[:200]}")
        try:
            message = response.json()["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM API returned an unexpected response") from exc
        if not isinstance(message, dict):
            raise LLMError("LLM API returned an unexpected response")
        return message

    def chat(self, messages: list[Message]) -> str:
        """Send *messages* and return the reply text."""
        return str(self._message(messages).get("content") or "").strip()

    def chat_with_tools(self, messages: list[Message], tools: list[dict]) -> ToolReply:
        """Send *messages* offering *tools*; the reply is text or tool calls."""
        message = self._message(messages, tools)
        calls = [
            ToolCall(
                name=str(c.get("function", {}).get("name", "")),
                arguments=_arguments(c.get("function", {}).get("arguments")),
                id=str(c.get("id", "")),
            )
            for c in message.get("tool_calls") or []
        ]
        return ToolReply(str(message.get("content") or "").strip(), calls)

    def tool_messages(self, reply: ToolReply, results: list[str]) -> list[Message]:
        """Echo the tool calls, then one ``tool`` message per result (OpenAI format)."""
        calls = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for c in reply.tool_calls
        ]
        return [
            {"role": "assistant", "content": reply.content or None, "tool_calls": calls},
            *(
                {"role": "tool", "tool_call_id": c.id, "content": result}
                for c, result in zip(reply.tool_calls, results, strict=True)
            ),
        ]

    def warm_up(self) -> None:
        """Nothing to load for a remote API."""


def strip_thinking(text: str) -> str:
    """Remove a ``<think>…</think>`` block some models emit even when asked not to."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()
