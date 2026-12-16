import json

import httpx
import pytest

from server.llm import LLMError, OllamaChat, OpenAICompatChat, strip_thinking

MESSAGES = [{"role": "user", "content": "नमस्ते"}]


def test_ollama_sends_options_and_disables_thinking() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": " नमस्ते जी "}})

    chat = OllamaChat("http://ollama", "qwen3.5:4b", num_ctx=4096, keep_alive="30m",
                      transport=httpx.MockTransport(handler))  # fmt: skip
    assert chat.chat(MESSAGES) == "नमस्ते जी"
    assert seen["think"] is False and seen["stream"] is False
    assert seen["options"]["num_ctx"] == 4096 and seen["keep_alive"] == "30m"


def test_ollama_retries_without_think_for_models_that_reject_it() -> None:
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "model does not support think"})
        return httpx.Response(200, json={"message": {"content": "ठीक"}})

    chat = OllamaChat("http://ollama", "llama3.2:3b", transport=httpx.MockTransport(handler))
    assert chat.chat(MESSAGES) == "ठीक"
    assert chat.chat(MESSAGES) == "ठीक"
    assert len(bodies) == 3  # one rejected attempt, then the flag is never sent again


@pytest.mark.parametrize(("status", "match"), [(404, "not installed"), (500, "error 500")])
def test_ollama_errors(status: int, match: str) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(status, text="boom"))
    with pytest.raises(LLMError, match=match):
        OllamaChat("http://ollama", "x", transport=transport).chat(MESSAGES)


def test_ollama_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="not reachable"):
        OllamaChat("http://ollama", "x", transport=httpx.MockTransport(handler)).chat(MESSAGES)


def test_openai_compatible_backend() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer secret"
        return httpx.Response(200, json={"choices": [{"message": {"content": "जी हाँ"}}]})

    chat = OpenAICompatChat("https://api.example/v1", "m", "secret",
                            transport=httpx.MockTransport(handler))  # fmt: skip
    assert chat.chat(MESSAGES) == "जी हाँ"


def test_strip_thinking() -> None:
    assert strip_thinking("<think>soch</think>\nजवाब") == "जवाब"
    assert strip_thinking("जवाब") == "जवाब"
