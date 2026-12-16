"""Internet search: the web_search tool, the tool loop and how results are spoken."""

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from server.assistant import MAX_TOOL_ROUNDS, VoiceAssistant
from server.config import ConfigError, Settings
from server.context import build_system_prompt
from server.farm import FarmProfile
from server.hindi import prepare_for_speech
from server.language import prepare_english_for_speech
from server.llm import LLMError, OllamaChat, OpenAICompatChat, ToolCall, ToolReply
from server.main import create_app
from server.monitor import FarmMonitor
from server.search import (
    WEB_SEARCH_TOOL,
    DuckDuckGoSearch,
    SearchError,
    SearchResult,
    format_results,
)
from tests.conftest import FakeLLM, FakeSTT, FakeTTS

WHEAT = SearchResult(
    "Wheat mandi bhav today",
    "https://www.commodityonline.com/mandiprices/wheat",
    "Wheat average price ₹2,811/qtl on 9 Dec.",
)


class FakeSearch:
    name = "fake"

    def __init__(self, results: list[SearchResult] | None = None, fail: bool = False) -> None:
        self.results = [WHEAT] if results is None else results
        self.fail = fail
        self.queries: list[str] = []

    def search(self, query: str, *, max_results: int = 4) -> list[SearchResult]:
        self.queries.append(query)
        if self.fail:
            raise SearchError("network down")
        return self.results[:max_results]


class FakeToolLLM(FakeLLM):
    """Replies from a script: each item is text, or a list of (tool name, arguments)."""

    def __init__(self, script: list[Any]) -> None:
        super().__init__()
        self.script = list(script)
        self.tool_calls: list[tuple[list[dict], list[dict]]] = []

    def chat_with_tools(self, messages: list[dict], tools: list[dict]) -> ToolReply:
        self.tool_calls.append((list(messages), tools))
        step = self.script.pop(0)
        if isinstance(step, str):
            return ToolReply(step)
        return ToolReply("", [ToolCall(name, args) for name, args in step])

    def tool_messages(self, reply: ToolReply, results: list[str]) -> list[dict]:
        return [
            {"role": "assistant", "content": "", "tool_calls": [c.name for c in reply.tool_calls]},
            *({"role": "tool", "content": r} for r in results),
        ]


def make(monitor: FarmMonitor, llm: FakeLLM, search: FakeSearch | None) -> VoiceAssistant:
    return VoiceAssistant(
        FakeSTT(), llm, {"hi": FakeTTS(), "en": FakeTTS()}, monitor, search=search
    )


# ------------------------------------------------------------ tool loop


def test_farm_question_is_answered_without_searching(monitor: FarmMonitor) -> None:
    llm = FakeToolLLM(["Your paddy field has low nitrogen."])
    search = FakeSearch()
    turn = make(monitor, llm, search).handle_text("s", "How is my paddy?", "en")
    assert turn.reply == "Your paddy field has low nitrogen."
    assert search.queries == [] and turn.sources == [] and "search_s" not in turn.timings
    assert llm.tool_calls[0][1] == [WEB_SEARCH_TOOL]  # the tool was offered


def test_model_searches_then_answers_from_the_results(monitor: FarmMonitor) -> None:
    llm = FakeToolLLM(
        [[("web_search", {"query": "wheat mandi price today"})], "Wheat is ₹2,811/qtl today."]
    )
    search = FakeSearch()
    va = make(monitor, llm, search)
    turn = va.handle_text("s", "What is the wheat price?", "en")
    assert search.queries == ["wheat mandi price today"]
    # The search results were handed back to the model as a tool message.
    second_messages = llm.tool_calls[1][0]
    assert second_messages[-1]["role"] == "tool" and "₹2,811/qtl" in second_messages[-1]["content"]
    assert turn.reply == "Wheat is ₹2,811/qtl today."
    assert turn.sources == ["commodityonline.com"] and "search_s" in turn.timings
    # The voice says rupees and per quintal.
    assert va.voices["en"].spoken[-1][0] == "Wheat is 2,811 rupees per quintal today."
    # Only the question and the answer are remembered, not the search results.
    assert [m["role"] for m in va.session("s").history] == ["user", "assistant"]


def test_failed_search_is_reported_to_the_model(monitor: FarmMonitor) -> None:
    llm = FakeToolLLM([[("web_search", {"query": "rain Nashik"})], "Sorry, I could not check."])
    turn = make(monitor, llm, FakeSearch(fail=True)).handle_text("s", "Will it rain?", "en")
    assert "search failed" in llm.tool_calls[1][0][-1]["content"]
    assert turn.reply == "Sorry, I could not check." and turn.error is None


def test_no_results_and_unknown_tools(monitor: FarmMonitor) -> None:
    llm = FakeToolLLM(
        [[("web_search", {"query": "x"}), ("open_door", {}), ("web_search", {})], "Not found."]
    )
    make(monitor, llm, FakeSearch(results=[])).handle_text("s", "?", "en")
    tool_results = [m["content"] for m in llm.tool_calls[1][0] if m["role"] == "tool"]
    # At most two calls per round are run; empty results and unknown tools are explained.
    assert tool_results[0].startswith("No results found for this search.")
    assert tool_results[1] == "This tool is not available. Answer without it."


def test_the_last_round_must_answer(monitor: FarmMonitor) -> None:
    search_again = [("web_search", {"query": "more"})]
    llm = FakeToolLLM([search_again] * MAX_TOOL_ROUNDS + ["Final answer."])
    turn = make(monitor, llm, FakeSearch()).handle_text("s", "Tell me everything", "en")
    assert turn.reply == "Final answer."
    assert [tools for _, tools in llm.tool_calls][-1] == []  # no tools offered at the end
    assert len(llm.tool_calls) == MAX_TOOL_ROUNDS + 1


def test_llm_failure_during_tool_loop(monitor: FarmMonitor) -> None:
    class Broken(FakeToolLLM):
        def chat_with_tools(self, messages, tools):
            raise LLMError("model offline")

    turn = make(monitor, Broken([]), FakeSearch()).handle_text("s", "price?", "en")
    assert turn.error == "model offline" and "trouble" in turn.reply


def test_search_needs_a_tool_capable_model(monitor: FarmMonitor) -> None:
    va = make(monitor, FakeLLM(), FakeSearch())  # FakeLLM has no chat_with_tools
    assert va.search is None
    assert va.handle_text("s", "धान का हाल?").reply == FakeLLM().reply


# -------------------------------------------------------------- prompts


def test_prompt_rules_with_and_without_web_search(
    profile: FarmProfile, monitor: FarmMonitor
) -> None:
    _, statuses, alerts = monitor.current()
    for lang, refuse, dose in (
        ("en", "help with information about their fields", "even if a web page mentions one"),
        ("hi", "खेत की जानकारी में मदद करते हो", "चाहे इंटरनेट पर मात्रा लिखी हो"),
    ):
        offline = build_system_prompt(profile, statuses, alerts, source="demo", lang=lang)
        online = build_system_prompt(
            profile, statuses, alerts, source="demo", lang=lang, web_search=True
        )
        assert "web_search" not in offline and refuse in offline
        assert "web_search" in online and refuse not in online and dose in online


# ------------------------------------------------------- model clients


def test_ollama_tool_calls_round_trip() -> None:
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        call = {"function": {"name": "web_search", "arguments": {"query": "wheat price"}}}
        return httpx.Response(200, json={"message": {"content": "", "tool_calls": [call]}})

    chat = OllamaChat("http://ollama", "qwen3.5:4b", transport=httpx.MockTransport(handler))
    reply = chat.chat_with_tools([{"role": "user", "content": "price?"}], [WEB_SEARCH_TOOL])
    assert bodies[0]["tools"] == [WEB_SEARCH_TOOL]
    assert reply.tool_calls == [ToolCall("web_search", {"query": "wheat price"})]
    follow_up = chat.tool_messages(reply, ["1. Wheat ₹2,811"])
    assert follow_up[0]["tool_calls"][0]["function"]["name"] == "web_search"
    assert follow_up[1] == {"role": "tool", "tool_name": "web_search", "content": "1. Wheat ₹2,811"}


def test_openai_tool_calls_round_trip() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        call = {"id": "call_1", "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "rain"}'}}  # fmt: skip
        message = {"content": None, "tool_calls": [call]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    chat = OpenAICompatChat("https://api.example/v1", "m", "k",
                            transport=httpx.MockTransport(handler))  # fmt: skip
    reply = chat.chat_with_tools([{"role": "user", "content": "rain?"}], [WEB_SEARCH_TOOL])
    assert reply.tool_calls == [ToolCall("web_search", {"query": "rain"}, "call_1")]
    follow_up = chat.tool_messages(reply, ["Rain likely"])
    assert follow_up[0]["tool_calls"][0]["function"]["arguments"] == '{"query": "rain"}'
    assert follow_up[1] == {"role": "tool", "tool_call_id": "call_1", "content": "Rain likely"}


# -------------------------------------------------------------- search


def test_format_results_and_sources() -> None:
    assert format_results([]).startswith("No results found for this search.")
    text = format_results([WHEAT, SearchResult("Relative", "/go/v1/abc", "snippet")])
    assert text.startswith("1. Wheat mandi bhav today (source: commodityonline.com): Wheat")
    assert "2. Relative: snippet" in text
    assert len(format_results([WHEAT] * 50, max_chars=300)) == 300


def test_duckduckgo_maps_results_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import ddgs
    from ddgs.exceptions import DDGSException

    behaviour: dict[str, Any] = {}

    class FakeDDGS:
        def __init__(self, timeout: int) -> None:
            pass

        def text(self, query, region, max_results):
            behaviour["region"] = region
            if "raise" in behaviour:
                raise behaviour["raise"]
            if behaviour.pop("fail_once", None):
                raise DDGSException("No results found.")
            return [{"title": "T", "href": "https://www.a.in/x", "body": "B"}] * 9

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    results = DuckDuckGoSearch().search("q", max_results=2)
    assert results == [SearchResult("T", "https://www.a.in/x", "B")] * 2
    assert behaviour["region"] == "in-en" and results[0].source == "a.in"
    behaviour["raise"] = DDGSException("No results found.")
    assert DuckDuckGoSearch(retry_delay_s=0).search("q") == []  # retried once, still empty
    behaviour["calls"] = 0
    behaviour.pop("raise")
    behaviour["fail_once"] = DDGSException("No results found.")
    assert len(DuckDuckGoSearch(retry_delay_s=0).search("q", max_results=1)) == 1
    behaviour["raise"] = DDGSException("ratelimit")
    with pytest.raises(SearchError):
        DuckDuckGoSearch().search("q")


# ------------------------------------------------- speech and settings


def test_prices_and_web_addresses_are_spoken_naturally() -> None:
    english = "Wheat is ₹2,811/qtl today (source: https://www.commodityonline.com/x). Rs. 28.1/kg"
    assert prepare_english_for_speech(english) == (
        "Wheat is 2,811 rupees per quintal today. 28.1 rupees per kilogram"
    )
    hindi = "गेहूं का भाव ₹2,811/qtl है (स्रोत: www.krashimitra.in)।"
    assert prepare_for_speech(hindi) == "गेहूं का भाव दो हज़ार आठ सौ ग्यारह रुपये प्रति क्विंटल है।"
    assert prepare_english_for_speech("See https://agmarknet.gov.in.") == "See."


def test_web_search_settings() -> None:
    assert Settings.from_env({}).web_search == "duckduckgo"
    assert Settings.from_env({"WEB_SEARCH": "off"}).web_search == "off"
    for bad in ({"WEB_SEARCH": "google"}, {"SEARCH_MAX_RESULTS": "50"}):
        with pytest.raises(ConfigError):
            Settings.from_env(bad)


def test_api_reports_sources_and_search(monitor: FarmMonitor) -> None:
    llm = FakeToolLLM([[("web_search", {"query": "wheat"})], "Wheat is ₹2,811/qtl."])
    va = make(monitor, llm, FakeSearch())
    with TestClient(create_app(Settings.from_env({}), va, background=False)) as client:
        assert client.get("/api/health").json()["web_search"] == "fake"
        body = client.post("/api/ask", json={"session_id": "a", "text": "wheat?", "lang": "en"})
        assert body.json()["sources"] == ["commodityonline.com"]
        assert "search_s" in body.json()["timings"]


def test_prompt_tells_the_model_todays_date(profile: FarmProfile, monitor: FarmMonitor) -> None:
    from datetime import date

    _, statuses, alerts = monitor.current()
    day = date(2026, 12, 11)
    en = build_system_prompt(profile, statuses, alerts, source="demo", lang="en", today=day)
    hi = build_system_prompt(profile, statuses, alerts, source="demo", lang="hi", today=day)
    assert "Today's date: 11 December 2026." in en
    assert "आज की तारीख: 11 दिसंबर 2026।" in hi
