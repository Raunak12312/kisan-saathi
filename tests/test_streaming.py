"""Streaming turns: sentences are spoken as soon as the model writes them."""

import io
import json
import wave

import httpx
from fastapi.testclient import TestClient

from server.assistant import (
    MAX_SENTENCES,
    VoiceAssistant,
    collect_turn,
    complete_sentences,
    join_wavs,
)
from server.config import Settings
from server.language import phrase
from server.llm import OllamaChat, ToolCall, ToolReply
from server.main import create_app
from server.monitor import FarmMonitor
from server.search import WEB_SEARCH_TOOL
from tests.conftest import FakeLLM, FakeSTT, FakeTTS
from tests.test_search import FakeSearch, FakeToolLLM


class FakeStreamingLLM(FakeLLM):
    """Streams its reply in small pieces and records whether the stream was closed early."""

    def __init__(self, reply: str, tool_calls: list[ToolCall] | None = None) -> None:
        super().__init__(reply)
        self.pieces_sent = 0
        self.closed_early = False
        self._tool_calls = tool_calls or []

    def chat_with_tools(self, messages, tools):  # not used when streaming
        raise AssertionError("streaming should be used")

    def tool_messages(self, reply, results):
        return [{"role": "tool", "content": r} for r in results]

    def stream_with_tools(self, messages, tools):
        self.calls.append(messages)
        calls, self._tool_calls = self._tool_calls, []
        if calls:
            yield ToolReply("", calls)
            return
        words = self.reply.split(" ")
        try:
            for i, word in enumerate(words):
                self.pieces_sent += 1
                yield word + (" " if i < len(words) - 1 else "")
            yield ToolReply(self.reply)
        except GeneratorExit:
            self.closed_early = True
            raise


def make(monitor: FarmMonitor, llm, search=None) -> VoiceAssistant:
    return VoiceAssistant(
        FakeSTT(), llm, {"hi": FakeTTS(), "en": FakeTTS()}, monitor, search=search
    )


def test_complete_sentences() -> None:
    assert complete_sentences("पहला वाक्य। दूसरा") == (["पहला वाक्य।"], "दूसरा")
    assert complete_sentences("It is 6.5 now") == ([], "It is 6.5 now")  # no split in numbers
    assert complete_sentences("One. Two? Three! ") == (["One.", "Two?", "Three!"], "")
    assert complete_sentences("<think>hmm. ok") == ([], "<think>hmm. ok")  # wait for </think>
    assert complete_sentences("<think>x</think>Hi. there") == (["Hi."], "there")


def test_join_wavs() -> None:
    one = FakeTTS().synthesize("a")
    joined = join_wavs([one, one, one])
    with wave.open(io.BytesIO(joined)) as w:
        assert w.getnframes() == 3 * 160
    assert join_wavs([one]) == one and join_wavs([]) == b""


def test_sentences_are_spoken_one_by_one(monitor: FarmMonitor) -> None:
    llm = FakeStreamingLLM("Nitrogen is low. Potassium is high. Check the sensor. Extra one. More.")
    va = make(monitor, llm)
    events = list(va.stream_text("s", "How are my fields?", "en"))
    kinds = [e["type"] for e in events]
    assert kinds == ["transcript", "audio", "audio", "audio", "done"]
    assert [e["text"] for e in events if e["type"] == "audio"] == [
        "Nitrogen is low.", "Potassium is high.", "Check the sensor."
    ]  # fmt: skip
    turn = events[-1]["turn"]
    assert turn.reply == "Nitrogen is low. Potassium is high. Check the sensor."
    assert "first_audio_s" in turn.timings
    # After the sentence limit the model's stream is closed, which stops generation.
    assert llm.closed_early and llm.pieces_sent < len(llm.reply.split(" "))
    assert MAX_SENTENCES == 3


def test_dose_in_a_later_sentence_stops_the_answer(monitor: FarmMonitor) -> None:
    llm = FakeStreamingLLM("Use urea for paddy. Apply 50 kg per acre. Water well.")
    va = make(monitor, llm)
    turn = collect_turn(va.stream_text("s", "urea?", "en"))
    assert turn.reply == "Use urea for paddy. " + phrase("en", "dose_blocked")
    assert turn.moderation == "dose" and not va.session("s").history
    spoken = [text for text, _ in va.voices["en"].spoken]
    assert spoken[0] == "Use urea for paddy." and "50" not in " ".join(spoken)


def test_search_says_one_moment_first(monitor: FarmMonitor) -> None:
    llm = FakeStreamingLLM(
        "Wheat is about 2,800 rupees per quintal.",
        tool_calls=[ToolCall("web_search", {"query": "wheat price"})],
    )
    va = make(monitor, llm, search=FakeSearch())
    events = list(va.stream_text("s", "wheat price?", "en"))
    kinds = [(e["type"], e.get("kind")) for e in events]
    assert kinds == [("transcript", None), ("status", None), ("audio", "filler"),
                     ("audio", "reply"), ("done", None)]  # fmt: skip
    assert events[2]["text"] == phrase("en", "searching")
    turn = collect_turn(va.stream_text("t", "wheat price?", "en"))
    # The filler is not part of the answer's text or audio.
    assert turn.reply == "Wheat is about 2,800 rupees per quintal."


def test_non_streaming_models_still_work(monitor: FarmMonitor) -> None:
    llm = FakeToolLLM(["Sentence one. Sentence two."])
    events = list(make(monitor, llm, search=FakeSearch()).stream_text("s", "hi?", "en"))
    assert [e["text"] for e in events if e["type"] == "audio"] == ["Sentence one.", "Sentence two."]


def test_ollama_streaming_client() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True and body["tools"] == [WEB_SEARCH_TOOL]
        call = {"function": {"name": "web_search", "arguments": {"query": "rain"}}}
        lines = [
            {"message": {"content": "Hel"}, "done": False},
            {"message": {"content": "lo."}, "done": False},
            {"message": {"content": "", "tool_calls": [call]}, "done": False},
            {"message": {"content": ""}, "done": True},
        ]
        return httpx.Response(200, text="\n".join(json.dumps(x) for x in lines))

    chat = OllamaChat("http://ollama", "m", transport=httpx.MockTransport(handler))
    items = list(chat.stream_with_tools([{"role": "user", "content": "x"}], [WEB_SEARCH_TOOL]))
    assert items[:2] == ["Hel", "lo."]
    assert items[-1] == ToolReply("Hello.", [ToolCall("web_search", {"query": "rain"})])


def test_ollama_streaming_retries_without_think() -> None:
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "does not support think"})
        return httpx.Response(200, text=json.dumps({"message": {"content": "ok"}, "done": True}))

    chat = OllamaChat("http://ollama", "m", transport=httpx.MockTransport(handler))
    assert list(chat.stream_with_tools([], []))[-1] == ToolReply("ok")
    assert len(bodies) == 2


def test_streaming_endpoint(monitor: FarmMonitor) -> None:
    va = make(monitor, FakeStreamingLLM("First. Second."))
    with TestClient(create_app(Settings.from_env({}), va, background=False)) as client:
        response = client.post(
            "/api/converse/stream",
            files={"audio": ("a.webm", b"How is my paddy?", "audio/webm")},
            data={"session_id": "a", "lang": "en"},
        )
        assert response.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in response.text.splitlines() if line]
        assert [e["type"] for e in events] == ["transcript", "audio", "audio", "done"]
        assert events[1]["text"] == "First." and events[1]["audio_wav_b64"]
        assert events[-1]["reply"] == "First. Second." and events[-1]["audio_wav_b64"] == ""
        blocked = client.post(
            "/api/converse/stream",
            files={"audio": ("a.webm", b"chutiya", "audio/webm")},
            data={"session_id": "a", "lang": "hi"},
        )
        first = json.loads(blocked.text.splitlines()[0])
        assert first == {"type": "transcript", "intent": "blocked", "text": "•••"}


def test_warm_up_runs_every_voice_and_whisper(monitor: FarmMonitor) -> None:
    stt = FakeSTT()
    voices = {"hi": FakeTTS(), "en": FakeTTS()}
    VoiceAssistant(stt, FakeLLM(), voices, monitor).warm_up()
    assert voices["hi"].spoken and voices["en"].spoken and stt.languages == ["hi"]
