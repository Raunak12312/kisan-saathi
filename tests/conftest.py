"""Shared fixtures: fake speech/LLM components so tests need no models or GPU."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest

from server.assistant import VoiceAssistant
from server.datasource import DemoDataSource
from server.farm import FarmProfile, load_profile
from server.llm import LLMError, Message
from server.monitor import FarmMonitor
from server.stt import Transcript

ROOT = Path(__file__).resolve().parent.parent
NOW = 1_800_000_000.0  # fixed clock for deterministic tests


class FakeSTT:
    """Returns a scripted transcript; the audio bytes are the UTF-8 text itself."""

    device = "fake"

    def __init__(self) -> None:
        self.languages: list[str | None] = []

    def transcribe(self, audio: bytes, language: str | None = None) -> Transcript:
        self.languages.append(language)
        text = audio.decode("utf-8", "replace")  # real WAV bytes (warm-up) give junk text
        return Transcript(text=text, language=language or "hi", duration_s=1.0)


class FakeLLM:
    """Records the messages it receives and answers with a canned reply."""

    model = "fake-llm"

    def __init__(self, reply: str = "आपके धान के खेत में नाइट्रोजन 92 है।") -> None:
        self.reply = reply
        self.calls: list[list[Message]] = []
        self.fail = False

    def chat(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        if self.fail:
            raise LLMError("model offline")
        return self.reply


class FakeTTS:
    """Produces a tiny valid WAV and remembers what it was asked to say."""

    def __init__(self) -> None:
        self.spoken: list[tuple[str, float]] = []

    def synthesize(self, text: str, *, rate: float = 1.0) -> bytes:
        self.spoken.append((text, rate))
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 160)
        return buffer.getvalue()


@pytest.fixture
def profile() -> FarmProfile:
    return load_profile(ROOT / "config" / "farm_profile.json")


@pytest.fixture
def monitor(profile: FarmProfile) -> FarmMonitor:
    m = FarmMonitor(profile, DemoDataSource(now=NOW), stale_after_hours=72, clock=lambda: NOW)
    assert m.refresh()
    return m


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def tts() -> FakeTTS:
    return FakeTTS()


@pytest.fixture
def tts_en() -> FakeTTS:
    return FakeTTS()


@pytest.fixture
def stt() -> FakeSTT:
    return FakeSTT()


@pytest.fixture
def assistant(
    stt: FakeSTT, monitor: FarmMonitor, llm: FakeLLM, tts: FakeTTS, tts_en: FakeTTS
) -> VoiceAssistant:
    """An assistant with both a Hindi and an English (fake) voice."""
    return VoiceAssistant(stt, llm, {"hi": tts, "en": tts_en}, monitor, max_history_turns=2)
