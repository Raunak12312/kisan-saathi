import pytest

from server.assistant import (
    LLM_DOWN,
    NOT_HEARD,
    NOTHING_TO_REPEAT,
    SLOW_RATE,
    Intent,
    VoiceAssistant,
    detect_intent,
    tidy_reply,
)
from server.context import build_system_prompt
from server.datasource import DataSourceError
from server.farm import FarmProfile
from server.monitor import FarmMonitor
from tests.conftest import NOW, FakeLLM, FakeSTT, FakeTTS


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("", Intent.NOT_HEARD),
        ("फिर से बोलो", Intent.REPEAT),
        ("दोबारा", Intent.REPEAT),
        ("धीरे बोलो", Intent.SLOWER),
        ("तेज़ बोलो", Intent.FASTER),
        ("बस", Intent.STOP),
        ("मेरे खेत का हाल बताओ", Intent.QUESTION),
        # Long questions are never treated as commands, even with a command word.
        ("मेरी फसल बहुत धीरे बढ़ रही है क्या करूँ", Intent.QUESTION),
        ("फिर से खाद डालूँ क्या?", Intent.QUESTION),
    ],
)
def test_detect_intent(text: str, intent: Intent) -> None:
    assert detect_intent(text) is intent


def test_question_goes_to_llm_with_farm_facts(assistant: VoiceAssistant, llm: FakeLLM,
                                              tts: FakeTTS) -> None:  # fmt: skip
    turn = assistant.handle_audio("s1", "धान के खेत का क्या हाल है?".encode())
    assert turn.intent is Intent.QUESTION
    assert turn.reply == llm.reply
    system = llm.calls[0][0]["content"]
    assert "धान का खेत" in system and "नाइट्रोजन 92" in system
    assert "डेमो डेटा" in system  # demo data is labelled as such
    # Numbers are spelled out before speech.
    assert tts.spoken[-1][0] == "आपके धान के खेत में नाइट्रोजन बानवे है।"
    assert {"stt_s", "llm_s", "tts_s", "first_audio_s"} == set(turn.timings)


def test_history_is_sent_for_follow_up_questions(assistant: VoiceAssistant, llm: FakeLLM) -> None:
    assistant.handle_text("s1", "धान का हाल?")
    assistant.handle_text("s1", "और कितना कम है?")
    roles = [m["role"] for m in llm.calls[1]]
    assert roles == ["system", "user", "assistant", "user"]
    # Sessions are independent.
    assistant.handle_text("s2", "नमस्ते")
    assert [m["role"] for m in llm.calls[2]] == ["system", "user"]


def test_repeat_returns_last_reply_without_llm(assistant: VoiceAssistant, llm: FakeLLM) -> None:
    assert assistant.handle_text("s1", "फिर से बोलो").reply == NOTHING_TO_REPEAT
    first = assistant.handle_text("s1", "धान का हाल?").reply
    again = assistant.handle_text("s1", "फिर से बोलो")
    assert again.intent is Intent.REPEAT and again.reply == first
    assert len(llm.calls) == 1


def test_slower_changes_speech_rate(assistant: VoiceAssistant, tts: FakeTTS) -> None:
    assistant.handle_text("s1", "धीरे बोलो")
    assistant.handle_text("s1", "धान का हाल?")
    assert tts.spoken[-1][1] == SLOW_RATE
    assistant.handle_text("s1", "तेज़ बोलो")
    assert tts.spoken[-1][1] == 1.0


def test_empty_transcript_asks_to_repeat(assistant: VoiceAssistant, llm: FakeLLM) -> None:
    turn = assistant.handle_audio("s1", b"")
    assert turn.intent is Intent.NOT_HEARD and turn.reply == NOT_HEARD
    assert not llm.calls


def test_llm_failure_is_spoken_not_raised(assistant: VoiceAssistant, llm: FakeLLM) -> None:
    llm.fail = True
    turn = assistant.handle_text("s1", "धान का हाल?")
    assert turn.reply == LLM_DOWN and turn.error == "model offline"


def test_no_farm_data_yet(profile: FarmProfile, llm: FakeLLM) -> None:
    class Broken:
        def fetch(self, profile):
            raise DataSourceError("rpc down")

    monitor = FarmMonitor(profile, Broken(), stale_after_hours=72, clock=lambda: NOW)
    assert monitor.refresh() is False
    va = VoiceAssistant(FakeSTT(), llm, FakeTTS(), monitor)
    turn = va.handle_text("s1", "धान का हाल?")
    assert turn.error == "rpc down" and not llm.calls
    assert "लोड हो रही है" in va.greeting_text()


def test_greeting_counts_alerts(assistant: VoiceAssistant) -> None:
    turn = assistant.greet("s1")
    assert turn.intent is Intent.GREETING
    # No name in the default profile: a plain, polite greeting.
    assert turn.reply.startswith("हैलो यूज़र, मैं किसान साथी हूँ।")
    assert "बातों पर ध्यान" in turn.reply


def test_alert_audio(assistant: VoiceAssistant, tts: FakeTTS) -> None:
    _, _, alerts = assistant.monitor.current()
    assert assistant.alert_audio(alerts[0].id)
    assert tts.spoken[-1][0].startswith("सूचना।")
    assert assistant.alert_audio("missing") is None


def test_tidy_reply_caps_sentences_and_strips_thinking() -> None:
    text = "<think>hmm</think>पहला। दूसरा। तीसरा। चौथा।"
    assert tidy_reply(text) == "पहला। दूसरा। तीसरा।"


def test_system_prompt_chain_provenance_and_gender(profile: FarmProfile,
                                                  monitor: FarmMonitor) -> None:  # fmt: skip
    _, statuses, alerts = monitor.current()
    prompt = build_system_prompt(profile, statuses, alerts, source="chain", voice_gender="male")
    assert "CropLedger ब्लॉकचेन" in prompt and "डेमो" not in prompt
    assert "सकता हूँ" in prompt
    assert "मात्रा कभी मत बताओ" in prompt  # no fertiliser doses
