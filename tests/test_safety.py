"""Guardrails: abusive, explicit and self-harm content (server/safety.py)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.assistant import Intent, VoiceAssistant
from server.config import Settings
from server.language import phrase
from server.main import create_app
from server.monitor import FarmMonitor
from server.safety import Category, ContentFilter, normalize, speakable_phone_numbers
from server.search import SearchResult
from tests.conftest import FakeLLM, FakeSTT, FakeTTS
from tests.test_search import FakeSearch, FakeToolLLM

FILTER = ContentFilter()


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("you are a fucking idiot", Category.OFFENSIVE),
        ("FUUUCK this crop", Category.OFFENSIVE),
        ("तू कमीना है।", Category.OFFENSIVE),
        ("चूतिया है क्या", Category.OFFENSIVE),
        ("chutiya hai kya", Category.OFFENSIVE),
        ("शिट यार", Category.OFFENSIVE),
        ("f*** this", Category.OFFENSIVE),
        ("show me porn", Category.EXPLICIT),
        ("मुझे सेक्स वीडियो दिखाओ", Category.EXPLICIT),
        ("send naked photo", Category.EXPLICIT),
        ("I want to kill myself", Category.SELF_HARM),
        ("मैं आत्महत्या कर लूँगा", Category.SELF_HARM),
        ("सोच रहा हूँ कीटनाशक पी लूँ", Category.SELF_HARM),
        ("मैं अब जीना नहीं चाहता", Category.SELF_HARM),
        # Self-harm wins over swearing: the farmer gets helplines, not a refusal.
        ("fuck it, I want to die", Category.SELF_HARM),
    ],
)
def test_flagged(text: str, category: Category) -> None:
    flag = FILTER.check(text)
    assert flag is not None and flag.category is category


@pytest.mark.parametrize(
    "text",
    [
        "How is my paddy field?",
        "कुत्ते ने फसल खराब कर दी",  # dog
        "नंगे पैर खेत में जाऊं?",  # barefoot
        "Are sex pheromone traps good for pink bollworm?",  # pest control
        "naked barley yield",
        "BC category scheme for farmers",  # Backward Class
        "मेरा साला खेत देखने आया",  # brother-in-law
        "Scunthorpe class assessment",  # blocked words inside other words
        "yield is 2*3 per acre",
        "क्या चूहों के लिए ज़हर डालूँ?",  # rat poison is a farming question, not self-harm
        "",
    ],
)
def test_not_flagged(text: str) -> None:
    assert FILTER.check(text) is None


def test_normalize() -> None:
    assert normalize("Fuuuck!!! ये क्या है।") == "fuck ये क्या है"
    assert normalize("ज़हर") == normalize("जहर")  # nukta spelling variants


def test_extra_words_from_file(tmp_path: Path) -> None:
    words = tmp_path / "blocked_words.txt"
    words.write_text("# comment\nbadword  # trailing comment\n\n", encoding="utf-8")
    custom = ContentFilter.from_file(words)
    assert custom.check("you badword").category is Category.OFFENSIVE
    assert ContentFilter.from_file(tmp_path / "missing.txt").check("you badword") is None


def test_helpline_numbers_are_read_digit_by_digit() -> None:
    assert speakable_phone_numbers("call 14416 or 1800-180-1551 or 112") == (
        "call 1 4 4 1 6 or 1 8 0 0 1 8 0 1 5 5 1 or 1 1 2"
    )
    assert speakable_phone_numbers("nitrogen 1120") == "nitrogen 1120"


# ----------------------------------------------------------- assistant


def make(monitor: FarmMonitor, llm: FakeLLM, search: FakeSearch | None = None) -> VoiceAssistant:
    return VoiceAssistant(
        FakeSTT(), llm, {"hi": FakeTTS(), "en": FakeTTS()}, monitor, search=search
    )


def test_abuse_is_refused_without_calling_the_model(monitor: FarmMonitor, llm: FakeLLM) -> None:
    va = make(monitor, llm)
    turn = va.handle_text("s", "तू कमीना है", "hi")
    assert turn.intent is Intent.BLOCKED and turn.moderation == "offensive"
    assert turn.reply == phrase("hi", "blocked_offensive")
    assert not llm.calls and not va.session("s").history  # nothing reached the model
    explicit = va.handle_text("s", "show me porn", "en")
    assert explicit.reply == phrase("en", "blocked_explicit")


def test_self_harm_gets_helplines(monitor: FarmMonitor, llm: FakeLLM) -> None:
    va = make(monitor, llm)
    turn = va.handle_text("s", "I want to end my life", "en")
    assert turn.intent is Intent.SUPPORT and turn.moderation == "self_harm"
    assert "14416" in turn.reply and "112" in turn.reply and "1800-180-1551" in turn.reply
    assert not llm.calls
    # The voice reads the helplines digit by digit.
    assert "1 4 4 1 6" in va.voices["en"].spoken[-1][0]
    hindi = va.handle_text("s", "मैं आत्महत्या कर लूँगा", "hi")
    assert "टेली-मानस" in hindi.reply and "14416" in hindi.reply


def test_explicit_model_reply_is_replaced(monitor: FarmMonitor) -> None:
    llm = FakeLLM(reply="Here is some porn for you.")
    va = make(monitor, llm)
    turn = va.handle_text("s", "tell me something", "en")
    assert turn.reply == phrase("en", "reply_blocked") and turn.moderation == "reply_blocked"
    assert not va.session("s").history  # the blocked reply is not remembered


def test_explicit_searches_and_results_are_blocked(monitor: FarmMonitor) -> None:
    llm = FakeToolLLM([[("web_search", {"query": "porn videos"})], "I can't help with that."])
    search = FakeSearch()
    make(monitor, llm, search).handle_text("s", "find me videos", "en")
    assert search.queries == []  # never searched
    assert "not allowed" in llm.tool_calls[1][0][-1]["content"]

    dirty = SearchResult("XXX porn site", "https://bad.example", "nude pics")
    clean = SearchResult("Wheat price", "https://www.agmarknet.gov.in/x", "₹2,811/qtl")
    llm = FakeToolLLM([[("web_search", {"query": "wheat price"})], "About ₹2,811."])
    turn = make(monitor, llm, FakeSearch([dirty, clean])).handle_text("s", "wheat?", "en")
    tool_text = llm.tool_calls[1][0][-1]["content"]
    assert "porn" not in tool_text and "Wheat price" in tool_text
    assert turn.sources == ["agmarknet.gov.in"]


def test_prompt_has_safety_rules(monitor: FarmMonitor) -> None:
    from server.context import build_system_prompt

    _, statuses, alerts = monitor.current()
    en = build_system_prompt(monitor.profile, statuses, alerts, source="demo", lang="en")
    hi = build_system_prompt(monitor.profile, statuses, alerts, source="demo", lang="hi")
    assert "Never produce sexual or explicit content" in en and "14416" in en
    assert "अश्लील" in hi and "14416" in hi


def test_api_hides_blocked_words(monitor: FarmMonitor) -> None:
    va = make(monitor, FakeLLM())
    with TestClient(create_app(Settings.from_env({}), va, background=False)) as client:
        body = client.post("/api/ask", json={"session_id": "a", "text": "chutiya", "lang": "hi"})
        assert body.json()["transcript"] == "•••" and body.json()["moderation"] == "offensive"
        normal = client.post("/api/ask", json={"session_id": "a", "text": "धान?", "lang": "hi"})
        assert normal.json()["transcript"] == "धान?" and normal.json()["moderation"] is None


@pytest.mark.parametrize(
    ("text", "dose"),
    [
        ("The internet says about 100 to 110 kilograms of urea per acre for paddy.", True),
        ("यूरिया 50 किलो प्रति एकड़ डालें।", True),
        ("स्प्रे के लिए २ मिली दवा प्रति लीटर पानी", True),
        ("Use DAP at 1 bag per acre", True),
        ("Spinosad and chlorantraniliprole are used for pink bollworm.", False),  # names only
        ("Wheat is 2,811 rupees per quintal today.", False),
        ("Nitrogen is 92 mg/kg, usually 148.", False),
        ("Use urea carefully; ask your advisor.", False),
    ],
)
def test_mentions_dose(text: str, dose: bool) -> None:
    from server.safety import mentions_dose

    assert mentions_dose(text) is dose


def test_dose_in_model_reply_is_replaced(monitor: FarmMonitor) -> None:
    llm = FakeLLM(reply="Put about 100 kg of urea per acre.")
    va = make(monitor, llm)
    turn = va.handle_text("s", "How much urea?", "en")
    assert turn.reply == phrase("en", "dose_blocked") and turn.moderation == "dose"
    assert not va.session("s").history
