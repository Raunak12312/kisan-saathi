"""English mode: the farmer chooses English instead of Hindi."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from server.assistant import Intent, UnsupportedLanguage, VoiceAssistant, detect_intent
from server.config import ConfigError, Settings
from server.context import build_system_prompt
from server.datasource import DemoDataSource
from server.farm import FarmProfile, parse_profile
from server.language import PHRASES, normalize, phrase, prepare_english_for_speech
from server.main import create_app, vocabulary_hint
from server.monitor import FarmMonitor
from server.status import describe_age_en, evaluate_alerts, field_statuses
from tests.conftest import NOW, FakeLLM, FakeSTT, FakeTTS


def test_every_phrase_exists_in_both_languages() -> None:
    assert set(PHRASES["hi"]) == set(PHRASES["en"])


def test_normalize_language_codes() -> None:
    assert normalize("en") == "en" and normalize("EN-in") == "en"
    assert normalize("fr") == "hi" and normalize(None) == "hi"


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Repeat that.", Intent.REPEAT),
        ("Can you say that again?", Intent.REPEAT),
        ("Again", Intent.REPEAT),
        ("Please speak slowly.", Intent.SLOWER),
        ("Slower", Intent.SLOWER),
        ("Speak faster", Intent.FASTER),
        ("Stop.", Intent.STOP),
        ("Okay, stop.", Intent.STOP),
        # Short questions that contain a command word are still questions.
        ("When will the rain stop?", Intent.QUESTION),
        ("Is my crop growing slowly?", Intent.QUESTION),
        ("Should I repeat the fertiliser?", Intent.QUESTION),
        ("How is my paddy field?", Intent.QUESTION),
    ],
)
def test_detect_english_intent(text: str, intent: Intent) -> None:
    assert detect_intent(text) is intent


def test_english_question_uses_english_prompt_voice_and_stt(
    assistant: VoiceAssistant, llm: FakeLLM, tts: FakeTTS, tts_en: FakeTTS, stt: FakeSTT
) -> None:
    llm.reply = "Nitrogen in your paddy field is 92, which is low."
    turn = assistant.handle_audio("s1", b"How is my paddy field?", "en")
    assert turn.lang == "en" and turn.reply == llm.reply
    assert stt.languages == ["en"]  # Whisper is told to expect English
    system = llm.calls[0][0]["content"]
    assert "spoken English" in system and "paddy field" in system and "nitrogen 92" in system
    assert "demo data" in system and "never give its quantity" in system
    assert "never use or make up a name" in system and "Farmer's name" not in system
    # The English voice speaks, numbers stay as digits; the Hindi voice is unused.
    # Only the audio respells "ji"; the reply shown on screen is unchanged.
    assert tts_en.spoken[-1][0] == llm.reply.replace("ji,", "jee,")
    assert not tts.spoken


def test_english_fixed_replies(assistant: VoiceAssistant, tts_en: FakeTTS) -> None:
    assert assistant.handle_text("s1", "", "en").reply == phrase("en", "not_heard")
    assert assistant.handle_text("s1", "repeat", "en").reply == phrase("en", "nothing_to_repeat")
    assert assistant.handle_text("s1", "speak slowly", "en").reply == phrase("en", "slower")
    assert tts_en.spoken[-1][1] > 1.0


def test_english_greeting_without_a_name(assistant: VoiceAssistant) -> None:
    turn = assistant.greet("s1", "en")
    assert turn.reply.startswith("Hi User, I am Kisan Saathi, your farm assistant.")
    assert "need your attention" in turn.reply


def test_a_name_is_used_when_the_profile_has_one(profile: FarmProfile, llm: FakeLLM) -> None:
    named = replace(profile, farmer_name="रमेश", farmer_name_en="Ramesh")
    monitor = FarmMonitor(named, DemoDataSource(now=NOW), stale_after_hours=72, clock=lambda: NOW)
    monitor.refresh()
    va = VoiceAssistant(FakeSTT(), llm, {"hi": FakeTTS(), "en": FakeTTS()}, monitor)
    assert va.greet("s1", "hi").reply.startswith("हैलो रमेश, मैं किसान साथी हूँ।")
    english = va.greet("s1", "en").reply
    assert english.startswith("Hi Ramesh, I am Kisan Saathi") and "रमेश" not in english
    va.handle_text("s1", "How is my paddy?", "en")
    system = llm.calls[-1][0]["content"]
    assert '"Ramesh ji"' in system and "Farmer's name: Ramesh" in system
    va.handle_text("s1", "धान का हाल?", "hi")
    assert '"रमेश जी"' in llm.calls[-1][0]["content"]


def test_switching_language_forgets_the_conversation(
    assistant: VoiceAssistant, llm: FakeLLM
) -> None:
    assistant.handle_text("s1", "धान का हाल?", "hi")
    assistant.handle_text("s1", "And the sugarcane?", "en")
    # The Hindi turn is not sent with the English question.
    assert [m["role"] for m in llm.calls[1]] == ["system", "user"]
    assert assistant.handle_text("s1", "repeat", "en").reply == llm.reply


def test_alerts_have_english_text(profile: FarmProfile) -> None:
    snapshot = DemoDataSource(now=NOW).fetch(profile)
    alerts = evaluate_alerts(field_statuses(snapshot, profile, now=NOW), stale_after_hours=72)
    high = next(a for a in alerts if a.kind == "nutrient_high")
    assert high.text("en").startswith("Potassium in the sugarcane field is far above normal")
    assert "608" in high.text_en and "214" in high.text_en
    assert "sensor may be faulty" in high.text_en
    low = next(a for a in alerts if a.kind == "nutrient_low")
    assert low.text_en.startswith("Nitrogen is low in the paddy field. It is 92 now")
    assert all(a.text_en and a.text("hi") == a.text_hi for a in alerts)


def test_alert_audio_in_english(assistant: VoiceAssistant, tts_en: FakeTTS) -> None:
    _, _, alerts = assistant.monitor.current()
    assert assistant.alert_audio(alerts[0].id, "en")
    assert tts_en.spoken[-1][0].startswith("Alert. ")


def test_english_prompt_on_chain_data(profile: FarmProfile, monitor: FarmMonitor) -> None:
    _, statuses, alerts = monitor.current()
    prompt = build_system_prompt(profile, statuses, alerts, source="chain", lang="en")
    assert "CropLedger blockchain" in prompt and "demo" not in prompt
    assert "Krishi Vigyan Kendra" in prompt


def test_prepare_english_for_speech() -> None:
    spoken = prepare_english_for_speech("**Nitrogen** is 92 mg/kg 🌾\n- moisture 18%")
    assert spoken == "Nitrogen is 92 milligrams per kilogram. moisture 18 percent"


def test_indian_words_are_respelled_for_the_english_voice() -> None:
    spoken = prepare_english_for_speech("Namaste Ramesh ji, I am Kisan Saathi.")
    assert spoken == "Namaste Ramesh jee, I am Kee-saan Saa-thee."
    assert "Krishee Vigyaan" in prepare_english_for_speech("Visit the Krishi Vigyan Kendra.")
    assert prepare_english_for_speech("Jiva and Raji") == "Jiva and Raji"  # whole words only


def test_describe_age_en() -> None:
    assert describe_age_en(0.2) == "a few minutes ago"
    assert describe_age_en(1) == "1 hour ago"
    assert describe_age_en(6) == "6 hours ago"
    assert describe_age_en(72) == "3 days ago"


def test_profile_english_names_fall_back() -> None:
    p = parse_profile({"farmer_name": "सीता", "fields": [
        {"field_id": "F1", "name_hi": "खेत", "baseline": {"n": 1, "p": 1, "k": 1}}]})  # fmt: skip
    assert p.farmer("en") == "सीता" and p.fields[0].english_name == "field F1"


def test_english_vocabulary_hint(profile: FarmProfile) -> None:
    hint = vocabulary_hint(profile, "en")
    assert "groundnut" in hint and "potassium" in hint and ", ," not in hint


def test_hindi_only_assistant_rejects_english(monitor: FarmMonitor) -> None:
    va = VoiceAssistant(FakeSTT(), FakeLLM(), FakeTTS(), monitor)
    assert va.languages == ["hi"]
    with pytest.raises(UnsupportedLanguage):
        va.handle_text("s1", "hello", "en")


def test_default_language_setting() -> None:
    assert Settings.from_env({}).default_language == "hi"
    assert Settings.from_env({"DEFAULT_LANGUAGE": "en"}).default_language == "en"
    assert Settings.from_env({"STT_LANGUAGE": "en"}).default_language == "en"  # old name
    with pytest.raises(ConfigError):
        Settings.from_env({"DEFAULT_LANGUAGE": "fr"})


# ---------------------------------------------------------------- API


@pytest.fixture
def client(assistant: VoiceAssistant):
    settings = Settings.from_env({})
    with TestClient(create_app(settings, assistant, background=False)) as c:
        yield c


def test_api_english_round_trip(client: TestClient) -> None:
    health = client.get("/api/health").json()
    assert health["languages"] == ["hi", "en"] and health["default_language"] == "hi"
    greeting = client.get("/api/greeting?session_id=a&lang=en").json()
    assert greeting["lang"] == "en" and greeting["reply"].startswith("Hi User")
    turn = client.post(
        "/api/converse",
        files={"audio": ("a.webm", b"How is my paddy?", "audio/webm")},
        data={"session_id": "a", "lang": "en"},
    ).json()
    assert turn["lang"] == "en" and turn["transcript"] == "How is my paddy?"
    ask = client.post("/api/ask", json={"session_id": "a", "text": "stop", "lang": "en"})
    assert ask.json()["reply"] == "Okay."


def test_api_alerts_in_english(client: TestClient) -> None:
    feed = client.get("/api/alerts?after=0&lang=en").json()
    assert any(a["text"].startswith("Potassium in the sugarcane") for a in feed["alerts"])
    first = feed["alerts"][0]["id"]
    assert client.get(f"/api/alerts/{first}/audio?lang=en").status_code == 200
    hindi = client.get("/api/alerts?after=0").json()  # default stays Hindi
    assert any("गन्ने के खेत" in a["text"] for a in hindi["alerts"])


def test_api_rejects_unknown_or_missing_language(monitor: FarmMonitor) -> None:
    va = VoiceAssistant(FakeSTT(), FakeLLM(), FakeTTS(), monitor)  # Hindi only
    with TestClient(create_app(Settings.from_env({}), va, background=False)) as c:
        assert c.get("/api/greeting?lang=fr").status_code == 422
        response = c.get("/api/greeting?lang=en")
        assert response.status_code == 400 and "not available" in response.json()["detail"]
        assert c.get("/api/health").json()["languages"] == ["hi"]
