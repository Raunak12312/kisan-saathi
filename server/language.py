"""The two languages the assistant speaks: Hindi (``hi``) and English (``en``).

The farmer picks a language in the web app, and every request carries it.
All fixed sentences the assistant speaks (greeting, errors, replies to voice
commands) live here, so the rest of the code never hardcodes a language.
"""

from __future__ import annotations

import re

HINDI = "hi"
ENGLISH = "en"
LANGUAGES: tuple[str, ...] = (HINDI, ENGLISH)

PHRASES: dict[str, dict[str, str]] = {
    HINDI: {
        "not_heard": "माफ़ कीजिए, आवाज़ साफ़ नहीं आई। बटन दबाकर फिर से बोलिए।",
        "llm_down": "माफ़ कीजिए, अभी जवाब देने में दिक्कत आ रही है। थोड़ी देर बाद फिर कोशिश कीजिए।",
        "no_data": "माफ़ कीजिए, अभी खेत की जानकारी नहीं मिल पा रही है। थोड़ी देर बाद फिर पूछिए।",
        "slower": "ठीक है, अब धीरे-धीरे बात करते हैं।",
        "normal_speed": "ठीक है, अब सामान्य गति से बात करते हैं।",
        "stopped": "ठीक है।",
        "nothing_to_repeat": "अभी दोहराने के लिए कुछ नहीं है। आप अपने खेत के बारे में कुछ भी पूछिए।",
        "greet_intro": "हैलो {name}, मैं किसान साथी हूँ।",
        "default_name": "यूज़र",
        "greet_loading": "अभी खेत की जानकारी लोड हो रही है।",
        "greet_alerts": "आपके खेतों में {count} बातों पर ध्यान देना है।",
        "greet_alert_one": "आपके खेतों में एक बात पर ध्यान देना है।",
        "greet_ok": "आपके सभी खेत ठीक हैं।",
        "greet_outro": "बटन दबाइए और अपना सवाल बोलिए।",
        "alert_prefix": "सूचना।",
        "searching": "एक पल रुकिए, इंटरनेट पर जानकारी ढूँढी जा रही है।",
        # Guardrails (server/safety.py)
        "blocked_offensive": ("कृपया सम्मान से बात कीजिए। मैं आपके खेत और खेती से जुड़े सवालों में मदद के लिए हूँ।"),
        "blocked_explicit": (
            "माफ़ कीजिए, ऐसी बातों में मदद नहीं की जा सकती। आप अपने खेत या खेती के बारे में कुछ भी पूछिए।"
        ),
        "reply_blocked": (
            "माफ़ कीजिए, इस सवाल का जवाब नहीं दिया जा सकता। आप खेती के बारे में कुछ और पूछिए।"
        ),
        "dose_blocked": (
            "खाद या दवा की सही मात्रा आपके खेत और फसल की जाँच पर निर्भर करती है। कृपया अपने "
            "कृषि सलाहकार या कृषि विज्ञान केंद्र से पूछिए।"
        ),
        "support": (
            "आप अकेले नहीं हैं, और आपकी ज़िंदगी बहुत कीमती है। कृपया अभी टेली-मानस हेल्पलाइन "
            "14416 पर मुफ़्त में बात कीजिए, या अपने किसी भरोसेमंद व्यक्ति से बात कीजिए। अगर तुरंत "
            "खतरा हो, तो 112 पर फ़ोन कीजिए। खेती की परेशानी के लिए किसान कॉल सेंटर "
            "1800-180-1551 पर भी मदद मिलती है।"
        ),
    },
    ENGLISH: {
        "not_heard": "Sorry, I could not hear you clearly. Tap the button and speak again.",
        "llm_down": "Sorry, I am having trouble answering right now. Please try again in a while.",
        "no_data": "Sorry, I cannot get your farm information right now. Please ask again later.",
        "slower": "Okay, I will speak more slowly now.",
        "normal_speed": "Okay, I will speak at normal speed now.",
        "stopped": "Okay.",
        "nothing_to_repeat": "There is nothing to repeat yet. Ask me anything about your fields.",
        "greet_intro": "Hi {name}, I am Kisan Saathi, your farm assistant.",
        "default_name": "User",
        "greet_loading": "Your farm information is still loading.",
        "greet_alerts": "{count} things in your fields need your attention.",
        "greet_alert_one": "One thing in your fields needs your attention.",
        "greet_ok": "All your fields are fine.",
        "greet_outro": "Tap the button and ask your question.",
        "alert_prefix": "Alert.",
        "searching": "One moment, I am checking the internet.",
        # Guardrails (server/safety.py)
        "blocked_offensive": (
            "Please speak respectfully. I am here to help with your fields and farming."
        ),
        "blocked_explicit": (
            "Sorry, I can't help with that. Ask me anything about your fields or farming."
        ),
        "reply_blocked": "Sorry, I can't answer that. Please ask me something else about farming.",
        "dose_blocked": (
            "The right amount of fertiliser or pesticide depends on your field and crop. Please "
            "ask your farm advisor or the nearest Krishi Vigyan Kendra."
        ),
        "support": (
            "You are not alone, and your life matters. Please call the free Tele-MANAS helpline "
            "at 14416 now, or talk to someone you trust. If you are in immediate danger, call 112. "
            "For farming problems, the Kisan Call Centre at 1800-180-1551 can also help."
        ),
    },
}


def normalize(lang: str | None, default: str = HINDI) -> str:
    """Return *lang* if it is a supported language code, otherwise *default*."""
    code = (lang or "").strip().lower()[:2]
    return code if code in LANGUAGES else default


def phrase(lang: str, key: str, **values: object) -> str:
    """A fixed sentence in *lang*, with ``{placeholders}`` filled from *values*."""
    return PHRASES[lang][key].format(**values)


_EMOJI_RE = re.compile("[\U0001f000-\U0001faff☀-➿️]")
_MARKDOWN_RE = re.compile(r"[*_#`>|~\[\]{}]")
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
# Web addresses are never read aloud; rupee amounts are read "2,811 rupees".
# A bracket holding a web address, or a bare address (keeping the sentence's punctuation).
_URL_RE = re.compile(
    r"\([^()]*\b(?:https?://|www\.)[^()]*\)|\b(?:https?://|www\.)[^\s()]*[^\s().,;:!?।]", re.I
)
_RUPEE_RE = re.compile(r"(?:₹|\bRs\.?)\s?(\d[\d,]*(?:\.\d+)?)", re.I)
_EN_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("mg/kg", " milligrams per kilogram"),
    ("/quintal", " per quintal"),
    ("/qtl", " per quintal"),
    ("/kg", " per kilogram"),
    ("°C", " degrees"),
    ("%", " percent"),
    ("&", " and "),
    ("/", " or "),
)

#: Indian words respelled so the US-English voice says them closer to Hindi
#: (it reads "ji" as "jai" and "Saathi" as "sathay"). Only the audio changes;
#: the text shown on screen keeps the normal spelling.
_EN_PRONUNCIATION: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bKisan Saathi\b", re.I), "Kee-saan Saa-thee"),
    (re.compile(r"\bKrishi Vigyan Kendra\b", re.I), "Krishee Vigyaan Kendra"),
    (re.compile(r"\bji\b", re.I), "jee"),
)


def prepare_english_for_speech(text: str) -> str:
    """Clean English text for Piper: drop markdown, emoji and unspeakable symbols.

    English voices read digits correctly ("148" → "one hundred forty-eight"),
    so unlike Hindi, numbers are left as they are.
    """
    text = _URL_RE.sub("", text)
    text = _RUPEE_RE.sub(r"\1 rupees", text)
    text = _EMOJI_RE.sub("", text)
    text = _LIST_MARKER_RE.sub("", text)
    text = _MARKDOWN_RE.sub(" ", text)
    for old, new in _EN_REPLACEMENTS:
        text = text.replace(old, new)
    for pattern, spoken in _EN_PRONUNCIATION:
        text = pattern.sub(spoken, text)
    text = re.sub(r"\s*\n+\s*", ". ", text)
    text = re.sub(r"\s+([,.?!])", r"\1", text)
    text = re.sub(r"\.{2,}", ".", text)
    return re.sub(r"\s{2,}", " ", text).strip()
