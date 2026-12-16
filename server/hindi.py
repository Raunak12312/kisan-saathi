"""Hindi text helpers for speech output.

Piper reads digits inconsistently in Hindi, and a farmer listening on a
phone should hear "बानवे" rather than "nine two". Everything the assistant
says therefore passes through :func:`prepare_for_speech`, which spells out
numbers in Hindi words and removes symbols that cannot be spoken.
"""

from __future__ import annotations

import re

# Hindi has an irregular word for every number from 0 to 99.
_UNITS: tuple[str, ...] = (
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस",
    "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर",
    "उन्यासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे",
    "निन्यानवे",
)  # fmt: skip

# Indian numbering: करोड़ (10^7), लाख (10^5), हज़ार (10^3), सौ (10^2).
_SCALES: tuple[tuple[int, str], ...] = (
    (10_000_000, "करोड़"),
    (100_000, "लाख"),
    (1_000, "हज़ार"),
    (100, "सौ"),
)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")
_MARKDOWN_RE = re.compile(r"[*_#`>|~\[\]{}]")
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
# Emoji and pictographs cannot be spoken.
_EMOJI_RE = re.compile("[\U0001f000-\U0001faff☀-➿️]")

# Web addresses are never read aloud; rupee amounts are read "2811 रुपये".
# A bracket holding a web address, or a bare address (keeping the sentence's punctuation).
_URL_RE = re.compile(
    r"\([^()]*\b(?:https?://|www\.)[^()]*\)|\b(?:https?://|www\.)[^\s()]*[^\s().,;:!?।]", re.I
)
_RUPEE_RE = re.compile(r"(?:₹|\bRs\.?)\s?(\d[\d,]*(?:\.\d+)?)", re.I)

#: Symbols and units the LLM sometimes writes, mapped to spoken Hindi.
_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("mg/kg", " मिलीग्राम प्रति किलो"),
    ("/quintal", " प्रति क्विंटल"),
    ("/qtl", " प्रति क्विंटल"),
    ("/kg", " प्रति किलो"),
    ("°C", " डिग्री"),
    ("%", " प्रतिशत"),
    ("&", " और "),
    ("/", " या "),
)


def number_to_hindi(n: int) -> str:
    """Spell a whole number in Hindi words using the Indian system.

    >>> number_to_hindi(148)
    'एक सौ अड़तालीस'
    """
    if n < 0:
        return "माइनस " + number_to_hindi(-n)
    if n < 100:
        return _UNITS[n]
    parts: list[str] = []
    remaining = n
    for value, word in _SCALES:
        if remaining >= value:
            count, remaining = divmod(remaining, value)
            parts.append(f"{number_to_hindi(count)} {word}")
    if remaining:
        parts.append(_UNITS[remaining])
    return " ".join(parts)


def decimal_to_hindi(text: str) -> str:
    """Spell a number written with digits, e.g. ``"6.5"`` → ``"छह दशमलव पाँच"``.

    Digits after the decimal point are read one by one, as Hindi speakers do.
    Thousands separators (``"1,200"``) are accepted.
    """
    text = text.translate(_DEVANAGARI_DIGITS).strip()
    negative = text.startswith("-")
    text = text.lstrip("-")
    if re.fullmatch(r"\d{1,3}(,\d{2,3})+", text):  # 1,200 or Indian 1,20,000
        text = text.replace(",", "")
    text = text.replace(",", ".")
    whole, _, fraction = text.partition(".")
    words = number_to_hindi(int(whole or "0"))
    if fraction:
        words += " दशमलव " + " ".join(_UNITS[int(d)] for d in fraction)
    return ("माइनस " + words) if negative else words


def prepare_for_speech(text: str) -> str:
    """Turn assistant text into something Piper can read aloud naturally."""
    text = text.translate(_DEVANAGARI_DIGITS)
    text = _URL_RE.sub("", text)
    text = _RUPEE_RE.sub(r"\1 रुपये", text)
    text = _EMOJI_RE.sub("", text)
    text = _LIST_MARKER_RE.sub("", text)
    text = _MARKDOWN_RE.sub(" ", text)
    for old, new in _REPLACEMENTS:
        text = text.replace(old, new)
    text = _NUMBER_RE.sub(lambda m: decimal_to_hindi(m.group(0)), text)
    text = re.sub(r"\s*\n+\s*", "। ", text)  # line breaks become sentence breaks
    text = re.sub(r"\s+([,।?!.])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def oblique(phrase: str) -> str:
    """Put a "X का खेत" style name in the oblique case used before में/का/के/से.

    Hindi changes the possessive before a postposition: "धान का खेत" (the paddy
    field) becomes "धान के खेत में" (in the paddy field).
    """
    head, sep, tail = phrase.rpartition(" का ")
    return f"{head} के {tail}" if sep else phrase


def split_sentences(text: str) -> list[str]:
    """Split Hindi text on sentence-ending punctuation (``।``, ``?``, ``!``, ``.``)."""
    parts = re.split(r"(?<=[।?!.])\s+", text.strip())
    return [p for p in (part.strip() for part in parts) if p]
