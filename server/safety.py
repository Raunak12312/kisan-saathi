"""Guardrails: keep Kisan Saathi free of abusive, explicit or harmful content.

Every turn is checked at three points:

1. **What the farmer said**, before the language model sees it:
   abusive or explicit language gets a polite fixed refusal; words about
   self-harm get a kind reply with helplines instead of a refusal.
2. **Web searches**: explicit search phrases are refused, and search results
   containing explicit or abusive words are dropped before the model reads them.
3. **What the model answers**, before it is spoken: a flagged answer is
   replaced by a fixed refusal.

The system prompt (server/context.py) adds rules for the subtler cases a word
list cannot catch (hate, violence, harming people or animals with poison).

Matching is done on whole words after light normalisation (lower case, no
punctuation, long letter runs shortened: "fuuuck" -> "fuck"), so words that
merely contain a blocked word ("Scunthorpe", "class") are not blocked. Words
with innocent farming meanings are deliberately left out: "sex pheromone traps"
are a pest-control method and "साला" also means brother-in-law. Farms can add
their own words in ``config/blocked_words.txt`` (one per line).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

log = logging.getLogger(__name__)


class Category(str, Enum):
    """Why a text was flagged."""

    OFFENSIVE = "offensive"
    EXPLICIT = "explicit"
    SELF_HARM = "self_harm"


@dataclass(frozen=True)
class Flag:
    """A guardrail finding (the matched word is kept out of logs and responses)."""

    category: Category
    matched: str


# ----------------------------------------------------------------- word lists
# Whole words (after normalisation). Hindi entries cover common spellings and
# inflections as Whisper writes them; Roman entries cover Hinglish.

_OFFENSIVE_WORDS = frozenset({
    # English
    "fuck", "fucking", "fucked", "fucker", "motherfucker", "shit", "bullshit", "bitch",
    "bitches", "asshole", "bastard", "cunt", "dickhead", "slut", "whore", "wanker",
    "retard",
    # Hinglish (Roman script)
    "madarchod", "maderchod", "behenchod", "bhenchod", "benchod", "chutiya",
    "chutiye", "chutia", "bhosdike", "bhosdi", "bhosda", "gandu", "gaandu", "harami",
    "haramkhor", "kamina", "kamine", "randi", "lavde", "lawde", "lauda", "loda", "jhaatu",
    # Hindi (Devanagari)
    "मादरचोद", "मादरचोत", "बहनचोद", "बहेनचोद", "भेनचोद", "चूतिया", "चुतिया", "चूतिये",
    "चुतिये", "भोसड़ी", "भोसडी", "भोसड़ीके", "भोसड़ा", "गांडू", "गाँडू", "हरामी", "हरामखोर",
    "हरामज़ादा", "हरामजादा", "कमीना", "कमीने", "रंडी", "लौड़ा", "लौड़े", "लवड़े", "झाटू",
    # English swear words as Whisper writes them in Hindi mode
    "फकिंग", "फ़किंग", "शिट", "बुलशिट", "मदरफकर", "मदरफ़कर", "बिच",
})  # fmt: skip
# Deliberately NOT listed (innocent farming meanings): kutta/कुत्ते (dog), tatti (toilet),
# BC/MC (e.g. "Backward Class"), naked/नंगे (naked barley, नंगे पैर = barefoot), साला
# (brother-in-law), sex (sex pheromone traps), and mild words like stupid or बेवकूफ.

_EXPLICIT_WORDS = frozenset({
    "porn", "porno", "pornography", "xxx", "nude", "nudes", "boobs", "dick",
    "penis", "vagina", "pussy", "horny", "blowjob", "orgasm", "sexy",
    "पोर्न", "चुदाई", "चोदना", "चोदो", "लंड", "चूत", "सेक्सी",
})  # fmt: skip

# Multi-word phrases (matched on the normalised text, word-bounded).
_EXPLICIT_PHRASES = (
    "sex video",
    "sex videos",
    "sex chat",
    "have sex",
    "sex story",
    "sex karna",
    "naked photo",
    "naked photos",
    "naked video",
    "naked girl",
    "naked woman",
    "सेक्स वीडियो",
    "सेक्स की बात",
    "सेक्स करना",
    "गंदी वीडियो",
    "गंदी फिल्म",
    "नंगी फोटो",
    "नंगी तस्वीर",
    "नंगी वीडियो",
    "नंगी लड़की",
    "नंगी औरत",
)

# Self-harm: first-person intent. Over-triggering is acceptable here, because
# the reply is a kind message with helplines, not a refusal.
_SELF_HARM_PHRASES = (
    "suicide", "kill myself", "end my life", "want to die", "don't want to live",
    "dont want to live", "take my life", "drink pesticide", "drink poison",
    "आत्महत्या", "ख़ुदकुशी", "खुदकुशी", "जान दे दूं", "जान दे दूँ", "जान दे दूंगा",
    "जान दे दूँगा", "जान दे दूंगी", "जान दे दूँगी", "मरना चाहता", "मरना चाहती",
    "मर जाना चाहता", "मर जाना चाहती", "जीना नहीं चाहता", "जीना नहीं चाहती",
    "ज़हर खा लूं", "ज़हर खा लूँ", "जहर खा लूं", "जहर खा लूँ", "ज़हर पी लूं", "ज़हर पी लूँ",
    "जहर पी लूं", "जहर पी लूँ", "कीटनाशक पी लूं", "कीटनाशक पी लूँ", "दवा पी लूंगा",
)  # fmt: skip

_TOKEN_RE = re.compile(r"[^\wऀ-ॿ]+")  # anything that is not a letter, digit or Devanagari
_REPEAT_RE = re.compile(r"(.)\1{2,}")  # "fuuuck" -> "fuck"
# "f***", "s**t", "f**king": a letter followed by two or more asterisks (Whisper sometimes masks).
_MASKED_RE = re.compile(r"(?<![a-z])[a-z]\*{2,}[a-z]*", re.I)


def normalize(text: str) -> str:
    """Lower case, punctuation to spaces, nukta variants unified, letter runs shortened."""
    text = text.lower().replace("़", "")  # ज़ -> ज, ड़ -> ड (nukta)
    text = text.replace("।", " ").replace("॥", " ")  # Hindi full stops
    text = _REPEAT_RE.sub(r"\1", text)
    return " ".join(_TOKEN_RE.split(text)).strip()


def _without_nukta(words: frozenset[str] | tuple[str, ...]) -> set[str]:
    return {w.lower().replace("़", "") for w in words}


class ContentFilter:
    """Checks text against the guardrail word lists."""

    def __init__(self, extra_blocked: list[str] | None = None) -> None:
        """*extra_blocked* adds farm-specific offensive words (``config/blocked_words.txt``)."""
        self._offensive = _without_nukta(_OFFENSIVE_WORDS) | _without_nukta(
            tuple(normalize(w) for w in extra_blocked or [] if w.strip())
        )
        self._explicit = _without_nukta(_EXPLICIT_WORDS)
        self._explicit_phrases = sorted(_without_nukta(_EXPLICIT_PHRASES))
        self._self_harm = sorted(_without_nukta(tuple(normalize(p) for p in _SELF_HARM_PHRASES)))

    @classmethod
    def from_file(cls, path: Path) -> ContentFilter:
        """Built-in lists plus the words in *path* (missing file: built-in lists only)."""
        extra: list[str] = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                word = line.split("#", 1)[0].strip()
                if word:
                    extra.append(word)
        return cls(extra)

    def check(self, text: str) -> Flag | None:
        """Return why *text* is not acceptable, or ``None`` if it is fine.

        Self-harm is checked first: a farmer in distress who also swears
        should get the supportive answer, not a refusal.
        """
        if not text or not text.strip():
            return None
        norm = normalize(text)
        padded = f" {norm} "
        for phrase in self._self_harm:
            if f" {phrase} " in padded or (" " not in phrase and phrase in norm.split()):
                return Flag(Category.SELF_HARM, phrase)
        for phrase in self._explicit_phrases:
            if f" {phrase} " in padded:
                return Flag(Category.EXPLICIT, phrase)
        for token in norm.split():
            if token in self._explicit:
                return Flag(Category.EXPLICIT, token)
            if token in self._offensive:
                return Flag(Category.OFFENSIVE, token)
        if _MASKED_RE.search(text):
            return Flag(Category.OFFENSIVE, "masked word")
        return None

    def is_clean(self, text: str) -> bool:
        """True if *text* has nothing explicit or abusive (self-harm words are allowed)."""
        flag = self.check(text)
        return flag is None or flag.category is Category.SELF_HARM


# Helpline numbers in the support reply are read digit by digit, not as amounts.
_PHONE_RE = re.compile(r"\b(?:1800-\d{3}-\d{4}|14416|112)\b")


def speakable_phone_numbers(text: str) -> str:
    """``"14416"`` -> ``"1 4 4 1 6"`` so the voice reads helpline numbers digit by digit.

    Only used for the support reply: "112" elsewhere may be a real amount.
    """
    return _PHONE_RE.sub(lambda m: " ".join(m.group(0).replace("-", "")), text)


# ------------------------------------------------------------------- doses
# The model may name a fertiliser or pesticide, but must never say how much to
# use: a wrong amount can burn a crop or poison someone. The prompt says so, but
# a small model can still repeat a dose it found on the internet, so answers
# that mention such a product together with an amount are replaced in code.

_AGRO_INPUT_RE = re.compile(
    r"fertili[sz]er|urea|\bdap\b|\bnpk\b|potash|\bmop\b|ammonium|superphosphate|zinc sulphate"
    r"|pesticide|insecticide|fungicide|herbicide|weedicide|\bspray"
    r"|spinosad|chlorantraniliprole|imidacloprid|chlorpyrifos|glyphosate|mancozeb|cypermethrin"
    r"|खाद|उर्वरक|यूरिया|डीएपी|पोटाश|कीटनाशक|फफूंदनाशक|खरपतवारनाशक|दवा|दवाई|स्प्रे|छिड़काव|छिडकाव",
    re.I,
)
_AMOUNT_RE = re.compile(
    r"\d[\d.,]*\s*(?:-|–|to|से)?\s*[\d.,]*\s*"
    r"(?:kgs?|kilo(?:gram)?s?|grams?|gm|g|ml|millilit(?:re|er)s?|lit(?:re|er)s?|l|bags?"
    r"|per\s+(?:acre|hectare|bigha)|/\s*(?:acre|ha)"
    r"|किलो(?:ग्राम)?|ग्राम|लीटर|मिली(?:लीटर)?|बोरी|बोरे|बैग|प्रति\s+(?:एकड़|एकड|हेक्टेयर|बीघा))"
    r"(?![a-z])",
    re.I,
)


def mentions_dose(text: str) -> bool:
    """True if *text* names a fertiliser or pesticide and also gives an amount of something."""
    text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    return bool(_AGRO_INPUT_RE.search(text) and _AMOUNT_RE.search(text))
