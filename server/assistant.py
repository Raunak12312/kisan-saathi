"""The voice conversation: speech in → understanding → speech out, in Hindi or English.

One turn is::

    audio ─► Whisper ─► transcript ─► (voice command? ─► fixed reply)
                                   └─► LLM + farm fact sheet ─► reply
    reply ─► (Hindi: numbers to Hindi words) ─► Piper voice for the language ─► WAV

The farmer chooses the language in the web app and every request carries it
(``"hi"`` or ``"en"``). Simple commands ("फिर से बोलो" / "say it again",
"धीरे बोलो" / "speak slowly") are answered without the LLM, so they are
instant and always work.
"""

from __future__ import annotations

import contextlib
import io
import logging
import re
import threading
import time
import wave
from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum

from server.context import build_system_prompt
from server.hindi import prepare_for_speech, split_sentences
from server.language import ENGLISH, HINDI, phrase, prepare_english_for_speech
from server.llm import ChatModel, LLMError, Message, ToolReply, strip_thinking
from server.monitor import FarmMonitor
from server.safety import Category, ContentFilter, mentions_dose, speakable_phone_numbers
from server.search import WEB_SEARCH_TOOL, SearchError, WebSearch, format_results
from server.stt import SpeechToText
from server.tts import TextToSpeech

log = logging.getLogger(__name__)

# The Hindi phrases, kept as names for readability; see server/language.py.
NOT_HEARD = phrase(HINDI, "not_heard")
LLM_DOWN = phrase(HINDI, "llm_down")
NO_DATA = phrase(HINDI, "no_data")
NOTHING_TO_REPEAT = phrase(HINDI, "nothing_to_repeat")

#: Maximum number of sentences spoken per reply; longer LLM output is cut.
MAX_SENTENCES = 3
#: At most this many rounds of tool calls per question; the last round must answer.
MAX_TOOL_ROUNDS = 2
#: At most this many searches per round (a small model sometimes asks for several).
MAX_SEARCHES_PER_ROUND = 2
#: Speech is slowed by this factor after "धीरे बोलो".
SLOW_RATE = 1.3
MAX_SESSIONS = 200


class Intent(str, Enum):
    """What kind of turn this was."""

    NOT_HEARD = "not_heard"
    REPEAT = "repeat"
    SLOWER = "slower"
    FASTER = "faster"
    STOP = "stop"
    QUESTION = "question"
    GREETING = "greeting"
    #: Abusive or explicit words: a polite fixed refusal, the model never sees them.
    BLOCKED = "blocked"
    #: Words about self-harm: a kind reply with helplines instead of a refusal.
    SUPPORT = "support"


# Each command is (phrases found anywhere in a short utterance, utterances matched exactly).
# Hindi and English commands are recognised in either language, because farmers
# mix them. English phrases are whole commands ("please stop", not "stop"), so a
# short question such as "when will the rain stop" still goes to the LLM.
_COMMANDS: tuple[tuple[Intent, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        Intent.REPEAT,
        ("फिर से बोल", "फिर से सुना", "दोबारा बोल", "दोबारा सुना", "दुबारा बोल", "दुबारा सुना",
         "रिपीट", "क्या कहा", "समझ नहीं आया",
         "say again", "say it again", "say that again", "repeat that", "repeat it",
         "please repeat", "repeat please", "what did you say", "come again"),
        ("फिर से", "दोबारा", "दुबारा", "फिर से बताओ", "फिर से बताइए",
         "repeat", "again", "pardon", "sorry", "once more", "one more time"),
    ),
    (
        Intent.SLOWER,
        ("धीरे बोल", "धीरे-धीरे बोल", "धीमे बोल", "आराम से बोल",
         "speak slowly", "speak slower", "talk slowly", "talk slower", "slow down",
         "more slowly"),
        ("धीरे", "slow", "slower", "slowly", "too fast", "slower please"),
    ),
    (
        Intent.FASTER,
        ("तेज़ बोल", "तेज बोल", "जल्दी बोल", "सामान्य गति",
         "speak faster", "talk faster", "speak quickly", "speed up", "normal speed"),
        ("fast", "faster", "too slow", "faster please"),
    ),
    (
        Intent.STOP,
        ("बस करो", "रुको", "चुप हो", "बंद करो",
         "stop talking", "stop speaking", "please stop", "be quiet", "that's enough",
         "that is enough"),
        ("बस", "चुप", "stop", "stop it", "enough", "quiet", "ok stop", "okay stop"),
    ),
)  # fmt: skip


def detect_intent(transcript: str) -> Intent:
    """Classify a transcript as a built-in voice command, or a question for the LLM.

    Commands are only recognised in short utterances (five words or fewer),
    so a real question that happens to contain one of the words, such as one
    about slow ("धीरे") crop growth, still goes to the LLM.
    """
    text = transcript.strip().lower()
    if not text:
        return Intent.NOT_HEARD
    bare = re.sub(r"\s+", " ", re.sub(r"[।.!?,]", " ", text)).strip()
    if len(bare.split()) > 5:
        return Intent.QUESTION
    for intent, phrases, exact in _COMMANDS:
        if bare in exact or any(p in bare for p in phrases):
            return intent
    return Intent.QUESTION


@dataclass
class Session:
    """Per-browser conversation state."""

    history: deque[Message] = field(default_factory=lambda: deque(maxlen=12))
    last_reply: str = ""
    rate: float = 1.0
    lang: str = HINDI

    def use_language(self, lang: str) -> None:
        """Switch language; the conversation so far is forgotten so the LLM does not mix them."""
        if lang != self.lang:
            self.lang = lang
            self.history.clear()
            self.last_reply = ""


@dataclass
class Turn:
    """The result of one conversational turn."""

    intent: Intent
    transcript: str
    reply: str
    audio_wav: bytes
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    lang: str = HINDI
    #: Websites used for the answer (empty when the farm data was enough).
    sources: list[str] = field(default_factory=list)
    #: Why a guardrail acted: offensive, explicit, self_harm or reply_blocked.
    moderation: str | None = None


_SENTENCE_END_RE = re.compile(r"(?<=[।?!.])\s+")


def complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Split streamed text into finished sentences and the unfinished rest.

    A sentence is finished when its end mark (। ? ! .) is followed by a space,
    so "6.5" is not split. A ``<think>`` block is skipped once it is closed.
    """
    if "<think>" in buffer:
        if "</think>" not in buffer:
            return [], buffer
        buffer = strip_thinking(buffer)
    parts = _SENTENCE_END_RE.split(buffer)
    return [p.strip() for p in parts[:-1] if p.strip()], parts[-1]


def join_wavs(wavs: list[bytes]) -> bytes:
    """Concatenate WAV files that share one format (one voice) into one WAV."""
    if len(wavs) <= 1:
        return wavs[0] if wavs else b""
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        for i, data in enumerate(wavs):
            with wave.open(io.BytesIO(data), "rb") as reader:
                if i == 0:
                    writer.setparams(reader.getparams())
                writer.writeframes(reader.readframes(reader.getnframes()))
    return out.getvalue()


def collect_turn(events: Iterable[dict]) -> Turn:
    """Gather a stream of turn events into one :class:`Turn` with the reply audio joined."""
    wavs: list[bytes] = []
    turn: Turn | None = None
    for event in events:
        if event["type"] == "audio" and event["kind"] == "reply":
            wavs.append(event["wav"])
        elif event["type"] == "done":
            turn = event["turn"]
    assert turn is not None, "a turn always ends with a done event"
    turn.audio_wav = join_wavs(wavs)
    return turn


def tidy_reply(text: str, *, max_sentences: int = MAX_SENTENCES) -> str:
    """Clean an LLM reply for speech: drop thinking tags and cap its length."""
    sentences = split_sentences(strip_thinking(text))
    return " ".join(sentences[:max_sentences]).strip()


@dataclass
class _Answer:
    """What the language model step produced for one question."""

    reply: str
    error: str | None = None
    sources: list[str] = field(default_factory=list)
    search_s: float = 0.0
    searches: list[str] = field(default_factory=list)
    moderation: str | None = None
    #: Sentences already spoken, in order.
    sentences: list[str] = field(default_factory=list)
    #: Stop generating (sentence limit reached, or a guardrail replaced the rest).
    finished: bool = False
    started: float = 0.0
    tts_s: float = 0.0
    first_audio_s: float | None = None


class UnsupportedLanguage(ValueError):
    """Raised when a request asks for a language that has no voice installed."""


class VoiceAssistant:
    """Ties STT, the LLM, TTS and the farm monitor together."""

    def __init__(
        self,
        stt: SpeechToText,
        llm: ChatModel,
        tts: TextToSpeech | Mapping[str, TextToSpeech],
        monitor: FarmMonitor,
        *,
        max_history_turns: int = 3,
        voice_gender: str = "female",
        search: WebSearch | None = None,
        search_max_results: int = 4,
        content_filter: ContentFilter | None = None,
    ) -> None:
        """Create an assistant; the components are injected so tests can fake them.

        *tts* is either one Hindi voice, or a mapping from language code to
        voice (``{"hi": ..., "en": ...}``). Only languages with a voice are
        offered to the farmer.
        """
        self.stt = stt
        self.llm = llm
        self.voices: dict[str, TextToSpeech] = (
            dict(tts) if isinstance(tts, Mapping) else {HINDI: tts}
        )
        if not self.voices:
            raise ValueError("At least one voice is needed")
        self.monitor = monitor
        self._max_history_messages = max(0, max_history_turns) * 2
        self._voice_gender = voice_gender
        # Web search is used only when a search service is configured and the
        # language model supports tool calls.
        self.search = search if hasattr(llm, "chat_with_tools") else None
        self._search_max_results = search_max_results
        # Guardrails are always on; the filter can be given extra words.
        self.content_filter = content_filter or ContentFilter()
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._sessions_lock = threading.Lock()
        # One GPU, one conversation at a time: keeps VRAM use predictable.
        self._pipeline_lock = threading.Lock()
        self._tts_cache: dict[tuple[str, str, float], bytes] = {}

    @property
    def languages(self) -> list[str]:
        """Languages the farmer can choose (those with a voice installed)."""
        return [lang for lang in (HINDI, ENGLISH) if lang in self.voices]

    @property
    def tts(self) -> TextToSpeech:
        """The voice of the first available language (Hindi when installed)."""
        return self.voices[self.languages[0]]

    def check_language(self, lang: str) -> str:
        """Return *lang* if it can be spoken, otherwise raise :class:`UnsupportedLanguage`."""
        if lang not in self.voices:
            raise UnsupportedLanguage(
                f"Language {lang!r} is not available (installed: {', '.join(self.languages)})"
            )
        return lang

    # ------------------------------------------------------------ sessions

    def session(self, session_id: str) -> Session:
        """Return (creating if needed) the session for *session_id*."""
        with self._sessions_lock:
            session = self._sessions.pop(session_id, None) or Session()
            self._sessions[session_id] = session
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
            return session

    # -------------------------------------------------------------- speech

    def speak(
        self, text: str, *, lang: str = HINDI, rate: float = 1.0, cache: bool = False
    ) -> bytes:
        """Synthesize *text* with the voice for *lang*.

        Hindi text first has its numbers and symbols spelled out in Hindi
        words; English text only has symbols cleaned up.
        """
        key = (lang, text, rate)
        if cache and key in self._tts_cache:
            return self._tts_cache[key]
        spoken = prepare_english_for_speech(text) if lang == ENGLISH else prepare_for_speech(text)
        audio = self.voices[self.check_language(lang)].synthesize(spoken, rate=rate)
        if cache:
            self._tts_cache[key] = audio
        return audio

    def greeting_text(self, lang: str = HINDI) -> str:
        """What the assistant says when the farmer opens the app."""
        name = self.monitor.profile.farmer(lang)
        _, _, alerts = self.monitor.current()
        if not self.monitor.ready:
            status = phrase(lang, "greet_loading")
        elif len(alerts) == 1:
            status = phrase(lang, "greet_alert_one")
        elif alerts:
            status = phrase(lang, "greet_alerts", count=len(alerts))
        else:
            status = phrase(lang, "greet_ok")
        # Without a name in the profile the greeting is "Hi User" / "हैलो यूज़र".
        intro = phrase(lang, "greet_intro", name=name or phrase(lang, "default_name"))
        return f"{intro} {status} {phrase(lang, 'greet_outro')}"

    def greet(self, session_id: str, lang: str = HINDI) -> Turn:
        """Speak the greeting and remember it as the last reply."""
        self.check_language(lang)
        session = self.session(session_id)
        session.use_language(lang)
        text = self.greeting_text(lang)
        session.last_reply = text
        audio = self.speak(text, lang=lang, rate=session.rate)
        return Turn(Intent.GREETING, "", text, audio, lang=lang)

    # --------------------------------------------------------------- turns
    #
    # A turn is produced as a stream of events, so the farmer hears the first
    # sentence while the model is still writing the next one:
    #
    #   {"type": "transcript", "text", "intent"}           what was heard
    #   {"type": "status", "status": "searching"}          a web search started
    #   {"type": "audio", "text", "wav", "kind"}           one sentence (kind: reply or filler)
    #   {"type": "done", "turn": Turn}                     the whole turn (audio_wav empty)
    #
    # handle_audio / handle_text collect the same events into one Turn.

    def handle_audio(self, session_id: str, audio: bytes, lang: str = HINDI) -> Turn:
        """Run a full voice turn for the recorded *audio*, spoken in *lang*."""
        return collect_turn(self.stream_audio(session_id, audio, lang))

    def handle_text(self, session_id: str, text: str, lang: str = HINDI) -> Turn:
        """Run a turn from already-transcribed text (used by tests and the debug API)."""
        return collect_turn(self.stream_text(session_id, text, lang))

    def stream_audio(self, session_id: str, audio: bytes, lang: str = HINDI) -> Iterator[dict]:
        """Like :meth:`handle_audio`, but yields events as soon as each part is ready."""
        self.check_language(lang)
        with self._pipeline_lock:
            t0 = time.perf_counter()
            transcript = self.stt.transcribe(audio, lang).text
            stt_s = time.perf_counter() - t0
            yield from self._events(session_id, transcript, lang, stt_s=stt_s)

    def stream_text(self, session_id: str, text: str, lang: str = HINDI) -> Iterator[dict]:
        """Like :meth:`handle_text`, but yields events as soon as each part is ready."""
        self.check_language(lang)
        with self._pipeline_lock:
            yield from self._events(session_id, text, lang)

    def _events(
        self, session_id: str, transcript: str, lang: str, *, stt_s: float | None = None
    ) -> Iterator[dict]:
        session = self.session(session_id)
        session.use_language(lang)
        intent = detect_intent(transcript)
        answer = _Answer("")
        # Guardrail 1: what the farmer said, before anything else sees it.
        flag = self.content_filter.check(transcript) if intent is not Intent.NOT_HEARD else None
        if flag is not None:
            log.info("guardrail: %s", flag.category.value)  # never log the words themselves
            answer.moderation = flag.category.value
            intent = Intent.SUPPORT if flag.category is Category.SELF_HARM else Intent.BLOCKED
        yield {"type": "transcript", "text": transcript, "intent": intent.value}

        answer.started = time.perf_counter()
        if intent is Intent.QUESTION:
            yield from self._ask_llm(session, transcript, lang, answer)
        else:
            if intent is Intent.SUPPORT:
                reply = phrase(lang, "support")
            elif intent is Intent.BLOCKED:
                explicit = flag is not None and flag.category is Category.EXPLICIT
                reply = phrase(lang, "blocked_explicit" if explicit else "blocked_offensive")
            elif intent is Intent.NOT_HEARD:
                reply = phrase(lang, "not_heard")
            elif intent is Intent.REPEAT:
                reply = session.last_reply or phrase(lang, "nothing_to_repeat")
            elif intent is Intent.SLOWER:
                session.rate = SLOW_RATE
                reply = phrase(lang, "slower")
            elif intent is Intent.FASTER:
                session.rate = 1.0
                reply = phrase(lang, "normal_speed")
            else:  # Intent.STOP
                reply = phrase(lang, "stopped")
            answer.reply = reply
            spoken = speakable_phone_numbers(reply) if intent is Intent.SUPPORT else reply
            # Fixed phrases are spoken in one piece and cached; a repeated reply is not.
            yield self._say(spoken, lang, session, answer, cache=intent is not Intent.REPEAT,
                            text=reply)  # fmt: skip

        if intent not in {Intent.NOT_HEARD, Intent.REPEAT, Intent.STOP}:
            session.last_reply = answer.reply
        total_s = time.perf_counter() - answer.started
        llm_s = max(0.0, total_s - answer.search_s - answer.tts_s)
        timings: dict[str, float] = {}
        if stt_s is not None:
            timings["stt_s"] = round(stt_s, 3)
        timings["llm_s"] = round(llm_s, 3)
        timings["tts_s"] = round(answer.tts_s, 3)
        if answer.searches:
            timings["search_s"] = round(answer.search_s, 3)
        if answer.first_audio_s is not None:
            # From the end of the recording to the first sound the farmer hears.
            timings["first_audio_s"] = round(answer.first_audio_s + (stt_s or 0.0), 3)
        log.info(
            "turn lang=%s intent=%s first_audio=%.2fs llm=%.2fs search=%.2fs tts=%.2fs",
            lang, intent.value, timings.get("first_audio_s", 0.0), llm_s, answer.search_s,
            answer.tts_s,
        )  # fmt: skip
        turn = Turn(
            intent=intent,
            transcript=transcript,
            reply=answer.reply,
            audio_wav=b"",
            timings=timings,
            error=answer.error,
            lang=lang,
            sources=answer.sources,
            moderation=answer.moderation,
        )
        yield {"type": "done", "turn": turn}

    def _say(
        self,
        spoken: str,
        lang: str,
        session: Session,
        answer: _Answer,
        *,
        kind: str = "reply",
        cache: bool = False,
        text: str | None = None,
    ) -> dict:
        """Synthesize one piece of speech and wrap it as an ``audio`` event."""
        t0 = time.perf_counter()
        wav = self.speak(spoken, lang=lang, rate=session.rate, cache=cache)
        answer.tts_s += time.perf_counter() - t0
        if answer.first_audio_s is None:
            answer.first_audio_s = time.perf_counter() - answer.started
        return {"type": "audio", "text": text or spoken, "wav": wav, "kind": kind}

    def _ask_llm(
        self, session: Session, question: str, lang: str, answer: _Answer
    ) -> Iterator[dict]:
        snapshot, statuses, alerts = self.monitor.current()
        if snapshot is None:
            answer.reply = phrase(lang, "no_data")
            answer.error = self.monitor.last_error or "farm data not loaded yet"
            yield self._say(answer.reply, lang, session, answer, cache=True)
            return
        system = build_system_prompt(
            self.monitor.profile,
            statuses,
            alerts,
            source=snapshot.source,
            voice_gender=self._voice_gender,
            lang=lang,
            web_search=self.search is not None,
        )
        history = (
            list(session.history)[-self._max_history_messages :]
            if (self._max_history_messages)
            else []
        )
        messages: list[Message] = [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": question},
        ]
        try:
            yield from self._generate(messages, lang, session, answer)
        except LLMError as exc:
            log.warning("LLM failed: %s", exc)
            answer.error = str(exc)
            if not answer.sentences:  # nothing said yet: apologise
                answer.reply = phrase(lang, "llm_down")
                yield self._say(answer.reply, lang, session, answer, cache=True)
            return
        if not answer.reply:
            answer.reply = phrase(lang, "llm_down")
            answer.error = "empty reply from the language model"
            yield self._say(answer.reply, lang, session, answer, cache=True)
            return
        if answer.moderation is None:
            # Only the question and the final answer are remembered, not the search
            # results, so follow-up questions stay within the model's context.
            session.history.append({"role": "user", "content": question})
            session.history.append({"role": "assistant", "content": answer.reply})

    def _pieces(self, messages: list[Message], tools: list[dict]) -> Iterator[str | ToolReply]:
        """The model's reply as text pieces followed by one ToolReply (streamed when possible)."""
        llm = self.llm
        if hasattr(llm, "stream_with_tools"):
            yield from llm.stream_with_tools(messages, tools)
        elif hasattr(llm, "chat_with_tools") and self.search is not None:
            reply: ToolReply = llm.chat_with_tools(messages, tools)
            if reply.content:
                yield reply.content
            yield reply
        else:
            text = llm.chat(messages)
            yield text
            yield ToolReply(text)

    def _generate(
        self, messages: list[Message], lang: str, session: Session, answer: _Answer
    ) -> Iterator[dict]:
        """Speak the model's answer sentence by sentence, running web searches it asks for.

        Each new sentence is checked together with everything already said
        (guardrails and the dose check) before it is spoken. In the last tool
        round no tools are offered, so the model has to answer.
        """
        messages = list(messages)
        rounds = MAX_TOOL_ROUNDS + 1 if self.search is not None else 1
        for round_ in range(rounds):
            tools = (
                [WEB_SEARCH_TOOL] if self.search is not None and round_ < MAX_TOOL_ROUNDS else []
            )
            buffer = ""
            final: ToolReply | None = None
            with contextlib.closing(self._pieces(messages, tools)) as pieces:
                for piece in pieces:
                    if isinstance(piece, ToolReply):
                        final = piece
                        break
                    buffer += piece
                    sentences, buffer = complete_sentences(buffer)
                    for sentence in sentences:
                        yield from self._accept(sentence, lang, session, answer)
                        if answer.finished:
                            return  # closing the stream stops the model
            if final is not None and final.tool_calls and tools:
                calls = final.tool_calls[:MAX_SEARCHES_PER_ROUND]
                if not answer.searches and any(c.name == "web_search" for c in calls):
                    # Say something right away instead of going silent during the search.
                    yield {"type": "status", "status": "searching"}
                    yield self._say(phrase(lang, "searching"), lang, session, answer,
                                    kind="filler", cache=True)  # fmt: skip
                results = [self._run_tool(c.name, c.arguments, answer) for c in calls]
                messages += self.llm.tool_messages(ToolReply(final.content, calls), results)
                continue
            for sentence in split_sentences(strip_thinking(buffer)):
                yield from self._accept(sentence, lang, session, answer)
                if answer.finished:
                    return
            return

    def _accept(
        self, sentence: str, lang: str, session: Session, answer: _Answer
    ) -> Iterator[dict]:
        """Check one new sentence (with everything said before it), then speak it."""
        sentence = sentence.strip()
        if not sentence:
            return
        candidate = " ".join([*answer.sentences, sentence])
        # Guardrail 3: what the model answers, before it is spoken (and not remembered).
        if not self.content_filter.is_clean(candidate):
            log.info("guardrail: blocked a model reply")
            yield from self._replace(answer, lang, session, "reply_blocked", "reply_blocked")
            return
        # No fertiliser or pesticide amounts, even if the model found one online.
        if mentions_dose(candidate):
            log.info("guardrail: removed a fertiliser/pesticide dose from a reply")
            yield from self._replace(answer, lang, session, "dose_blocked", "dose")
            return
        answer.sentences.append(sentence)
        answer.reply = candidate
        if len(answer.sentences) >= MAX_SENTENCES:
            answer.finished = True
        yield self._say(sentence, lang, session, answer)

    def _replace(
        self, answer: _Answer, lang: str, session: Session, key: str, moderation: str
    ) -> Iterator[dict]:
        """Stop the answer here and say a fixed safe sentence instead of the rest."""
        safe = phrase(lang, key)
        answer.reply = " ".join([*answer.sentences, safe])
        answer.moderation = moderation
        answer.finished = True
        yield self._say(safe, lang, session, answer, cache=True)

    def _run_tool(self, name: str, arguments: dict, answer: _Answer) -> str:
        """Run one tool call and return its result as text for the model."""
        query = str(arguments.get("query", "")).strip()
        if name != "web_search" or not query:
            return "This tool is not available. Answer without it."
        # Guardrail 2: no explicit or abusive searches, and no such results.
        if not self.content_filter.is_clean(query):
            log.info("guardrail: refused a web search")
            return "This search is not allowed. Politely decline and offer help with farming."
        assert self.search is not None
        t0 = time.perf_counter()
        try:
            results = self.search.search(query[:200], max_results=self._search_max_results)
        except SearchError as exc:
            log.warning("web search failed: %s", exc)
            return "The internet search failed right now. Tell the farmer you could not check."
        finally:
            answer.search_s += time.perf_counter() - t0
            answer.searches.append(query)
        log.info("web search %r: %d results", query, len(results))
        results = [r for r in results if self.content_filter.is_clean(f"{r.title} {r.snippet}")]
        for r in results:
            if r.source and r.source not in answer.sources:
                answer.sources.append(r.source)
        return format_results(results)

    def alert_audio(self, alert_id: str, lang: str = HINDI) -> bytes | None:
        """Spoken version of an alert in *lang* (cached), or ``None`` if the ID is unknown."""
        self.check_language(lang)
        alert = self.monitor.find_alert(alert_id)
        if alert is None:
            return None
        text = f"{phrase(lang, 'alert_prefix')} {alert.text(lang)}"
        return self.speak(text, lang=lang, cache=True)

    def warm_up(self) -> None:
        """Run each voice and Whisper once, so the first real question is not slower.

        The first GPU run of a model sets up its kernels and memory (about 0.5 s
        extra for Whisper); doing that at startup keeps it out of the first answer.
        """
        sample = b""
        for lang in self.languages:
            audio = self.speak(phrase(lang, "stopped"), lang=lang)
            sample = sample or audio
        if sample:
            self.stt.transcribe(sample, self.languages[0])
