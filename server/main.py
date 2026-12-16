"""FastAPI server: serves the voice web app and the voice API.

Run natively::

    uvicorn server.main:app_from_env --factory --host 127.0.0.1 --port 8600

Endpoints (all ``/api`` routes require ``API_TOKEN`` when it is set):

* ``GET  /``                         the voice web app
* ``GET  /api/health``               component and data status
* ``GET  /api/greeting``             spoken greeting
* ``POST /api/converse``             recorded audio in → spoken reply out
* ``POST /api/ask``                  text in → spoken reply out (debugging/tests)
* ``GET  /api/alerts?after=<seq>``   alerts not yet announced
* ``GET  /api/alerts/{id}/audio``    an alert as WAV audio

Every route that speaks or returns text takes ``lang`` (``hi`` or ``en``);
without it, ``DEFAULT_LANGUAGE`` is used.
* ``GET  /api/status``               field status as JSON (debugging)
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from server.assistant import Intent, Turn, UnsupportedLanguage, VoiceAssistant
from server.config import BASE_DIR, Settings, load_dotenv
from server.farm import NUTRIENT_NAMES_EN, NUTRIENT_NAMES_HI, FarmProfile
from server.language import ENGLISH, HINDI

log = logging.getLogger("kisan_saathi")
WEB_DIR = BASE_DIR / "web"


def get_assistant(request: Request) -> VoiceAssistant:
    """FastAPI dependency: the app's assistant (503 while models are still loading)."""
    assistant = request.app.state.assistant
    if assistant is None:
        raise HTTPException(status_code=503, detail="Assistant is still starting")
    return assistant


# Module level so FastAPI can resolve it from the (postponed) annotations.
AssistantDep = Annotated[VoiceAssistant, Depends(get_assistant)]
LANG_PATTERN = "^(hi|en)$"
LangQuery = Annotated[str | None, Query(pattern=LANG_PATTERN)]


class AskRequest(BaseModel):
    """Body of ``POST /api/ask``."""

    session_id: str = Field(min_length=1, max_length=64)
    text: str = Field(max_length=500)
    lang: str | None = Field(default=None, pattern=LANG_PATTERN)


def vocabulary_hint(profile: FarmProfile, lang: str = HINDI) -> str:
    """Words Whisper should expect: this farm's crops and fields, nutrients and commands."""
    if lang == ENGLISH:
        crops = [w for f in profile.fields for w in (f.crop_en, f.name_en) if w]
        words = [*filter(None, [profile.farmer("en")]), *dict.fromkeys(crops),
                 *NUTRIENT_NAMES_EN.values(),
                 "sensor", "fertiliser", "urea", "repeat that", "speak slowly"]  # fmt: skip
        return "A farmer talking to Kisan Saathi about: " + ", ".join(words) + "."
    crops = [w for f in profile.fields for w in (f.crop_hi, f.name_hi) if w]
    words = [*dict.fromkeys(crops), *NUTRIENT_NAMES_HI.values(), "सेंसर", "खाद", "यूरिया",
             "फिर से बोलो", "धीरे बोलो", "तेज़ बोलो"]  # fmt: skip
    return "किसान साथी से बातचीत: " + ", ".join(words) + "।"


def build_assistant(settings: Settings) -> VoiceAssistant:
    """Create the real components (loads Whisper and Piper; may take a few seconds)."""
    from server.datasource import ChainDataSource, DemoDataSource, FarmDataSource
    from server.farm import load_profile
    from server.llm import ChatModel, OllamaChat, OpenAICompatChat
    from server.monitor import FarmMonitor
    from server.safety import ContentFilter
    from server.stt import WhisperSTT
    from server.tts import PiperTTS

    profile = load_profile(settings.farm_profile)
    source: FarmDataSource
    if settings.data_source == "chain":
        source = ChainDataSource.connect(settings.rpc_url, settings.contract_address)
    else:
        source = DemoDataSource()
    monitor = FarmMonitor(profile, source, stale_after_hours=settings.stale_after_hours)

    llm: ChatModel
    if settings.llm_backend == "openai":
        llm = OpenAICompatChat(
            settings.llm_base_url,
            settings.llm_model,
            settings.llm_api_key,
            temperature=settings.llm_temperature,
            timeout_s=settings.request_timeout_s,
        )
    else:
        llm = OllamaChat(
            settings.llm_base_url,
            settings.llm_model,
            temperature=settings.llm_temperature,
            num_ctx=settings.num_ctx,
            keep_alive=settings.keep_alive,
            timeout_s=settings.request_timeout_s,
        )
    stt = WhisperSTT(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        language=settings.default_language,
        vocabulary_hints={lang: vocabulary_hint(profile, lang) for lang in (HINDI, ENGLISH)},
    )
    voice_options = {
        "base_rate": settings.speech_rate,
        "device": settings.tts_device,
        "gpu_mem_mb": settings.tts_gpu_mem_mb,
    }
    voices = {HINDI: PiperTTS(settings.piper_voice, **voice_options)}
    if settings.piper_voice_en.is_file():
        voices[ENGLISH] = PiperTTS(settings.piper_voice_en, **voice_options)
    else:
        log.warning(
            "English voice not found (%s); only Hindi is offered. "
            "Run scripts/download_models.py to add it.",
            settings.piper_voice_en,
        )
    search = None
    if settings.web_search == "duckduckgo":
        from server.search import DuckDuckGoSearch

        search = DuckDuckGoSearch(region=settings.search_region)
    return VoiceAssistant(
        stt,
        llm,
        voices,
        monitor,
        max_history_turns=settings.max_history_turns,
        voice_gender=settings.voice_gender,
        search=search,
        search_max_results=settings.search_max_results,
        content_filter=ContentFilter.from_file(BASE_DIR / "config" / "blocked_words.txt"),
    )


async def _refresh_loop(assistant: VoiceAssistant, interval_s: int) -> None:
    """Refresh the farm data forever (the first refresh happens immediately)."""
    while True:
        await asyncio.to_thread(assistant.monitor.refresh)
        await asyncio.sleep(interval_s)


def _warm_up(assistant: VoiceAssistant) -> None:
    """Run each model once at startup so the farmer's first question is as fast as the rest."""
    try:
        assistant.warm_up()
        log.info("Speech models warmed up")
    except Exception as exc:  # best effort
        log.warning("Speech warm-up failed: %s", exc)
    warm = getattr(assistant.llm, "warm_up", None)
    if warm is None:
        return
    try:
        warm()
        log.info("LLM warmed up")
    except Exception as exc:  # warm-up is best effort; the first question will retry
        log.warning("LLM warm-up failed: %s", exc)


def _event_json(event: dict[str, Any]) -> dict[str, Any]:
    """One streamed turn event as JSON (audio as base64; blocked words hidden)."""
    kind = event["type"]
    if kind == "audio":
        return {
            "type": "audio",
            "kind": event["kind"],
            "text": event["text"],
            "audio_wav_b64": base64.b64encode(event["wav"]).decode("ascii"),
        }
    if kind == "transcript":
        blocked = event["intent"] == Intent.BLOCKED.value
        return {"type": "transcript", "intent": event["intent"],
                "text": "•••" if blocked else event["text"]}  # fmt: skip
    if kind == "done":
        return {"type": "done", **_turn_json(event["turn"])}
    return event


def _turn_json(turn: Turn) -> dict[str, Any]:
    return {
        "lang": turn.lang,
        "intent": turn.intent.value,
        # Blocked words are not sent back to the page (or anywhere else).
        "transcript": "•••" if turn.intent is Intent.BLOCKED else turn.transcript,
        "reply": turn.reply,
        "audio_wav_b64": base64.b64encode(turn.audio_wav).decode("ascii"),
        "sources": turn.sources,
        "moderation": turn.moderation,
        "timings": turn.timings,
        "error": turn.error,
    }


def create_app(
    settings: Settings, assistant: VoiceAssistant | None = None, *, background: bool = True
) -> FastAPI:
    """Build the FastAPI app.

    Tests pass a ready-made *assistant* with fake components and
    ``background=False`` (no refresh loop, no LLM warm-up).
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.assistant is None:
            app.state.assistant = await asyncio.to_thread(build_assistant, settings)
        task = None
        if background:
            task = asyncio.create_task(_refresh_loop(app.state.assistant, settings.data_refresh_s))
            threading.Thread(target=_warm_up, args=(app.state.assistant,), daemon=True).start()
        yield
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="Kisan Saathi voice assistant", lifespan=lifespan)
    app.state.assistant = assistant

    @app.middleware("http")
    async def revalidate_web_app(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Make browsers check for a newer page and script on every load.

        Without this, Chrome may keep an old ``app.js`` after an update while
        loading the new ``index.html``, and the page stops working. The ETag
        makes the check cheap: an unchanged file is answered with 304.
        """
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    def require_token(
        x_api_token: Annotated[str | None, Header()] = None,
        token: Annotated[str | None, Query()] = None,
    ) -> None:
        if not settings.api_token:
            return
        supplied = x_api_token or token or ""
        if not hmac.compare_digest(supplied, settings.api_token):
            raise HTTPException(status_code=401, detail="Missing or wrong API token")

    Auth = Depends(require_token)

    def language(assistant: VoiceAssistant, lang: str | None) -> str:
        """The request's language, checked against the installed voices (400 if missing)."""
        try:
            return assistant.check_language(lang or settings.default_language)
        except UnsupportedLanguage as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health", dependencies=[Auth])
    def health(assistant: AssistantDep) -> dict[str, Any]:
        monitor = assistant.monitor
        snapshot, _, alerts = monitor.current()
        return {
            "status": "ok",
            "farmer": monitor.profile.farmer_name,
            "data_ready": monitor.ready,
            "data_source": snapshot.source if snapshot else None,
            "data_origin": snapshot.origin if snapshot else None,
            "last_refresh": monitor.last_refresh,
            "last_error": monitor.last_error,
            "active_alerts": len(alerts),
            "stt_device": getattr(assistant.stt, "device", None),
            "tts_device": getattr(assistant.tts, "device", None),
            "llm_model": getattr(assistant.llm, "model", None),
            "web_search": getattr(assistant.search, "name", None),
            "languages": assistant.languages,
            "default_language": settings.default_language
            if settings.default_language in assistant.languages
            else assistant.languages[0],
        }

    @app.get("/api/greeting", dependencies=[Auth])
    def greeting(
        assistant: AssistantDep,
        session_id: Annotated[str, Query(max_length=64)] = "default",
        lang: LangQuery = None,
    ) -> dict[str, Any]:
        return _turn_json(assistant.greet(session_id, language(assistant, lang)))

    @app.post("/api/converse", dependencies=[Auth])
    async def converse(
        assistant: AssistantDep,
        audio: Annotated[UploadFile, File()],
        session_id: Annotated[str, Form(max_length=64)] = "default",
        lang: Annotated[str | None, Form(pattern=LANG_PATTERN)] = None,
    ) -> dict[str, Any]:
        chosen = language(assistant, lang)
        data = await audio.read(settings.max_audio_bytes + 1)
        if len(data) > settings.max_audio_bytes:
            raise HTTPException(status_code=413, detail="Recording is too long")
        if not data:
            raise HTTPException(status_code=400, detail="Empty recording")
        turn = await asyncio.to_thread(assistant.handle_audio, session_id, data, chosen)
        return _turn_json(turn)

    @app.post("/api/converse/stream", dependencies=[Auth])
    async def converse_stream(
        assistant: AssistantDep,
        audio: Annotated[UploadFile, File()],
        session_id: Annotated[str, Form(max_length=64)] = "default",
        lang: Annotated[str | None, Form(pattern=LANG_PATTERN)] = None,
    ) -> StreamingResponse:
        """The same turn as /api/converse, streamed as one JSON event per line.

        The page starts playing the first sentence while later ones are still
        being written. The turn runs in a worker thread; if the page goes away
        (for example the farmer taps to interrupt), the worker stops at the
        next event, which also stops the language model.
        """
        chosen = language(assistant, lang)
        data = await audio.read(settings.max_audio_bytes + 1)
        if len(data) > settings.max_audio_bytes:
            raise HTTPException(status_code=413, detail="Recording is too long")
        if not data:
            raise HTTPException(status_code=400, detail="Empty recording")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        cancelled = threading.Event()

        def work() -> None:
            events = assistant.stream_audio(session_id, data, chosen)
            try:
                for event in events:
                    if cancelled.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception as exc:  # reported to the page instead of a broken stream
                log.exception("streamed turn failed")
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "error": str(exc)})
            finally:
                events.close()  # releases the pipeline lock and closes the model stream
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=work, name="turn", daemon=True).start()

        async def lines() -> AsyncIterator[bytes]:
            try:
                while (event := await queue.get()) is not None:
                    yield (json.dumps(_event_json(event), ensure_ascii=False) + "\n").encode()
            finally:
                cancelled.set()

        return StreamingResponse(
            lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"}
        )

    @app.post("/api/ask", dependencies=[Auth])
    async def ask(assistant: AssistantDep, body: AskRequest) -> dict[str, Any]:
        chosen = language(assistant, body.lang)
        turn = await asyncio.to_thread(assistant.handle_text, body.session_id, body.text, chosen)
        return _turn_json(turn)

    @app.get("/api/alerts", dependencies=[Auth])
    def alerts(
        assistant: AssistantDep,
        after: Annotated[int, Query(ge=0)] = 0,
        lang: LangQuery = None,
    ) -> dict[str, Any]:
        chosen = language(assistant, lang)
        monitor = assistant.monitor
        return {
            "latest_seq": monitor.latest_seq,
            "alerts": [
                {
                    "seq": a.seq,
                    "id": a.alert.id,
                    "field_id": a.alert.field_id,
                    "kind": a.alert.kind,
                    "severity": a.alert.severity.value,
                    "text": a.alert.text(chosen),
                }
                for a in monitor.alerts_after(after)
            ],
        }

    @app.get("/api/alerts/{alert_id}/audio", dependencies=[Auth])
    def alert_audio(assistant: AssistantDep, alert_id: str, lang: LangQuery = None) -> Response:
        audio = assistant.alert_audio(alert_id, language(assistant, lang))
        if audio is None:
            raise HTTPException(status_code=404, detail="Unknown alert")
        return Response(audio, media_type="audio/wav")

    @app.get("/api/status", dependencies=[Auth])
    def status(assistant: AssistantDep) -> dict[str, Any]:
        snapshot, statuses, alerts_now = assistant.monitor.current()
        return {
            "source": snapshot.source if snapshot else None,
            "fields": [
                {
                    "field_id": fs.profile.field_id,
                    "name": fs.profile.name_hi,
                    "name_en": fs.profile.english_name,
                    "age_hours": fs.age_hours,
                    "active_devices": fs.active_devices,
                    "revoked_devices": fs.revoked_devices,
                    "latest": asdict(fs.latest) if fs.latest else None,
                    "nutrients": [{**asdict(ns), "level": ns.level.value} for ns in fs.nutrients],
                }
                for fs in statuses
            ],
            "alerts": [{"hi": a.text_hi, "en": a.text_en} for a in alerts_now],
        }

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


def app_from_env() -> FastAPI:
    """App factory for ``uvicorn server.main:app_from_env --factory`` (reads ``.env``)."""
    load_dotenv(BASE_DIR / ".env")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return create_app(Settings.from_env())
