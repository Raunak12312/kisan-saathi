"""Settings loaded from environment variables (see ``.env.example``).

Nothing is hardcoded: every URL, model and threshold comes from the
environment, with safe defaults for local development.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

#: Root of the voice-assistant folder; relative paths in settings resolve from here.
BASE_DIR = Path(__file__).resolve().parent.parent


class ConfigError(ValueError):
    """Raised when an environment variable is missing or invalid."""


def load_dotenv(path: Path) -> None:
    """Load ``KEY=VALUE`` lines from *path* into ``os.environ`` (existing vars win).

    A tiny parser instead of a dependency: blank lines and ``#`` comments are
    skipped and surrounding quotes are removed. Docker Compose passes the same
    file through ``env_file``, so this only matters for native runs.
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def _get(env: Mapping[str, str], key: str, default: str) -> str:
    value = env.get(key, "").strip()
    return value or default


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = _get(env, key, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc


def _float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = _get(env, key, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be a number, got {raw!r}") from exc


def _bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = _get(env, key, "true" if default else "false").lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{key} must be true or false, got {raw!r}")


def _path(env: Mapping[str, str], key: str, default: str) -> Path:
    path = Path(_get(env, key, default))
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def _ipv4_localhost(url: str) -> str:
    """Use 127.0.0.1 instead of ``localhost`` in a URL.

    On Windows, "localhost" is tried as IPv6 (::1) first. Docker publishes
    Ollama on IPv4 only, so every new connection waited about 2 seconds for
    the IPv6 attempt to fail before trying IPv4 (measured: 2.4 s vs 0.17 s
    per request).
    """
    return re.sub(r"^(https?://)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", url, flags=re.I)


def _model_ref(value: str) -> str:
    """A Whisper model: a local folder (resolved from BASE_DIR) or a model name like "small"."""
    path = Path(value)
    if path.is_absolute() or ("/" not in value and "\\" not in value):
        return value
    return str((BASE_DIR / path).resolve())


@dataclass(frozen=True)
class Settings:
    """All runtime settings for the voice server."""

    # Access
    api_token: str
    # Speech to text
    stt_backend: str
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    #: Language used when a request names none: "hi" or "en".
    default_language: str
    # Language model
    llm_backend: str
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_temperature: float
    num_ctx: int
    keep_alive: str
    request_timeout_s: float
    # Text to speech
    tts_backend: str
    piper_voice: Path
    #: English Piper voice; English is offered only when this file exists.
    piper_voice_en: Path
    voice_gender: str
    speech_rate: float
    #: Where Piper runs: auto (GPU if onnxruntime-gpu works), cuda or cpu.
    tts_device: str
    #: GPU memory cap per voice in MB (only one voice speaks at a time).
    tts_gpu_mem_mb: int
    # Farm data
    data_source: str
    rpc_url: str
    contract_address: str
    farm_profile: Path
    data_refresh_s: int
    stale_after_hours: float
    # Conversation
    max_history_turns: int
    max_audio_bytes: int
    # Internet search for questions the farm data cannot answer
    web_search: str
    search_region: str
    search_max_results: int

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from *env* (defaults to ``os.environ``) and validate them."""
        e = os.environ if env is None else env
        settings = cls(
            api_token=_get(e, "API_TOKEN", ""),
            stt_backend=_get(e, "STT_BACKEND", "whisper").lower(),
            whisper_model=_model_ref(
                _get(e, "WHISPER_MODEL", "models/whisper/faster-whisper-large-v3-turbo")
            ),
            whisper_device=_get(e, "WHISPER_DEVICE", "auto").lower(),
            whisper_compute_type=_get(e, "WHISPER_COMPUTE_TYPE", "auto"),
            # STT_LANGUAGE is the older name of this setting.
            default_language=_get(e, "DEFAULT_LANGUAGE", _get(e, "STT_LANGUAGE", "hi")).lower(),
            llm_backend=_get(e, "LLM_BACKEND", "ollama").lower(),
            # CropLedger's own Ollama from docker-compose.yml (port 11436).
            llm_base_url=_ipv4_localhost(
                _get(e, "LLM_BASE_URL", "http://127.0.0.1:11436").rstrip("/")
            ),
            # Text-only variant made by ollama-init (no vision encoder in VRAM).
            llm_model=_get(e, "LLM_MODEL", "qwen3.5:4b-text"),
            llm_api_key=_get(e, "LLM_API_KEY", ""),
            llm_temperature=_float(e, "LLM_TEMPERATURE", 0.3),
            num_ctx=_int(e, "NUM_CTX", 4096),
            keep_alive=_get(e, "OLLAMA_KEEP_ALIVE", "30m"),
            request_timeout_s=_float(e, "REQUEST_TIMEOUT_S", 120.0),
            tts_backend=_get(e, "TTS_BACKEND", "piper").lower(),
            piper_voice=_path(e, "PIPER_VOICE", "models/piper/hi_IN-priyamvada-medium.onnx"),
            piper_voice_en=_path(e, "PIPER_VOICE_EN", "models/piper/en_US-amy-medium.onnx"),
            voice_gender=_get(e, "VOICE_GENDER", "female").lower(),
            speech_rate=_float(e, "SPEECH_RATE", 1.0),
            tts_device=_get(e, "TTS_DEVICE", "auto").lower(),
            tts_gpu_mem_mb=_int(e, "TTS_GPU_MEM_MB", 768),
            data_source=_get(e, "DATA_SOURCE", "demo").lower(),
            rpc_url=_get(e, "RPC_URL", ""),
            contract_address=_get(e, "CONTRACT_ADDRESS", ""),
            farm_profile=_path(e, "FARM_PROFILE", "config/farm_profile.json"),
            data_refresh_s=_int(e, "DATA_REFRESH_S", 60),
            stale_after_hours=_float(e, "STALE_AFTER_HOURS", 72.0),
            max_history_turns=_int(e, "MAX_HISTORY_TURNS", 3),
            max_audio_bytes=_int(e, "MAX_AUDIO_BYTES", 5_000_000),
            web_search=_get(e, "WEB_SEARCH", "duckduckgo").lower(),
            search_region=_get(e, "SEARCH_REGION", "in-en"),
            search_max_results=_int(e, "SEARCH_MAX_RESULTS", 4),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        """Raise :class:`ConfigError` for impossible combinations."""
        if self.stt_backend not in {"whisper"}:
            raise ConfigError(f"Unsupported STT_BACKEND {self.stt_backend!r} (use: whisper)")
        if self.llm_backend not in {"ollama", "openai"}:
            raise ConfigError(
                f"Unsupported LLM_BACKEND {self.llm_backend!r} (use: ollama or openai)"
            )
        if self.tts_backend not in {"piper"}:
            raise ConfigError(f"Unsupported TTS_BACKEND {self.tts_backend!r} (use: piper)")
        if self.data_source not in {"demo", "chain"}:
            raise ConfigError(f"DATA_SOURCE must be demo or chain, got {self.data_source!r}")
        if self.data_source == "chain" and not (self.rpc_url and self.contract_address):
            raise ConfigError("DATA_SOURCE=chain needs RPC_URL and CONTRACT_ADDRESS")
        if self.default_language not in {"hi", "en"}:
            raise ConfigError("DEFAULT_LANGUAGE must be hi or en")
        if self.whisper_device not in {"auto", "cuda", "cpu"}:
            raise ConfigError("WHISPER_DEVICE must be auto, cuda or cpu")
        if self.tts_device not in {"auto", "cuda", "cpu"}:
            raise ConfigError("TTS_DEVICE must be auto, cuda or cpu")
        if not 128 <= self.tts_gpu_mem_mb <= 4096:
            raise ConfigError("TTS_GPU_MEM_MB must be between 128 and 4096")
        if self.voice_gender not in {"female", "male"}:
            raise ConfigError("VOICE_GENDER must be female or male (match the Piper voice)")
        if not 0.5 <= self.speech_rate <= 2.0:
            raise ConfigError("SPEECH_RATE must be between 0.5 and 2.0")
        if self.num_ctx < 1024:
            raise ConfigError("NUM_CTX must be at least 1024")
        if self.web_search not in {"duckduckgo", "off"}:
            raise ConfigError("WEB_SEARCH must be duckduckgo or off")
        if not 1 <= self.search_max_results <= 10:
            raise ConfigError("SEARCH_MAX_RESULTS must be between 1 and 10")
        if self.data_refresh_s < 5:
            raise ConfigError("DATA_REFRESH_S must be at least 5 seconds")
