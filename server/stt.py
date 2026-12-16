"""Speech to text with faster-whisper (CTranslate2), on the GPU when available."""

from __future__ import annotations

import glob
import io
import logging
import os
import site
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Transcript:
    """What the farmer said."""

    text: str
    language: str
    duration_s: float


class SpeechToText(Protocol):
    """Anything that can transcribe an audio clip."""

    def transcribe(self, audio: bytes, language: str | None = None) -> Transcript:
        """Transcribe encoded audio (webm, ogg, wav, mp3...) spoken in *language*."""
        ...


def register_cuda_dlls() -> None:
    """Make the pip-installed CUDA libraries (cuBLAS, cuDNN) loadable on Windows.

    ``nvidia-cublas-cu12`` and ``nvidia-cudnn-cu12`` put their DLLs under
    ``site-packages/nvidia/*/bin``, which Windows does not search by default.
    On Linux (Docker) the Dockerfile sets ``LD_LIBRARY_PATH`` instead.
    """
    if sys.platform != "win32":
        return
    for sp in site.getsitepackages():
        for directory in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            os.add_dll_directory(directory)
            os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")


def cuda_available() -> bool:
    """True if CTranslate2 can see a CUDA GPU."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # missing drivers raise various errors
        return False


#: Phrases Whisper is known to invent on silence or noise (Hindi and English).
HALLUCINATIONS = frozenset({
    "धन्यवाद", "शुक्रिया", "सब्सक्राइब करें",
    "thank you", "thanks for watching", "thank you for watching", "you", "bye",
})  # fmt: skip


def is_hallucination(text: str) -> bool:
    """True if *text* is only one of the phrases Whisper invents on silence."""
    return text.strip(" ।.!?").lower() in HALLUCINATIONS


class WhisperSTT:
    """faster-whisper model, loaded once and reused for every request."""

    def __init__(
        self,
        model: str,
        *,
        device: str = "auto",
        compute_type: str = "auto",
        language: str = "hi",
        vocabulary_hints: Mapping[str, str] | None = None,
    ) -> None:
        """Load *model* (a local CTranslate2 folder or a Hugging Face model name).

        One multilingual model serves both Hindi and English; *language* is
        the default when a request does not name one. *vocabulary_hints*
        maps a language to Whisper's initial prompt. Listing the farm's crop
        names, nutrients and voice commands noticeably improves recognition
        of short utterances like "धीरे बोलो" (speak slower).
        """
        register_cuda_dlls()
        from faster_whisper import WhisperModel

        if device == "auto":
            device = "cuda" if cuda_available() else "cpu"
        if compute_type == "auto":
            compute_type = "int8_float16" if device == "cuda" else "int8"
        self.device = device
        self.language = language
        self.vocabulary_hints = dict(vocabulary_hints or {})
        log.info("Loading Whisper %s on %s (%s)", model, device, compute_type)
        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio: bytes, language: str | None = None) -> Transcript:
        """Transcribe *audio*; silence and known hallucinations return empty text."""
        language = language or self.language
        segments, info = self._model.transcribe(
            io.BytesIO(audio),
            language=language,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            initial_prompt=self.vocabulary_hints.get(language) or None,
        )
        text = " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6).strip()
        if is_hallucination(text):
            text = ""
        return Transcript(text=text, language=info.language, duration_s=info.duration)
