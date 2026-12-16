"""Text to speech with Piper (fast, offline), on the GPU when available.

Piper voices are small ONNX models run by ONNX Runtime. On the GPU each voice
gets its own CUDA session with a hard memory cap (``TTS_GPU_MEM_MB``), so the
voices can never push the 6 GB card over its limit next to Whisper and the
language model. Without a usable GPU the voice falls back to the CPU.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import wave
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)


class TextToSpeech(Protocol):
    """Anything that can turn text into WAV audio (one voice, one language)."""

    def synthesize(self, text: str, *, rate: float = 1.0) -> bytes:
        """Return a complete WAV file. ``rate > 1`` speaks more slowly."""
        ...


def cuda_session_options(gpu_mem_mb: int) -> dict[str, str]:
    """ONNX Runtime CUDA settings that keep a voice's GPU memory small and fixed.

    * ``gpu_mem_limit``: hard cap for this session's memory pool.
    * ``arena_extend_strategy=kSameAsRequested``: grow the pool only by what is
      needed, instead of doubling it.
    * ``cudnn_conv_algo_search=HEURISTIC``: pick convolution algorithms without
      trying them all (the exhaustive search can allocate large workspaces).
    * ``cudnn_conv_use_max_workspace=0``: give cuDNN a small scratch space
      instead of as much as it would like.
    """
    return {
        "device_id": "0",
        "gpu_mem_limit": str(gpu_mem_mb * 1024 * 1024),
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
        "cudnn_conv_use_max_workspace": "0",
        "do_copy_in_default_stream": "1",
    }


def cuda_available_for_onnx() -> bool:
    """True if the GPU build of ONNX Runtime (``onnxruntime-gpu``) is installed."""
    try:
        import onnxruntime

        return "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:
        return False


class PiperTTS:
    """A Piper voice model (``.onnx`` plus its ``.onnx.json`` config)."""

    def __init__(
        self,
        voice_path: Path,
        *,
        base_rate: float = 1.0,
        device: str = "auto",
        gpu_mem_mb: int = 768,
    ) -> None:
        """Load the voice at *voice_path*.

        *device* is ``auto`` (GPU if available), ``cuda`` or ``cpu``;
        *gpu_mem_mb* caps this voice's GPU memory pool; *base_rate* scales
        every utterance's length.
        """
        if not voice_path.is_file():
            raise FileNotFoundError(
                f"Piper voice not found: {voice_path}. Run scripts/download_models.py"
            )
        from piper_tts import PiperVoice, SynthesisConfig

        cpu_voice = PiperVoice.load(voice_path)
        voice = cpu_voice
        self.device = "cpu"
        if device in {"auto", "cuda"} and cuda_available_for_onnx():
            voice = self._on_gpu(cpu_voice, voice_path, gpu_mem_mb)
        elif device == "cuda":
            log.warning("TTS_DEVICE=cuda but onnxruntime-gpu is not installed; using the CPU")
        self._voice = voice
        # Kept as a safety net: if the GPU ever fails on a sentence (for example
        # an unusually long one hitting the memory cap), that sentence is spoken
        # on the CPU instead of failing.
        self._cpu_voice = cpu_voice
        if self.device == "cuda":
            self._release_memory_after_each_run()
        self._config_cls = SynthesisConfig
        self._base_rate = base_rate
        log.info("Piper voice %s on %s", voice_path.name, self.device)

    def _on_gpu(self, voice, voice_path: Path, gpu_mem_mb: int):  # type: ignore[no-untyped-def]
        import onnxruntime

        onnxruntime.preload_dlls()  # CUDA/cuDNN from the nvidia-* pip packages
        options = onnxruntime.SessionOptions()
        options.enable_mem_pattern = False  # no extra pre-planned buffers
        options.log_severity_level = 3  # errors only (hides harmless "Memcpy nodes added")
        session = onnxruntime.InferenceSession(
            str(voice_path),
            sess_options=options,
            providers=[
                ("CUDAExecutionProvider", cuda_session_options(gpu_mem_mb)),
                "CPUExecutionProvider",
            ],
        )
        if session.get_providers()[0] != "CUDAExecutionProvider":
            log.warning("CUDA could not be used for %s; using the CPU", voice_path.name)
            return voice
        self.device = "cuda"
        return dataclasses.replace(voice, session=session)

    def _release_memory_after_each_run(self) -> None:
        """Give the voice's GPU memory back after every sentence.

        Piper calls ``session.run`` once per sentence. With arena shrinkage an
        idle voice holds almost no GPU memory, so the language model keeps its
        room; the cost is a few milliseconds per sentence.
        """
        import onnxruntime

        options = onnxruntime.RunOptions()
        options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        session = self._voice.session
        run = session.run

        def run_and_release(output_names, input_feed, run_options=None):  # type: ignore[no-untyped-def]
            return run(output_names, input_feed, run_options or options)

        session.run = run_and_release

    def synthesize(self, text: str, *, rate: float = 1.0) -> bytes:
        """Speak *text*; *rate* multiplies the phoneme length (1.3 = slower)."""
        config = self._config_cls(length_scale=self._base_rate * rate)
        try:
            return self._render(self._voice, text, config)
        except Exception as exc:
            if self._voice is self._cpu_voice:
                raise
            log.warning("GPU speech failed (%s); speaking this text on the CPU", exc)
            return self._render(self._cpu_voice, text, config)

    @staticmethod
    def _render(voice, text: str, config) -> bytes:  # type: ignore[no-untyped-def]
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            voice.synthesize_wav(text, wav, syn_config=config)
        return buffer.getvalue()
