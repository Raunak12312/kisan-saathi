"""Download the speech models into ./models (run once; about 1.8 GB in total).

    python scripts/download_models.py                  # large-v3-turbo + female voices
    python scripts/download_models.py --whisper small  # lighter Whisper model
    python scripts/download_models.py --voice pratham --english-voice ryan   # male voices
    python scripts/download_models.py --english-voice none                   # Hindi only

Files come from Hugging Face. Set HF_ENDPOINT to use a mirror. Downloads
resume where they stopped and are retried, because large files over a home
connection often break part way.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

WHISPER = {
    "large-v3-turbo": (
        "dropbox-dash/faster-whisper-large-v3-turbo",
        ["config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json",
         "model.bin"],
    ),
    "small": (
        "Systran/faster-whisper-small",
        ["config.json", "tokenizer.json", "vocabulary.txt", "model.bin"],
    ),
}  # fmt: skip
VOICES = ("priyamvada", "pratham", "rohan")
#: English voices (US accent; Piper has no Indian-English voice). amy and lessac
#: are female, ryan is male. Use the same gender as the Hindi voice.
ENGLISH_VOICES = ("amy", "lessac", "ryan", "none")


def download(url: str, dest: Path, *, attempts: int = 10) -> None:
    """Download *url* to *dest*, resuming partial files and retrying on errors."""
    part = dest.with_name(dest.name + ".part")
    if dest.exists() and dest.stat().st_size > 0 and not part.exists():
        print(f"  [ok]   {dest.relative_to(ROOT)} already present")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        done = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            with httpx.stream(
                "GET", url, headers=headers, follow_redirects=True, timeout=60
            ) as response:
                if response.status_code == 416:  # already complete
                    break
                response.raise_for_status()
                mode = "ab" if response.status_code == 206 else "wb"
                total = int(response.headers.get("content-length", 0)) + (
                    done if mode == "ab" else 0
                )
                with part.open(mode) as fh:
                    for chunk in response.iter_bytes(1 << 20):
                        fh.write(chunk)
                        if total:
                            pct = 100 * part.stat().st_size / total
                            print(f"\r  [get]  {dest.name}: {pct:5.1f}%", end="", flush=True)
            print()
            break
        except (httpx.HTTPError, OSError) as exc:
            print(f"\n  [retry {attempt}/{attempts}] {dest.name}: {exc}")
            time.sleep(min(30, 2 * attempt))
    else:
        sys.exit(
            f"Could not download {url}.\n"
            "If huggingface.co does not open at all, your network's DNS may be blocking it:\n"
            "switch DNS to 1.1.1.1 or 8.8.8.8, or set HF_ENDPOINT to a mirror."
        )
    part.replace(dest)
    print(f"  [ok]   {dest.relative_to(ROOT)}")


def main() -> None:
    """Parse arguments and download the chosen Whisper model and Piper voice."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--whisper", choices=sorted(WHISPER), default="large-v3-turbo")
    parser.add_argument("--voice", choices=VOICES, default="priyamvada")
    parser.add_argument("--english-voice", choices=ENGLISH_VOICES, default="amy")
    args = parser.parse_args()

    repo, files = WHISPER[args.whisper]
    print(f"Whisper {args.whisper} ({repo})")
    for name in files:
        download(
            f"{HF}/{repo}/resolve/main/{name}",
            MODELS / "whisper" / f"faster-whisper-{args.whisper}" / name,
        )

    voice = f"hi_IN-{args.voice}-medium"
    print(f"Piper voice {voice}")
    base = f"{HF}/rhasspy/piper-voices/resolve/main/hi/hi_IN/{args.voice}/medium"
    for suffix in (".onnx.json", ".onnx"):
        download(f"{base}/{voice}{suffix}", MODELS / "piper" / f"{voice}{suffix}")

    if args.english_voice != "none":
        voice = f"en_US-{args.english_voice}-medium"
        print(f"Piper voice {voice}")
        base = f"{HF}/rhasspy/piper-voices/resolve/main/en/en_US/{args.english_voice}/medium"
        for suffix in (".onnx.json", ".onnx"):
            download(f"{base}/{voice}{suffix}", MODELS / "piper" / f"{voice}{suffix}")
    print("Done.")


if __name__ == "__main__":
    main()
