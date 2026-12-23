"""Pull mono audio out of any file ffmpeg can read."""

import subprocess
from pathlib import Path

SAMPLE_RATE = 22050  # what Basic Pitch works at internally


class AudioError(RuntimeError):
    pass


def extract_audio(source: Path, dest: Path) -> None:
    """Write the first audio track of `source` to `dest` as a mono WAV."""
    if not source.is_file():
        raise AudioError(f"no such file: {source}")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source.resolve()),
               "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), str(dest)]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:
        raise AudioError("ffmpeg is not installed") from None
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines() or ["unknown error"]
        raise AudioError(f"ffmpeg could not read audio from {source}: {lines[-1]}")
