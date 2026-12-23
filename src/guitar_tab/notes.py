"""Audio -> a clean, single-note line, using Spotify's Basic Pitch."""

import contextlib
import io
import logging
import warnings
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Note:
    start: float  # seconds
    end: float
    pitch: int  # MIDI number, 40 = low E
    strength: float = 1.0  # 0..1, how sure/loud Basic Pitch says it is


@dataclass(frozen=True)
class DetectSettings:
    onset_threshold: float = 0.6
    frame_threshold: float = 0.3
    min_note_ms: float = 60.0
    # Notes starting closer together than this are one pluck: keep the strongest.
    same_pluck: float = 0.07
    # Same pitch again within this time is one pluck split in two, not a repeat
    # (sixteenths at 160 bpm are 94 ms apart).
    split_pluck: float = 0.09
    # A note starting under a ringing note is a ghost if it is this much weaker.
    ghost_ratio: float = 0.7


@lru_cache(maxsize=1)
def _model():
    logging.getLogger().setLevel(logging.ERROR)  # hides "TF not installed" notices
    warnings.filterwarnings("ignore", message=".*pkg_resources.*")
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import Model
    import onnxruntime

    path = build_icassp_2022_model_path(FilenameSuffix.onnx)
    model = Model(path)
    # By default ONNX busy-waits on every core, which would peg the CPU in live mode.
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model.model = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return model


def detect_raw(wav: Path, settings: DetectSettings = DetectSettings()) -> list[Note]:
    """Every note Basic Pitch hears, ghosts included."""
    model = _model()
    from basic_pitch.inference import predict

    with contextlib.redirect_stdout(io.StringIO()):  # predict() prints progress
        _, _, events = predict(
            wav, model,
            onset_threshold=settings.onset_threshold,
            frame_threshold=settings.frame_threshold,
            minimum_note_length=settings.min_note_ms,
            minimum_frequency=80.0,    # just under low E
            maximum_frequency=1400.0,  # just over fret 24 on high E
        )
    return sorted((Note(float(s), float(e), int(p), float(a)) for s, e, p, a, _ in events),
                  key=lambda n: (n.start, n.pitch))


def clean(notes: list[Note], settings: DetectSettings = DetectSettings()) -> list[Note]:
    """Reduce overlapping detections to one note at a time."""
    kept: list[Note] = []
    for note in sorted(notes, key=lambda n: (n.start, -n.strength)):
        if kept:
            last = kept[-1]
            if note.start - last.start < settings.same_pluck:
                if note.strength > last.strength:
                    kept[-1] = note
                continue
            if note.pitch == last.pitch and note.start - last.start < settings.split_pluck:
                kept[-1] = replace(last, end=max(last.end, note.end), strength=max(last.strength, note.strength))
                continue
            under_ringing_note = note.start < last.end
            if under_ringing_note and note.strength < settings.ghost_ratio * last.strength:
                continue
        kept.append(note)
    return [replace(n, end=min(n.end, following.start)) for n, following in zip(kept, kept[1:])] + kept[-1:]
