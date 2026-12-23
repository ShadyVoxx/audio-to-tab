"""Streaming transcription: feed it microphone audio, get tab as you play.

Basic Pitch looks at two seconds of audio at a time. We keep the last two
seconds, run the model on them many times a second, and accept a note once it is
`settle` seconds old, when the model has heard enough of it to be sure.
"""

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE
from .fingering import MAX_FRET, Position, assign, positions
from .notes import DetectSettings, Note, _model, clean

WINDOW = 43844  # samples Basic Pitch expects
FRAME = 256 / SAMPLE_RATE  # seconds per model output frame
LEVEL_BLOCK = 1102  # samples per background level reading (50 ms)
ROOM_READINGS = 300  # 15 seconds of them
CONTEXT = 24  # notes the fingering looks back over
REVISABLE = 4  # latest notes whose string may still change


@dataclass(frozen=True)
class LiveSettings:
    settle: float = 0.18  # seconds before a note is shown
    late: float = 0.25  # extra seconds in which a missed note can still turn up
    # A note must stand out from the room: the gate sits `above_room` dB over the
    # background level, but always between these two.
    gate_db: float = -65.0
    gate_max_db: float = -40.0  # so loud, non-stop playing can't gate itself out
    above_room: float = 6.0


def level_db(samples: np.ndarray) -> float:
    if not len(samples):
        return -120.0
    return float(20 * np.log10(max(np.sqrt(np.mean(np.square(samples, dtype=np.float64))), 1e-6)))


def detect_window(window: np.ndarray, settings: DetectSettings) -> list[Note]:
    """Notes in exactly WINDOW samples; times are relative to its start."""
    model = _model()
    from basic_pitch.note_creation import output_to_notes_polyphonic

    output = model.predict(window.astype(np.float32).reshape(1, WINDOW, 1))
    events = output_to_notes_polyphonic(
        output["note"][0].copy(), output["onset"][0].copy(),
        onset_thresh=settings.onset_threshold, frame_thresh=settings.frame_threshold,
        min_note_len=round(settings.min_note_ms / 1000 / FRAME), infer_onsets=True,
        max_freq=1400.0, min_freq=80.0)
    return sorted((Note(float(s * FRAME), float(e * FRAME), int(p), float(a)) for s, e, p, a in events),
                  key=lambda n: (n.start, n.pitch))


class LiveTranscriber:
    """feed() from the audio thread, step() from a worker, snapshot() from the UI."""

    def __init__(self, live: LiveSettings = LiveSettings(), detect: DetectSettings = DetectSettings(),
                 max_fret: int = MAX_FRET):
        self.live, self.detect, self.max_fret = live, detect, max_fret
        self._lock = threading.Lock()
        self._generation = 0
        self._levels: deque[float] = deque(maxlen=ROOM_READINGS)  # kept by clear(): same room
        self._reset()

    def _reset(self) -> None:
        self._audio = np.zeros(WINDOW, dtype=np.float32)
        self._heard = 0  # samples received so far
        self._stepped = 0  # value of _heard at the last step
        self._horizon = 0.0  # too late to add notes starting before this
        self._unread = np.zeros(0, dtype=np.float32)
        self._notes: list[Note] = []
        self._places: list[Position] = []

    def clear(self) -> None:
        with self._lock:
            self._generation += 1  # makes a step() already running drop its result
            self._reset()

    def feed(self, samples: np.ndarray) -> None:
        with self._lock:
            self._heard += len(samples)
            tail = samples[-WINDOW:]
            if len(tail):
                self._audio = np.concatenate([self._audio[len(tail):], tail])
            unread = np.concatenate([self._unread, samples])
            whole = len(unread) - len(unread) % LEVEL_BLOCK
            self._levels.extend(level_db(block) for block in unread[:whole].reshape(-1, LEVEL_BLOCK))
            self._unread = unread[whole:]

    @property
    def gate(self) -> float:
        """Level in dB a note has to reach right now."""
        if len(self._levels) < 20:  # under a second: too early to know the room
            return max(self.live.gate_db, -55.0)
        room = float(np.percentile(list(self._levels), 10))
        return min(max(room + self.live.above_room, self.live.gate_db), max(self.live.gate_max_db, self.live.gate_db))

    @property
    def now(self) -> float:
        return self._heard / SAMPLE_RATE

    def snapshot(self) -> tuple[list[Note], list[Position], float]:
        with self._lock:
            return self._notes[:], self._places[:], self.now

    def step(self) -> bool:
        """Look for new notes. True if there were any."""
        with self._lock:
            if self._heard == self._stepped:
                return False
            audio, heard, generation = self._audio, self._heard, self._generation
            horizon, notes, places = self._horizon, self._notes[:], self._places[:]
            self._stepped = heard
            gate = self.gate

        offset = (heard - WINDOW) / SAMPLE_RATE
        limit = heard / SAMPLE_RATE - self.live.settle
        fresh = []
        if level_db(audio) > gate - 20:  # skip the model in silence
            last = notes[-1:]
            for n in clean(detect_window(audio, self.detect), self.detect):
                note = Note(n.start + offset, n.end + offset, n.pitch, n.strength)
                begin = max(int(n.start * SAMPLE_RATE), 0)
                loud = level_db(audio[begin:begin + SAMPLE_RATE // 12]) > gate
                if horizon < note.start <= limit and loud and positions(note.pitch, self.max_fret):
                    # The same pluck can be placed a few ms later on a second look.
                    if not last or self._is_new(last[-1], note):
                        fresh.append(note)
                        last = [note]
        if fresh:
            notes += fresh
            first = max(0, len(notes) - CONTEXT - len(fresh))
            keep = max(first, len(places) - REVISABLE)
            places[first:] = assign(notes[first:], max_fret=self.max_fret, pinned=places[first:keep])

        with self._lock:
            if generation != self._generation:
                return False
            self._horizon = max(horizon, limit - self.live.late)
            self._notes, self._places = notes, places
        return bool(fresh)

    def _is_new(self, last: Note, note: Note) -> bool:
        gap = note.start - last.start
        return gap >= (self.detect.split_pluck if note.pitch == last.pitch else self.detect.same_pluck)
