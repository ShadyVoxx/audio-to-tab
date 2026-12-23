import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from test_tab import pluck

from guitar_tab.fingering import STANDARD_TUNING, assign, positions
from guitar_tab.live import LiveTranscriber
from guitar_tab.notes import Note

PITCHES = [45, 48, 50, 52, 55, 57]


def riff():
    return np.concatenate([np.zeros(4000)] + [pluck(p, 0.5) for p in PITCHES] + [np.zeros(11025)]) * 0.5


def play(live, samples, block=1323):
    for i in range(0, len(samples), block):
        live.feed(samples[i:i + block].astype(np.float32))
        live.step()


def test_live_hears_each_note_once_and_quickly():
    live = LiveTranscriber()
    play(live, riff()[:4000 + int(0.4 * 22050)])  # 0.4 s into the first note
    assert [n.pitch for n in live.snapshot()[0]] == PITCHES[:1]
    live.clear()
    play(live, riff())
    notes, places, _ = live.snapshot()
    assert [n.pitch for n in notes] == PITCHES
    assert [STANDARD_TUNING[p.string] + p.fret for p in places] == PITCHES


def test_live_ignores_silence_and_hiss():
    live = LiveTranscriber()
    play(live, np.zeros(66150))
    assert live.snapshot()[0] == []
    live = LiveTranscriber()
    play(live, np.random.default_rng(0).normal(0, 0.001, 66150))  # -60 dB
    assert live.snapshot()[0] == []


def test_pinned_places_are_kept():
    notes = [Note(i, i + 1, p) for i, p in enumerate(PITCHES)]
    far = positions(PITCHES[0])[0], positions(PITCHES[1])[-1]
    assert tuple(assign(notes, pinned=far)[:2]) == far


def test_window(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from guitar_tab.window import LiveWindow, Microphone

    app = QApplication.instance() or QApplication([])
    window = LiveWindow(devices=False)
    window.show()
    window.hear(np.zeros(100, dtype=np.float32))
    window.last_sound -= 5
    assert "muted" in window.status_text()

    samples = riff().astype(np.float32)
    for i in range(0, len(samples), 1323):
        window.hear(samples[i:i + 1323])
        window.transcriber.step()
    app.processEvents()
    assert len(window.transcriber.snapshot()[0]) == len(PITCHES)
    window.toggle_pause()
    before = window.transcriber.now
    window.hear(samples[:1000])
    assert window.transcriber.now == before
    window.clear()
    assert window.transcriber.snapshot()[0] == []
    window.close()
    assert not window._worker.is_alive()

    got = []
    microphone, data = Microphone(got.append), samples[:10].tobytes()
    microphone.receive(data[:7])  # audio can arrive split mid-sample
    microphone.receive(data[7:])
    assert np.array_equal(np.concatenate(got), samples[:10])
