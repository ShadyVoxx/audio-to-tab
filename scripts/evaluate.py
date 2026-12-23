"""Score the pipeline on single-note passages cut from GuitarSet solos.

Players 00-02 are for tuning ("dev"), 03-05 are held out ("test").
    uv run python scripts/evaluate.py [dev|test]
    uv run python scripts/evaluate.py [dev|test] live   # as if played into the mic
"""

import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import mir_eval
import numpy as np

from guitar_tab.audio import SAMPLE_RATE, extract_audio
from guitar_tab.fingering import STANDARD_TUNING, Position, assign, positions
from guitar_tab.live import LiveSettings, LiveTranscriber
from guitar_tab.notes import Note, clean, detect_raw

DATA = Path(__file__).parent.parent / "data" / "guitarset"
PLAYERS = {"dev": ("00", "01", "02"), "test": ("03", "04", "05")}
MIN_NOTES = 10


def load(jams: Path) -> list[tuple[Note, int]]:
    """(note, string) for every labelled note, in time order."""
    labels = [a for a in json.loads(jams.read_text())["annotations"] if a["namespace"] == "note_midi"]
    notes = [(Note(d["time"], d["time"] + d["duration"], round(d["value"])), int(a["annotation_metadata"]["data_source"]))
             for a in labels for d in a["data"]]
    return sorted(notes, key=lambda pair: pair[0].start)


def longest_single_note_run(notes: list[tuple[Note, int]]) -> list[tuple[Note, int]]:
    """Longest stretch where notes don't start together or ring over each other much."""
    best, run = [], []
    for pair in notes:
        note = pair[0]
        if run:
            last = run[-1][0]
            overlap = max((n.end for n, _ in run), default=0) - note.start
            if note.start - last.start < 0.06 or overlap > 0.1:
                run = []
        run.append(pair)
        if len(run) > len(best):
            best = run[:]
    return best


def cut(jams: Path):
    everything = load(jams)
    run = longest_single_note_run(everything)
    if len(run) < MIN_NOTES:
        return None
    # Keep clear of the neighbouring notes that broke the run.
    first, last = run[0][0], run[-1][0]
    before = max((n.end for n, _ in everything if n.start < first.start), default=0)
    after = min((n.start for n, _ in everything if n.start > last.start), default=last.end + 0.3)
    begin = max(first.start - 0.3, min(before, first.start - 0.03), 0)
    return run, begin, min(last.end + 0.3, max(after - 0.02, last.start + 0.1))


def stream(samples: np.ndarray, settings: LiveSettings = LiveSettings(), block: float = 0.1):
    """Feed samples in small blocks, as the live window does."""
    live, size = LiveTranscriber(settings), int(block * SAMPLE_RATE)
    for i in range(0, len(samples) + SAMPLE_RATE // 2, size):
        piece = samples[i:i + size]
        live.feed(np.pad(piece, (0, size - len(piece))))
        live.step()
    return live.snapshot()[:2]


def score(jams: Path, live: bool = False):
    passage = cut(jams)
    if passage is None:
        return None
    run, begin, finish = passage
    from scipy.io import wavfile
    with tempfile.TemporaryDirectory() as folder:
        full, part = Path(folder) / "full.wav", Path(folder) / "part.wav"
        extract_audio(DATA / "audio" / f"{jams.stem}_mic.wav", full)
        rate, samples = wavfile.read(full)
        wavfile.write(part, rate, samples[int(begin * rate):int(finish * rate)])
        if live:
            raw = stream(samples[int(begin * rate):int(finish * rate)] / 32768)
        else:
            raw = detect_raw(part)
    return jams.stem, run, begin, raw


def _arrays(notes):
    return (np.array([[n.start, max(n.end, n.start + 0.01)] for n in notes]).reshape(-1, 2),
            np.array([440 * 2 ** ((n.pitch - 69) / 12) for n in notes]))


def tally(result) -> dict:
    name, run, begin, raw = result
    truth = [Note(n.start - begin, n.end - begin, n.pitch) for n, _ in run]
    where = [Position(s, n.pitch - STANDARD_TUNING[s]) for n, s in run]
    live = isinstance(raw, tuple)
    found = raw[0] if live else [n for n in clean(raw) if positions(n.pitch)]
    matches = mir_eval.transcription.match_notes(*_arrays(truth), *_arrays(found), offset_ratio=None) if found else []
    guessed, ideal = raw[1] if live else assign(found), assign(truth)
    return {"name": name, "truth": len(truth), "found": len(found), "matched": len(matches),
            "place_ok": sum(where[i] == guessed[j] for i, j in matches),
            "place_ok_true_notes": sum(a == b for a, b in zip(where, ideal))}


def report(rows: list[dict]) -> None:
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k != "name"}
    recall, precision = total["matched"] / total["truth"], total["matched"] / max(total["found"], 1)
    print(f"{len(rows)} passages, {total['truth']} notes")
    print(f"  notes found (recall)            {recall:.1%}")
    print(f"  found notes that are real       {precision:.1%}")
    print(f"  string/fret, of matched notes   {total['place_ok'] / max(total['matched'], 1):.1%}")
    print(f"  string/fret, given true notes   {total['place_ok_true_notes'] / total['truth']:.1%}")
    print(f"  fully right (note + place)      {total['place_ok'] / total['truth']:.1%}")


def collect(split: str, live: bool = False) -> list:
    files = sorted(p for player in PLAYERS[split] for p in (DATA / "annotation").glob(f"{player}_*_solo.jams"))
    if not files:
        sys.exit(f"no GuitarSet files in {DATA}; see README")
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        return [r for r in pool.map(partial(score, live=live), files) if r]


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    rows = [tally(r) for r in collect(split, live="live" in sys.argv)]
    report(rows)
    print("worst:", ", ".join(f"{r['name']} {r['matched']}/{r['truth']}"
                              for r in sorted(rows, key=lambda r: r["matched"] / r["truth"])[:5]))
