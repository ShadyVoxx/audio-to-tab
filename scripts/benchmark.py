"""Benchmark: how well does the app work on recordings it has never seen?

    uv run python scripts/download_benchmark.py          # once
    uv run python scripts/benchmark.py                   # about a minute
    uv run python scripts/benchmark.py --full            # every passage
    uv run python scripts/benchmark.py --save-baseline   # remember these scores
    uv run python scripts/benchmark.py --compare         # fail if something got worse

Everything goes through the live engine in 0.1 s blocks, as if from the mic
(--file uses the whole-file path instead). Three parts:

  recordings   other guitars, players, amps and room mics
  conditions   the same GuitarSet passages, made worse in controlled ways
  not guitar   speech, typing, noise: every note reported is a false alarm

Tune on `--split dev` only. The default split, `test`, uses other players.
"""

import argparse
import json
import os
import random
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import librosa
import mir_eval
import numpy as np
import pretty_midi
from evaluate import PLAYERS, _arrays, load
from scipy.signal import butter, fftconvolve, sosfilt

from guitar_tab.audio import SAMPLE_RATE
from guitar_tab.fingering import STANDARD_TUNING, Position, assign, positions
from guitar_tab.live import LiveTranscriber
from guitar_tab.notes import Note, clean, detect_raw

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent.parent
DATA, BASELINE = ROOT / "data", ROOT / "benchmarks" / "baseline.json"
MIN_NOTES, MAX_SECONDS, BLOCK, TOLERANCE = 5, 20.0, 0.1, 0.05
SIGNALS = {"directinput": "direct", "micamp": "amp mic", "ego": "head mic", "exo": "room mic"}
ENERGY_LAG = 0.015  # energy peaks this long after a pluck; measured on GuitarSet, whose labels are in sync
TECHS = {"dev": {"P1": ("scales", "singlenotes", "techniques")},
         "test": {"P2": ("scales", "singlenotes", "techniques"), "P3": ("music",)}}


@dataclass(frozen=True)
class Passage:
    group: str
    audio: Path
    notes: tuple[tuple[Note, int], ...]  # (note, string)
    begin: float  # seconds into the audio
    end: float
    midi: Path | None = None  # set if the audio has to be lined up with its labels
    condition: str = "clean"


# --- finding passages ----------------------------------------------------------
def single_note_passages(notes: list[tuple[Note, int]]) -> list[tuple[list[tuple[Note, int]], float, float]]:
    """Every stretch without chords or long overlaps, as (notes, begin, end)."""
    runs, run, ring = [], [], 0.0
    for i, pair in enumerate(notes):
        note = pair[0]
        together = i > 0 and note.start - notes[i - 1][0].start < 0.06
        if together and run:
            run.pop()  # the previous note turns out to be part of a chord
        if together or ring - note.start > 0.1 or (run and note.start - run[0][0].start > MAX_SECONDS):
            runs.append(run)
            run = []
        if not together and ring - note.start <= 0.1:
            run.append(pair)
        ring = max(ring, note.end)
    runs.append(run)

    result = []
    for run in runs:
        if len(run) < MIN_NOTES:
            continue
        first, last = run[0][0], run[-1][0]
        before = max((n.end for n, _ in notes if n.start < first.start), default=0.0)
        after = min((n.start for n, _ in notes if n.start > last.start), default=last.end + 0.3)
        begin = max(first.start - 0.3, min(before, first.start - 0.03), 0.0)
        result.append((run, begin, min(last.end + 0.3, max(after - 0.02, last.start + 0.1))))
    return result


def load_midi(path: Path) -> list[tuple[Note, int]]:
    """Guitar-TECHS: one MIDI track per string, named after it."""
    strings = {name: i for i, name in enumerate("EADGBe")}
    notes = [(Note(n.start, n.end, n.pitch), strings[track.name])
             for track in pretty_midi.PrettyMIDI(str(path)).instruments for n in track.notes]
    return sorted(notes, key=lambda pair: pair[0].start)


def measure_offset(passage: Passage, starts: np.ndarray) -> float:
    """How far the audio is from its labels around this passage.

    The room and head mics were a separate device whose clock drifts, so one
    number per file is not enough. Uses signal energy, not our own detector.
    """
    begin = max(passage.begin - 20, 0.0)
    samples, _ = librosa.load(passage.audio, sr=SAMPLE_RATE, offset=begin, duration=passage.end + 20 - begin)
    energy = librosa.onset.onset_strength(y=samples, sr=SAMPLE_RATE, hop_length=128)
    times = librosa.times_like(energy, sr=SAMPLE_RATE, hop_length=128) + begin
    starts = starts[(starts > times[0] + 0.15) & (starts < times[-1] - 0.15)]
    lags = np.arange(-0.1, 0.1, 0.005)
    best = lags[int(np.argmax([np.interp(starts + lag, times, energy).mean() for lag in lags]))]
    return round(float(best) - ENERGY_LAG, 3)


def recordings(split: str) -> list[Passage]:
    found = []

    def add(group, audio, notes, midi=None):
        found.extend(Passage(group, audio, tuple(run), begin, end, midi)
                     for run, begin, end in single_note_passages(notes))

    for player in PLAYERS[split]:
        for jams in sorted((DATA / "guitarset/annotation").glob(f"{player}_*_solo.jams")):
            add("GuitarSet acoustic, mic", DATA / "guitarset/audio" / f"{jams.stem}_mic.wav", load(jams))
    if split == "test":
        for jams in sorted((DATA / "egset12").glob("*.jams")):
            add("EGSet12 electric, amp mic", jams.with_suffix(".wav"), load(jams))

    for player, kinds in TECHS[split].items():
        for kind in kinds:
            folder = DATA / "guitar-techs" / f"{player}_{kind}" / f"{player}_{kind}"
            for midi in sorted((folder / "midi").glob("*.mid")):
                notes, name = load_midi(midi), midi.stem.removeprefix("midi_")
                for signal in SIGNALS:
                    for audio in folder.glob(f"*/{signal}/{signal}_{name}.*"):
                        add(f"TECHS {kind}, {SIGNALS[signal]}", audio, notes, midi)
    return found


# --- making recordings worse ----------------------------------------------------
def _noise(count: int, rng) -> np.ndarray:
    """Pink-ish noise, closer to a real room than white noise."""
    spectrum = np.fft.rfft(rng.normal(size=count))
    spectrum /= np.sqrt(np.maximum(np.fft.rfftfreq(count, 1 / SAMPLE_RATE), 20))
    noise = np.fft.irfft(spectrum, count)
    return noise / np.sqrt(np.mean(noise ** 2))


def _rms(x):
    return np.sqrt(np.mean(x ** 2)) + 1e-9


def _room(x, rng, seconds=0.5):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    echo = rng.normal(size=len(t)) * 10 ** (-3 * t / seconds)
    wet = fftconvolve(x, echo / np.sqrt(np.sum(echo ** 2)))[:len(x)]
    return x + 0.7 * wet


def _small_mic(x):
    return sosfilt(butter(2, [200, 7000], "bandpass", fs=SAMPLE_RATE, output="sos"), x)


CONDITIONS = {
    "clean": lambda x, rng: x,
    "noise, 20 dB SNR": lambda x, rng: x + _noise(len(x), rng) * _rms(x) / 10,
    "noise, 10 dB SNR": lambda x, rng: x + _noise(len(x), rng) * _rms(x) / 10 ** 0.5,
    "echoey room": _room,
    "small laptop mic": lambda x, rng: _small_mic(x),
    "very quiet (-25 dB)": lambda x, rng: x * 10 ** (-25 / 20),
    "clipping": lambda x, rng: np.clip(x * 0.5 / _rms(x), -1, 1),
    "laptop across the room": lambda x, rng: 0.3 * (lambda y: y + _noise(len(y), rng) * _rms(y) / 10 ** 0.75)(
        _small_mic(_room(x, rng))),
}


# --- running and scoring ----------------------------------------------------------
def transcribe(samples: np.ndarray, live: bool) -> tuple[list[Note], list[Position], list[float]]:
    """Notes, places, and when each note first appeared on screen."""
    if not live:
        import tempfile

        from scipy.io import wavfile
        with tempfile.TemporaryDirectory() as folder:
            wavfile.write(Path(folder) / "a.wav", SAMPLE_RATE, samples.astype(np.float32))
            notes = [n for n in clean(detect_raw(Path(folder) / "a.wav")) if positions(n.pitch)]
        return notes, assign(notes), [n.start for n in notes]
    engine, size, shown = LiveTranscriber(), int(BLOCK * SAMPLE_RATE), []
    for i in range(0, len(samples) + SAMPLE_RATE // 2, size):
        piece = samples[i:i + size]
        engine.feed(np.pad(piece, (0, size - len(piece))).astype(np.float32))
        engine.step()
        count = len(engine.snapshot()[0])
        shown += [engine.now] * (count - len(shown))
    notes, places, _ = engine.snapshot()
    return notes, places, shown


def _match(truth, found, tolerance):
    if not truth or not found:
        return []
    return mir_eval.transcription.match_notes(*_arrays(truth), *_arrays(found), onset_tolerance=tolerance,
                                              offset_ratio=None)


def run_passage(job: tuple[Passage, bool]) -> dict:
    passage, live = job
    offset = 0.0
    if passage.midi:
        offset = measure_offset(passage, np.array([n.start for n, _ in load_midi(passage.midi)]))
    begin = max(passage.begin + offset, 0.0)
    samples, _ = librosa.load(passage.audio, sr=SAMPLE_RATE, offset=begin, duration=passage.end - passage.begin)
    rng = np.random.default_rng(int(passage.begin * 1000))
    samples = CONDITIONS[passage.condition](samples, rng)
    shift = offset - begin
    truth = [Note(n.start + shift, n.end + shift, n.pitch) for n, _ in passage.notes]
    where = [Position(s, n.pitch - STANDARD_TUNING[s]) for n, s in passage.notes]
    found, places, shown = transcribe(samples, live)
    matches = _match(truth, found, TOLERANCE)
    loose = _match(truth, found, 0.15)
    return {"truth": len(truth), "found": len(found), "matched": len(matches), "loose": len(loose),
            "errors": [found[j].start - truth[i].start for i, j in loose],
            "place": sum(where[i] == places[j] for i, j in matches),
            "delays": [shown[j] - truth[i].start for i, j in matches]}


def run_other_sound(job: tuple[Path, bool]) -> tuple[str, int, float]:
    path, live = job
    samples, _ = librosa.load(path, sr=SAMPLE_RATE, duration=20)
    return path.name.split("-")[0], len(transcribe(samples, live)[0]), len(samples) / SAMPLE_RATE


def f1(rows, key="matched") -> float:
    return 2 * sum(r[key] for r in rows) / max(sum(r["truth"] + r["found"] for r in rows), 1)


def summarise(rows: list[dict]) -> dict:
    truth, found, matched = (sum(r[k] for r in rows) for k in ("truth", "found", "matched"))
    rng = random.Random(0)
    resampled = sorted(f1(rng.choices(rows, k=len(rows))) for _ in range(1000))
    delays = [d for r in rows for d in r["delays"]]
    return {"notes": truth, "passages": len(rows), "recall": matched / truth, "precision": matched / max(found, 1),
            "f1": f1(rows), "low": resampled[25], "high": resampled[974], "loose": f1(rows, "loose"),
            "place": sum(r["place"] for r in rows) / max(matched, 1),
            "delay": float(np.median(delays)) if delays else 0.0,
            "delay95": float(np.percentile(delays, 95)) if delays else 0.0}


def pick(passages: list[Passage], seconds: float | None) -> list[Passage]:
    """The same random passages every time, up to `seconds` of audio."""
    passages = passages[:]
    random.Random(1).shuffle(passages)
    chosen, total = [], 0.0
    for p in passages:
        if seconds is not None and total >= seconds:
            break
        chosen.append(p)
        total += p.end - p.begin
    return chosen


HEADER = f"{'':32}{'notes':>6}{'found':>8}{'real':>8}{'F1':>8}{'95% range':>13}{'F1 loose':>10}{'string':>8}{'delay':>8}"


def line(name: str, s: dict) -> str:
    return (f"{name:32}{s['notes']:6}{s['recall']:8.0%}{s['precision']:8.0%}{s['f1']:8.0%}"
            f"{s['low']:8.0%}-{s['high']:.0%}{s['loose']:10.0%}{s['place']:8.0%}{s['delay']:7.2f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--seconds", type=float, default=40, help="audio per row (default 40)")
    parser.add_argument("--full", action="store_true", help="use every passage")
    parser.add_argument("--file", action="store_true", help="whole-file path instead of live")
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--compare", action="store_true", help="exit 1 if a row drops more than 3 points")
    args = parser.parse_args()
    seconds, live = None if args.full else args.seconds, not args.file
    setup = {"split": args.split, "seconds": seconds, "live": live}
    if args.compare:
        baseline = json.loads(BASELINE.read_text())
        if baseline["setup"] != setup:
            sys.exit(f"the baseline was made with {baseline['setup']}, not {setup}")

    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        everything = recordings(args.split)
        if not everything:
            sys.exit("no recordings; run scripts/download_benchmark.py first")
        groups: dict[str, list[Passage]] = {}
        for passage in everything:
            groups.setdefault(passage.group, []).append(passage)
        chosen = {name: pick(passages, seconds) for name, passages in groups.items()}
        base = pick(groups["GuitarSet acoustic, mic"], seconds or 300)
        for condition in CONDITIONS:
            chosen[condition] = [Passage(condition, p.audio, p.notes, p.begin, p.end, p.midi, condition) for p in base]
        jobs = [(p, live) for passages in chosen.values() for p in passages]
        results = iter(list(pool.map(run_passage, jobs)))
        rows = {name: [next(results) for _ in passages] for name, passages in chosen.items()}
        sounds = list(pool.map(run_other_sound, [(p, live) for p in sorted((DATA / "not-guitar").glob("*"))]))

    scores = {name: summarise(r) for name, r in rows.items()}
    print(f"{args.split} split, {'live' if live else 'file'} path\n\nRecordings\n{HEADER}")
    for name in groups:
        print(line(name, scores[name]))
    print(f"\nConditions (same GuitarSet passages)\n{HEADER}")
    for name in CONDITIONS:
        print(line(name, scores[name]))
    print("\nNot guitar (false notes per minute)")
    false = {}
    for kind in sorted({s[0] for s in sounds}):
        false[kind] = 60 * sum(n for k, n, _ in sounds if k == kind) / sum(t for k, _, t in sounds if k == kind)
        print(f"  {kind:20}{false[kind]:6.0f}")

    if args.save_baseline:
        BASELINE.parent.mkdir(exist_ok=True)
        BASELINE.write_text(json.dumps({"setup": setup, "scores": scores, "false_per_minute": false}, indent=1) + "\n")
        print(f"\nsaved {BASELINE.relative_to(ROOT)}")
    if args.compare:
        worse = [f"{n}: F1 {baseline['scores'][n]['f1']:.0%} -> {s['f1']:.0%}" for n, s in scores.items()
                 if n in baseline["scores"] and s["f1"] < baseline["scores"][n]["f1"] - 0.03]
        worse += [f"{k}: {baseline['false_per_minute'][k]:.0f} -> {v:.0f} false notes/min" for k, v in false.items()
                  if v > baseline["false_per_minute"].get(k, 0) + 10]
        print("\n" + ("Worse than baseline:\n  " + "\n  ".join(worse) if worse else "No row is worse than the baseline."))
        return bool(worse)
    return 0


if __name__ == "__main__":
    sys.exit(main())
