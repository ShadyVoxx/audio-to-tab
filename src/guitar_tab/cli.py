"""`tab` opens the live window; `tab solo.mp4` prints tab."""

import argparse
import sys
import tempfile
from pathlib import Path

from .audio import AudioError, extract_audio
from .fingering import MAX_FRET, assign, positions
from .notes import clean, detect_raw
from .render import render


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tab", description="Single-note guitar to tab: live from your webcam and mic, or from a file.")
    parser.add_argument("file", type=Path, nargs="?",
                        help="video or audio file; leave out to open the live window")
    parser.add_argument("--bpm", type=_positive, help="tempo; adds bar lines and a sixteenth-note grid")
    parser.add_argument("--first-beat", type=float, metavar="SEC",
                        help="when beat 1 of bar 1 happens (default: the first note)")
    parser.add_argument("--beats-per-bar", type=int, choices=range(2, 13), default=4, metavar="N")
    parser.add_argument("--max-fret", type=int, choices=range(12, 25), default=MAX_FRET, metavar="N")
    parser.add_argument("--gate", type=float, default=-65.0, metavar="DB",
                        help="live: never pick up sound quieter than this (default -65)")
    args = parser.parse_args(argv)

    if args.file is None:
        if args.bpm or args.first_beat is not None:
            parser.error("--bpm and --first-beat only work with a file")
        from .window import run  # Qt is slow to import, so only when needed
        return run(args.max_fret, args.gate)

    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "audio.wav"
        try:
            extract_audio(args.file, wav)
        except AudioError as error:
            print(f"tab: {error}", file=sys.stderr)
            return 1
        notes = clean(detect_raw(wav))

    playable = [n for n in notes if positions(n.pitch, args.max_fret)]
    if len(playable) < len(notes):
        print(f"tab: skipped {len(notes) - len(playable)} note(s) outside the guitar's range", file=sys.stderr)
    if not playable:
        print("tab: no notes found", file=sys.stderr)
        return 1
    print(render(playable, assign(playable, max_fret=args.max_fret), bpm=args.bpm,
                 first_beat=args.first_beat, beats_per_bar=args.beats_per_bar))
    return 0


if __name__ == "__main__":
    sys.exit(main())
