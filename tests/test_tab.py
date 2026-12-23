import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from guitar_tab.cli import main
from guitar_tab.fingering import STANDARD_TUNING, Position, assign, positions
from guitar_tab.notes import Note, clean
from guitar_tab.render import quantise, render


def line(*pitches, step=0.25):
    return [Note(i * step, (i + 1) * step, p) for i, p in enumerate(pitches)]


def test_positions():
    assert positions(40) == [Position(0, 0)]
    assert set(positions(64)) == {(5, 0), (4, 5), (3, 9), (2, 14), (1, 19)}
    assert positions(39) == []


def test_assign_keeps_pitch_and_one_hand_position():
    notes = line(69, 72, 74, 76, 74, 72, 69)  # A minor pentatonic, 5th position
    places = assign(notes)
    assert [STANDARD_TUNING[p.string] + p.fret for p in places] == [n.pitch for n in notes]
    fretted = [p.fret for p in places if p.fret]
    assert max(fretted) - min(fretted) <= 4


def test_assign_edge_cases():
    assert assign([]) == []
    with pytest.raises(ValueError):
        assign(line(30))


def test_clean():
    notes = [Note(0, 1.0, 45, 0.9), Note(0.02, 1.0, 57, 0.4),  # octave ghost, same pluck
             Note(0.5, 0.7, 64, 0.3),                          # weak note under a ringing one
             Note(0.9, 1.5, 47, 0.8)]                          # real note, overlaps the tail
    cleaned = clean(notes)
    assert [n.pitch for n in cleaned] == [45, 47]
    assert cleaned[0].end == 0.9
    assert clean([]) == []


def test_clean_joins_a_split_pluck_but_keeps_repeats():
    assert clean([Note(0, 0.07, 52), Note(0.07, 0.5, 52)]) == [Note(0, 0.5, 52)]
    assert len(clean([Note(0, 0.12, 52), Note(0.12, 0.5, 52)])) == 2


def test_render_by_time_wraps_and_keeps_every_note():
    notes = line(*[45 + i % 12 for i in range(60)])
    text = render(notes, [Position(1, 10 + i % 10) for i in range(60)], line_width=60)
    assert all(len(row) <= 60 for row in text.splitlines())
    a_rows = "".join(r[2:] for r in text.splitlines() if r.startswith("A|"))
    assert [int(x) for x in a_rows.replace("|", "-").split("-") if x] == [10 + i % 10 for i in range(60)]


def test_render_grid():
    assert quantise([1.0, 1.51, 1.52], bpm=120, first_beat=1.0) == [0, 4, 5]
    notes = [Note(t, t + 0.1, 40) for t in (0, 0.5, 2.0)]
    rows = render(notes, [Position(0, 0), Position(0, 12), Position(5, 3)], bpm=120, line_width=120).splitlines()
    assert rows[5].startswith("E|-0-----------12")
    assert rows[0].split("|")[2].startswith("-3")
    assert len({len(r) for r in rows}) == 1


def pluck(pitch, seconds, rate=22050):
    """Karplus-Strong plucked string."""
    period = int(rate / (440 * 2 ** ((pitch - 69) / 12)))
    buffer = np.random.default_rng(pitch).uniform(-1, 1, period)
    out = np.empty(int(seconds * rate))
    for i in range(len(out)):
        out[i] = buffer[i % period]
        buffer[i % period] = 0.498 * (buffer[i % period] + buffer[(i + 1) % period])
    return out


def test_video_end_to_end(tmp_path, capsys):
    pitches = [45, 48, 50, 52, 55, 57]
    wav, video = tmp_path / "a.wav", tmp_path / "solo.mp4"
    samples = np.concatenate([np.zeros(4000)] + [pluck(p, 0.5) for p in pitches])
    wavfile.write(wav, 22050, (samples * 20000).astype(np.int16))
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=10", "-i", wav,
                    "-shortest", "-c:a", "aac", video], check=True)
    assert main([str(video)]) == 0
    rows = capsys.readouterr().out.splitlines()
    placed = sorted((i, STANDARD_TUNING[5 - s] + int(f)) for s, row in enumerate(rows)
                    for i, f in _numbers(row[2:]))
    assert [p for _, p in placed] == pitches


def _numbers(row):
    import re
    return [(m.start(), m.group()) for m in re.finditer(r"\d+", row)]


def test_bad_input(tmp_path, capsys):
    assert main([str(tmp_path / "missing.mp4")]) == 1
    fake = tmp_path / "x.mp4"
    fake.write_text("not a video")
    assert main([str(fake)]) == 1
    assert "tab:" in capsys.readouterr().err
