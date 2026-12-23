# guitar-tab

Play guitar in front of your webcam and watch the tab appear as you play. It also turns existing
videos and recordings into ASCII tab.

![The live window: webcam on top, tab scrolling underneath](docs/live-window.png)

- **Live:** notes show up about 0.2 seconds after you play them
- **From a file:** any video or audio ffmpeg can read
- **Local:** runs on your CPU; no audio or video is saved or uploaded
- **Measured:** scored on 18 sets of recordings from different guitars, players and mics (see [Accuracy](#accuracy))

It handles clean, single-note playing in standard tuning. Chords and heavy distortion are not
supported, and bends and harmonics are unreliable.

## Install

You need Linux, [uv](https://docs.astral.sh/uv/) and `ffmpeg`. uv fetches Python 3.10 and the rest.

```
git clone https://github.com/ShadyVoxx/guitar-tab
cd guitar-tab
uv run tab
```

## Live window

`uv run tab` opens your default camera and microphone. The newest note is green, and the tab stops
scrolling when you stop playing.

![Later in the same solo](docs/live-window-2.png)

- **Save tab** writes everything since the last **Clear** to a text file.
- Pick another camera or microphone, such as an audio interface, at the bottom right.
- If it says the microphone is silent, unmute it: `pactl set-source-mute @DEFAULT_SOURCE@ 0`
- The volume cutoff follows the room's background level. If noise still shows up as notes, raise the
  minimum: `uv run tab --gate -45`
- The last few notes can move to another string as more of the line is heard.

The video is only there for you to see yourself. The notes come from the sound.

## From a file

```
uv run tab solo.mp4
uv run tab solo.mp4 --bpm 120 --first-beat 0.8   # bar lines on a sixteenth-note grid
```

```
e|------5---------------8-----5---------------5------------------------------|
B|5--8---------------------------8---------------8--5------------------------|
G|------------------------------------------------------------------5--6--7--|
D|---------------------------------------------------------------------------|
A|---------------------------------------------------------------------------|
E|---------------------------------------------------------------------------|
```

`uv run tab --help` lists the other options.

## Accuracy

Scores for live mode on players whose recordings were not used for tuning. The labels in these
datasets say which string and fret each note was played on.

| Recording | Notes found | Reported notes that are real | Right string |
|---|---|---|---|
| Acoustic guitar, mic (GuitarSet) | 93% | 88% | 71% |
| Electric solos, amp mic (EGSet12) | 97% | 95% | 52% |
| Electric scales, room mic (Guitar-TECHS) | 89% | 92% | 60% |
| Electric music, room mic (Guitar-TECHS) | 91% | 92% | 48% |
| Bends, harmonics and other techniques, room mic (Guitar-TECHS) | 87% | 67% | 32% |

- **Strings:** the same pitch can be played in several places, and sound alone often can't tell them
  apart. A "wrong" string is still the right pitch.
- **Poor sound:** background noise, echo, clipping, a small laptop mic or a very quiet signal cost at
  most 6 points of notes found on the GuitarSet passages.
- **Other sounds:** talking near the mic produces about 156 false notes a minute, a vacuum cleaner 84
  and laughing 45. Typing and clapping produce none.

## How it works

1. **Audio** (`audio.py`): ffmpeg extracts mono sound from a file; the live window reads the mic.
2. **Notes** (`notes.py`): [Basic Pitch](https://github.com/spotify/basic-pitch) detects pitches, then
   ghost notes, overlaps and plucks split in two are cleaned up.
3. **Strings and frets** (`fingering.py`): dynamic programming finds the path along the neck with the
   least hand movement.
4. **Tab** (`render.py`, `window.py`): drawn as text or in the Qt window.

Live mode (`live.py`) repeats steps 2 and 3 on the last two seconds of sound, about 16 times a second.

## Development

```
uv run pytest
uv run python scripts/download_benchmark.py      # recordings: 1.9 GB download, more once unpacked
uv run python scripts/download_benchmark.py guitarset   # another 0.7 GB, also needed
uv run python scripts/benchmark.py               # held-out players, a minute or two
uv run python scripts/benchmark.py --split dev   # tune on this
uv run python scripts/benchmark.py --compare     # exits 1 if a score got worse
uv run python scripts/tune_fingering.py
```

The table above comes from `benchmark.py --seconds 120`. `benchmarks/baseline.json` holds the default,
shorter run that `--compare` checks against.

## Next

Track the fretboard and the fretting hand in the video, to work out which string is being played.

## Credits

- Recordings: [GuitarSet](https://zenodo.org/record/3371780),
  [Guitar-TECHS](https://zenodo.org/records/14963133) and
  [EGSet12](https://zenodo.org/records/11406378) (all CC BY 4.0),
  [ESC-50](https://github.com/karolpiczak/ESC-50) (CC BY-NC) and LibriSpeech (CC BY 4.0).
  None are included here. The tab example above is a GuitarSet solo.
- Screenshots: the app playing [Guitar Solo No. 2](https://archive.org/details/jimsolo2) (public
  domain). It is a fast solo on a seven-string guitar, so they show the window, not typical accuracy.
