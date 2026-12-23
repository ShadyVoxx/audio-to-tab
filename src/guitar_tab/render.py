"""Draw notes as ASCII tab."""

NAMES = "EADGBe"  # low to high; printed high to low
STEPS_PER_BEAT = 4  # sixteenth notes
STEP_WIDTH = 3


def _by_time(starts: list[float], columns_per_second: float) -> list[int]:
    """Column of each note, spaced by time but never touching the one before."""
    columns: list[int] = []
    for start in starts:
        column = round((start - starts[0]) * columns_per_second)
        columns.append(max(column, columns[-1] + 3) if columns else column)
    return columns


def quantise(starts: list[float], bpm: float, first_beat: float) -> list[int]:
    """Nearest sixteenth-note step for each note, one note per step."""
    step = 60 / bpm / STEPS_PER_BEAT
    steps: list[int] = []
    for start in starts:
        nearest = max(0, round((start - first_beat) / step))
        steps.append(max(nearest, steps[-1] + 1) if steps else nearest)
    return steps


def _draw(cells: list[tuple[int, int, int]], width: int, prefix: str = "") -> list[str]:
    """cells = (column, string, fret). Returns six rows, high e first."""
    rows = [["-"] * width for _ in NAMES]
    for column, string, fret in cells:
        for offset, digit in enumerate(str(fret)):
            rows[string][column + offset] = digit
    return ["".join(row) for row in reversed(rows)]


def render(notes, places, bpm: float | None = None, first_beat: float | None = None,
           beats_per_bar: int = 4, line_width: int = 80, columns_per_second: float = 12) -> str:
    """One Position in `places` per note. With `bpm`, adds bar lines on a sixteenth grid."""
    if not notes:
        return ""
    starts = [n.start for n in notes]
    room = max(line_width - 3, 10)
    systems: list[list[str]] = []

    if bpm is None:
        cells: list[tuple[int, int, int]] = []
        base = previous = None
        for column, place in zip(_by_time(starts, columns_per_second), places):
            # Start a new line when full; also squeeze out rests longer than a line.
            if base is None or column - base + 3 > room:
                if cells:
                    systems.append(_draw(cells, previous - base + 3))
                base, cells = column, []
            cells.append((column - base, place.string, place.fret))
            previous = column
        systems.append(_draw(cells, previous - base + 3))
    else:
        steps = quantise(starts, bpm, starts[0] if first_beat is None else first_beat)
        per_bar = beats_per_bar * STEPS_PER_BEAT
        bars = []
        for bar in range(steps[-1] // per_bar + 1):
            cells = [((step % per_bar) * STEP_WIDTH + 1, place.string, place.fret)
                     for step, place in zip(steps, places) if step // per_bar == bar]
            bars.append(_draw(cells, per_bar * STEP_WIDTH + 1))
        per_line = max(1, (room + 1) // (len(bars[0][0]) + 1))
        for i in range(0, len(bars), per_line):
            systems.append(["|".join(rows) for rows in zip(*bars[i:i + per_line])])

    return "\n\n".join("\n".join(f"{name}|{row}|" for name, row in zip(reversed(NAMES), system))
                       for system in systems)
