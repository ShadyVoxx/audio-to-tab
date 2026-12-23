"""Random search over fingering costs, using GuitarSet's true notes (dev players only)."""

import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

from evaluate import DATA, PLAYERS, cut

from guitar_tab.fingering import STANDARD_TUNING, Costs, assign

RANGES = {"shift": (0.1, 2), "shift_start": (0, 3), "string": (0, 1.5), "stretch": (0, 3),
          "home": (1, 12), "away": (0, 0.5), "open_string": (0, 5), "rest": (0.2, 5)}
SECONDS = 35


def passages():
    files = [p for player in PLAYERS["dev"] for p in sorted((DATA / "annotation").glob(f"{player}_*_solo.jams"))]
    return [c[0] for c in map(cut, files) if c]


def accuracy(costs: Costs, runs) -> float:
    right = total = 0
    for run in runs:
        places = assign([n for n, _ in run], costs)
        right += sum(p.string == s for p, (_, s) in zip(places, run))
        total += len(run)
    return right / total


def search(seed: int):
    rng, runs, stop = random.Random(seed), passages(), time.monotonic() + SECONDS
    best = (accuracy(Costs(), runs), Costs())
    while time.monotonic() < stop:
        if rng.random() < 0.4:
            values = {k: rng.uniform(*r) for k, r in RANGES.items()}
        else:  # nudge the best so far
            values = {k: min(max(v * rng.uniform(0.6, 1.5), RANGES[k][0]), RANGES[k][1])
                      for k, v in asdict(best[1]).items()}
        costs = Costs(**values)
        best = max(best, (accuracy(costs, runs), costs), key=lambda b: b[0])
    return best


if __name__ == "__main__":
    print(f"now: {accuracy(Costs(), passages()):.1%}")
    with ProcessPoolExecutor(8) as pool:
        for score, costs in sorted(pool.map(search, range(8)), key=lambda b: -b[0]):
            print(f"{score:.1%}", {k: round(v, 2) for k, v in asdict(costs).items()})
