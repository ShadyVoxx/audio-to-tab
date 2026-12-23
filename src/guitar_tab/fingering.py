"""Choose a string and fret for every note.

The same pitch can be played in up to six places. We track where the fretting
hand is (`hand` = the fret under the index finger) and use dynamic programming
to find the cheapest path through the whole line: for each note, for each place
it could be played, keep only the best way of having got there.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

STANDARD_TUNING = (40, 45, 50, 55, 59, 64)  # E A D G B e, low to high
MAX_FRET = 22


class Position(NamedTuple):
    string: int  # 0 = low E, 5 = high e
    fret: int


class _State(NamedTuple):
    position: Position
    hand: int


@dataclass(frozen=True)
class Costs:
    """Tuned with scripts/tune_fingering.py on GuitarSet players 00-02."""

    shift: float = 1.2        # per fret the hand moves
    shift_start: float = 0.8  # for moving the hand at all
    string: float = 0.25      # per string crossed
    stretch: float = 1.5      # pinky one fret outside its four-fret box
    home: float = 4.7         # where on the neck players tend to sit
    away: float = 0.035       # per fret the hand is from home
    open_string: float = 0.7
    rest: float = 1.2         # seconds of gap that halve the cost of a shift


def positions(pitch: int, max_fret: int = MAX_FRET) -> list[Position]:
    """Every place `pitch` can be played."""
    return [Position(s, pitch - open_pitch) for s, open_pitch in enumerate(STANDARD_TUNING)
            if 0 <= pitch - open_pitch <= max_fret]


def _states(pitch: int, max_fret: int) -> list[_State]:
    states = []
    for place in positions(pitch, max_fret):
        if place.fret == 0:  # an open string leaves the hand free to be anywhere
            states += [_State(place, hand) for hand in range(1, max_fret + 1)]
        else:
            states += [_State(place, hand) for hand in range(max(1, place.fret - 4), place.fret + 1)]
    return states


def _own_cost(state: _State, costs: Costs) -> float:
    cost = costs.away * abs(state.hand - costs.home)
    if state.position.fret == 0:
        cost += costs.open_string
    elif state.position.fret - state.hand == 4:
        cost += costs.stretch
    return cost


def _move_cost(a: _State, b: _State, gap: float, costs: Costs) -> float:
    cost = costs.string * abs(a.position.string - b.position.string)
    if a.hand != b.hand:
        shift = costs.shift_start + costs.shift * abs(a.hand - b.hand)
        cost += shift / (1 + max(gap, 0.0) / costs.rest)
    return cost


def assign(notes, costs: Costs = Costs(), max_fret: int = MAX_FRET,
           pinned: Sequence[Position] = ()) -> list[Position]:
    """Return one Position per note. Notes need `.pitch`, `.start` and `.end`.

    `pinned` fixes the places of the first notes, for live use where they are
    already on screen.
    """
    if not notes:
        return []
    layers = []
    for note in notes:
        states = _states(note.pitch, max_fret)
        if not states:
            raise ValueError(f"MIDI pitch {note.pitch} is not playable in standard tuning")
        if len(layers) < len(pinned):
            states = [s for s in states if s.position == pinned[len(layers)]]
        layers.append(states)

    totals = [_own_cost(s, costs) for s in layers[0]]
    came_from: list[list[int]] = []
    for i in range(1, len(layers)):
        gap = notes[i].start - notes[i - 1].end
        new_totals, back = [], []
        for state in layers[i]:
            best, where = min((total + _move_cost(prev, state, gap, costs), j)
                              for j, (prev, total) in enumerate(zip(layers[i - 1], totals)))
            new_totals.append(best + _own_cost(state, costs))
            back.append(where)
        totals = new_totals
        came_from.append(back)

    index = min(range(len(totals)), key=totals.__getitem__)
    path = [layers[-1][index].position]
    for layer, back in zip(reversed(layers[:-1]), reversed(came_from)):
        index = back[index]
        path.append(layer[index].position)
    return path[::-1]
