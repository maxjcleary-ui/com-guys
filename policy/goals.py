"""Turn task language into a small, deterministic manipulation plan.

Language selects skills; it never emits joint commands.  Goal images remain the
source of truth for object and seat geometry.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Part(str, Enum):
    BOLT = "bolt"
    NUT = "nut"
    WASHER = "washer"


class Seat(str, Enum):
    TRAY = "tray"
    HOLE = "hole"
    HEX_POCKET = "hex_pocket"


@dataclass(frozen=True)
class Placement:
    part: Part
    seat: Seat
    selector: str = "only"


@dataclass(frozen=True)
class GoalPlan:
    placements: tuple[Placement, ...]

    @property
    def skill_family(self) -> str:
        if all(item.seat == Seat.TRAY for item in self.placements):
            return "pick_to_tray"
        return "fixture_insertion"


_PART_PATTERN = re.compile(r"\b(bolt|nut|washer)\b")


def _seat_after(text: str, start: int, end: int) -> Seat | None:
    clause = text[start:end]
    choices = [
        (clause.find("hex pocket"), Seat.HEX_POCKET),
        (clause.find("hole"), Seat.HOLE),
        (clause.find("tray"), Seat.TRAY),
    ]
    choices = [(position, seat) for position, seat in choices if position >= 0]
    return min(choices, default=(0, None), key=lambda item: item[0])[1]


def _selector(text: str, part: Part, start: int, end: int) -> str:
    context = text[max(0, start - 28):min(len(text), end + 28)]
    if part == Part.BOLT:
        if "nearer the tray" in context:
            return "nearest_tray"
        if "smaller" in context or "shorter" in context:
            return "smallest"
    return "only"


def interpret(instruction: str) -> GoalPlan:
    """Parse the contest's manipulation language into ordered placements.

    Repeated mentions of the same part are collapsed.  When natural language
    omits a repeated destination ("its matching hole"), the part kind supplies
    the physically valid fixture seat.
    """
    text = " ".join(instruction.lower().replace("-", " ").split())
    mentions = list(_PART_PATTERN.finditer(text))
    placements: list[Placement] = []
    seen: set[Part] = set()
    for index, match in enumerate(mentions):
        part = Part(match.group(1))
        if part in seen:
            continue
        next_start = mentions[index + 1].start() if index + 1 < len(mentions) else len(text)
        seat = _seat_after(text, match.end(), next_start)
        if seat is None:
            seat = {
                Part.BOLT: Seat.HOLE,
                Part.NUT: Seat.HEX_POCKET,
                Part.WASHER: Seat.TRAY,
            }[part]
        placements.append(Placement(part, seat, _selector(text, part, match.start(), match.end())))
        seen.add(part)
    if not placements:
        raise ValueError("instruction names no manipulable part")
    return GoalPlan(tuple(placements))
