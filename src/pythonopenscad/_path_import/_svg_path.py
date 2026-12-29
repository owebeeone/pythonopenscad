"""Read SVG path commands into ordered native curve segments."""

import math
import re

from ._curves import Arc, Close, CubicBezier, Line, Move, QuadraticBezier, Segment


NUMBER = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
_NUMBER = re.compile(NUMBER)
_FIELDS = {"M": "nn", "L": "nn", "H": "n", "V": "n", "C": "nnnnnn",
           "S": "nnnn", "Q": "nnnn", "T": "nn", "A": "nnnffnn", "Z": ""}
_COMMANDS = set(_FIELDS) | {name.lower() for name in _FIELDS}
_WHITESPACE = " \t\r\n"


class _Reader:
    def __init__(self, data):
        self.data = data
        self.offset = 0

    def skip_space(self):
        while self.offset < len(self.data) and self.data[self.offset] in _WHITESPACE:
            self.offset += 1

    def invalid(self, command):
        return ValueError(f"Invalid path element {command!r} at offset {self.offset}")

    def read(self, command, implicit):
        values = []
        for index, field in enumerate(_FIELDS[command.upper()]):
            self.skip_space()
            if ((index or implicit) and self.offset < len(self.data)
                    and self.data[self.offset] == ","):
                self.offset += 1
                self.skip_space()

            if field == "f":
                flag = self.data[self.offset:self.offset + 1]
                if flag not in ("0", "1"):
                    raise self.invalid(command)
                self.offset += 1
                values.append(flag == "1")
            else:
                match = _NUMBER.match(self.data, self.offset)
                if not match:
                    raise self.invalid(command)
                value = float(match.group())
                if not math.isfinite(value):
                    raise self.invalid(command)
                self.offset = match.end()
                values.append(value)
        return values


def _segment(command, args, current, subpath_start, previous):
    kind = command.upper()
    base = current if command.islower() else 0j

    if kind == "Z":
        return Close(current, subpath_start)
    if kind == "H":
        return Line(current, complex(base.real + args[0], current.imag))
    if kind == "V":
        return Line(current, complex(current.real, base.imag + args[0]))

    end = base + complex(*args[-2:])
    if kind == "M":
        return Move(end)
    if kind == "L":
        return Line(current, end)
    if kind == "A":
        rx, ry, rotation, large, sweep, _, _ = args
        return Arc(current, end, complex(rx, ry), rotation, large, sweep)
    if kind in ("Q", "T"):
        control = current
        if kind == "Q":
            control = base + complex(*args[:2])
        elif isinstance(previous, QuadraticBezier):
            control = current + (current - previous.control)
        return QuadraticBezier(current, control, end)

    if kind == "C":
        control1 = base + complex(*args[:2])
    elif isinstance(previous, CubicBezier):
        control1 = current + (current - previous.control2)
    else:
        control1 = current
    control2 = base + complex(*args[-4:-2])
    return CubicBezier(current, control1, control2, end)


def parse_segments(data: str) -> tuple[Segment, ...]:
    reader = _Reader(data)
    reader.skip_space()
    if reader.offset == len(data):
        return ()
    if data[reader.offset] not in "Mm":
        raise ValueError("SVG path data must start with a move")

    segments = []
    current = subpath_start = 0j
    command = None
    while reader.offset < len(data):
        token = data[reader.offset]
        implicit = token not in _COMMANDS
        if not implicit:
            command = token
            reader.offset += 1
        if command is None:
            raise reader.invalid(token)

        args = reader.read(command, implicit)
        previous = segments[-1] if segments else None
        segment = _segment(command, args, current, subpath_start, previous)
        segments.append(segment)
        current = segment.end
        if isinstance(segment, Move):
            subpath_start = current
            command = "l" if command == "m" else "L"
        elif isinstance(segment, Close):
            command = None
        reader.skip_space()
    return tuple(segments)
