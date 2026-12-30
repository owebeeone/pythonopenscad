"""Source locations for model authoring. No frame or locals are retained."""

from dataclasses import dataclass, field
import sys


@dataclass(frozen=True)
class SourceLocation:
    filename: str
    lineno: int
    end_lineno: int | None = None

    @classmethod
    def from_trace(cls, trace):
        """Accept an existing traceback.FrameSummary or an unknown location."""
        if trace is None:
            return None
        return cls(trace.filename, trace.lineno, getattr(trace, "end_lineno", None))


def capture_provenance() -> SourceLocation | None:
    """Call inside a public authoring function to identify its caller."""
    try:
        caller = sys._getframe(2)
    except (AttributeError, ValueError):
        return None
    try:
        return SourceLocation(caller.f_code.co_filename, caller.f_lineno)
    finally:
        del caller


def provenance_field():
    # The generated __init__ is the public boundary. Supplying provenance,
    # even None, skips the default factory completely.
    return field(default_factory=capture_provenance, kw_only=True, compare=False, repr=False)
