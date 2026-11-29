"""Module constants shared by the whole package."""

#: Marker for a missing neighbour, e.g. the second region of a boundary
#: face. All valid indices are non-negative, so a negative marker cannot
#: be confused with an index.
UNSET = -1

__all__ = ["UNSET"]
