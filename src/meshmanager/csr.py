"""Variable-length relations stored as offset-plus-index arrays.

A relation that associates to each item ``i`` a list of items of
variable length (for example, the vertices of each region) is stored in
compressed sparse row (CSR) form: an integer array ``ptr`` of length
``n + 1`` and an integer array ``idx``, such that the list of item
``i`` is ``idx[ptr[i]:ptr[i + 1]]``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


class CSR:
    """Read-only variable-length relation in offset-plus-index form.

    Parameters
    ----------
    ptr : array_like of int
        Offsets, of length ``n + 1``, non-decreasing, with ``ptr[0] == 0``.
    idx : array_like of int
        Concatenated lists, of length ``ptr[-1]``.
    """

    __slots__ = ("_idx", "_ptr")

    def __init__(self, ptr, idx) -> None:
        ptr = np.array(ptr, dtype=np.int64)
        idx = np.array(idx, dtype=np.int64)
        if ptr.ndim != 1 or idx.ndim != 1 or ptr.size == 0:
            raise ValueError("ptr and idx must be non-empty 1D arrays")
        if ptr[0] != 0 or ptr[-1] != idx.size or np.any(np.diff(ptr) < 0):
            raise ValueError("inconsistent CSR offsets")
        ptr.flags.writeable = False
        idx.flags.writeable = False
        self._ptr = ptr
        self._idx = idx

    @classmethod
    def from_lists(cls, lists: Sequence[Sequence[int]]) -> CSR:
        """Build a relation from a sequence of integer lists."""
        lengths = np.fromiter((len(row) for row in lists), dtype=np.int64,
                              count=len(lists))
        ptr = np.concatenate(([0], np.cumsum(lengths)))
        if ptr[-1] > 0:
            idx = np.concatenate([np.asarray(row, dtype=np.int64)
                                  for row in lists if len(row) > 0])
        else:
            idx = np.zeros(0, dtype=np.int64)
        return cls(ptr, idx)

    @property
    def ptr(self) -> IntArray:
        """Offsets (read-only view)."""
        return self._ptr

    @property
    def idx(self) -> IntArray:
        """Concatenated lists (read-only view)."""
        return self._idx

    @property
    def n_rows(self) -> int:
        """Number of items that own a list."""
        return self._ptr.size - 1

    def row_len(self, i: int) -> int:
        """Length of the list of item ``i``."""
        return int(self._ptr[i + 1] - self._ptr[i])

    def row(self, i: int) -> IntArray:
        """List of item ``i`` (read-only view)."""
        return self._idx[self._ptr[i]:self._ptr[i + 1]]

    def entry(self, i: int, j: int) -> int:
        """Entry ``j`` of the list of item ``i``."""
        if not 0 <= j < self.row_len(i):
            raise IndexError(f"local index {j} out of range for row {i}")
        return int(self._idx[self._ptr[i] + j])

    def lengths(self) -> IntArray:
        """Lengths of all lists."""
        return np.diff(self._ptr)

    def to_lists(self) -> list[list[int]]:
        """Return the relation as a list of Python lists."""
        return [self.row(i).tolist() for i in range(self.n_rows)]

    def transpose(self, n_cols: int) -> CSR:
        """Transposed relation.

        The list of item ``k`` of the result contains, in increasing
        order and once per occurrence, the items ``i`` whose list
        contains ``k``.

        Parameters
        ----------
        n_cols : int
            Number of items of the target set (``k`` ranges over
            ``0, ..., n_cols - 1``).
        """
        rows = np.repeat(np.arange(self.n_rows, dtype=np.int64),
                         self.lengths())
        order = np.argsort(self._idx, kind="stable")
        counts = np.bincount(self._idx, minlength=n_cols)
        ptr = np.concatenate(([0], np.cumsum(counts)))
        return CSR(ptr, rows[order])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CSR):
            return NotImplemented
        return (np.array_equal(self._ptr, other._ptr)
                and np.array_equal(self._idx, other._idx))

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"CSR(n_rows={self.n_rows}, nnz={self._idx.size})"


__all__ = ["CSR"]
