import numpy as np
import pytest

from meshmanager import CSR


def test_from_lists_and_access():
    rel = CSR.from_lists([[3, 1], [], [0, 2, 1]])
    assert rel.n_rows == 3
    assert rel.lengths().tolist() == [2, 0, 3]
    assert rel.row(2).tolist() == [0, 2, 1]
    assert rel.entry(0, 1) == 1
    assert rel.to_lists() == [[3, 1], [], [0, 2, 1]]
    with pytest.raises(IndexError):
        rel.entry(1, 0)


def test_transpose():
    rel = CSR.from_lists([[3, 1], [], [0, 2, 1]])
    tr = rel.transpose(4)
    assert tr.to_lists() == [[2], [0, 2], [2], [0]]
    assert tr.transpose(3) == CSR.from_lists([[1, 3], [], [0, 1, 2]])


def test_read_only_and_invalid():
    rel = CSR.from_lists([[0, 1]])
    with pytest.raises(ValueError):
        rel.idx[0] = 5
    with pytest.raises(ValueError):
        CSR([0, 3], [1, 2])
    with pytest.raises(ValueError):
        CSR(np.array([1, 2]), np.array([0]))
