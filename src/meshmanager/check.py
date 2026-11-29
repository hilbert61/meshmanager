"""Consistency checks of the mesh datasets.

The checks recompute every derived relation from the primary data and
compare it with the stored one. They are used by the test suite and
can be called by users on any mesh.
"""

from __future__ import annotations

import numpy as np

from .constants import UNSET
from .csr import CSR
from .mesh2d import Mesh2D


def euler_characteristic(mesh: Mesh2D) -> int:
    """Return ``V - F + R`` for a two-dimensional mesh.

    The value is 1 for a mesh of a simply connected domain, and
    ``1 - h`` for a connected domain with ``h`` holes.
    """
    return mesh.n_vertex() - mesh.n_face() + mesh.n_region()


def check_mesh2d(mesh: Mesh2D) -> list[str]:
    """Check the consistency of all the datasets of a mesh.

    Parameters
    ----------
    mesh : Mesh2D
        The mesh to check.

    Returns
    -------
    list of str
        A description of each inconsistency found; the list is empty if
        the mesh is consistent.
    """
    problems: list[str] = []
    nv, nf, nr = mesh.n_vertex(), mesh.n_face(), mesh.n_region()
    fv, fr = mesh.face_vrtx_array, mesh.face_regn_array
    rv, rf = mesh.regn_vrtx_csr, mesh.regn_face_csr

    if not np.array_equal(rv.ptr, rf.ptr):
        problems.append("region-vertex and region-face lengths differ")
        return problems
    # region-face alignment and face-region convention
    seen = np.zeros((nf, 2), dtype=np.int64)
    for r in range(nr):
        vs, fs = rv.row(r), rf.row(r)
        n = vs.size
        for j in range(n):
            a, b, f = vs[j], vs[(j + 1) % n], fs[j]
            if fv[f, 0] == a and fv[f, 1] == b:
                side = 0
            elif fv[f, 0] == b and fv[f, 1] == a:
                side = 1
            else:
                problems.append(f"region {r}: face {f} is not the edge "
                                f"({a}, {b})")
                continue
            if fr[f, side] != r:
                problems.append(f"face {f}: region on side {side} is "
                                f"{fr[f, side]}, expected {r}")
            seen[f, side] += 1
    for f in range(nf):
        if seen[f, 0] != 1:
            problems.append(f"face {f}: left region seen {seen[f, 0]} "
                            "times")
        expected = 0 if fr[f, 1] == UNSET else 1
        if seen[f, 1] != expected:
            problems.append(f"face {f}: right region seen {seen[f, 1]} "
                            f"times, expected {expected}")
    # transposed relations
    if mesh.vrtx_regn_csr != rv.transpose(nv):
        problems.append("vertex-region relation is not the transpose of "
                        "region-vertex")
    fv_csr = CSR(np.arange(0, 2 * nf + 1, 2), fv.ravel())
    if mesh.vrtx_face_csr != fv_csr.transpose(nv):
        problems.append("vertex-face relation is not the transpose of "
                        "face-vertex")
    # boundary lists
    bnd = np.flatnonzero(fr[:, 1] == UNSET)
    if not np.array_equal(mesh.get_bnd_face(), bnd):
        problems.append("boundary face list is inconsistent")
    bv = np.unique(fv[bnd].ravel()) if bnd.size else np.zeros(0, int)
    if not np.array_equal(mesh.get_bnd_vrtx(), bv):
        problems.append("boundary vertex list is inconsistent")
    # boundary faces form closed curves: each boundary vertex belongs to
    # an even number of boundary faces (two, unless the boundary touches
    # itself at that vertex)
    if bnd.size:
        counts = np.bincount(fv[bnd].ravel(), minlength=nv)[bv]
        if np.any(counts % 2 != 0):
            problems.append("the boundary faces do not form closed "
                            "curves")
    return problems


def assert_valid(mesh: Mesh2D) -> None:
    """Raise ``AssertionError`` if :func:`check_mesh2d` finds problems."""
    problems = check_mesh2d(mesh)
    if problems:
        raise AssertionError("; ".join(problems[:10]))


__all__ = ["assert_valid", "check_mesh2d", "euler_characteristic"]
