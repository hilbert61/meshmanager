"""Consistency checks of the mesh datasets.

The checks recompute every derived relation from the primary data and
compare it with the stored one, and they verify the conventions and
the synchronization of the lists described in
:mod:`meshmanager.mesh2d`. They are used by the test suite and can be
called by users on any mesh.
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

    # face conventions
    inner = fr[:, 1] != UNSET
    if np.any(fr[inner, 1] <= fr[inner, 0]):
        problems.append("an interior face does not have the smaller "
                        "region on its left")
    # region lists: faces chained counterclockwise, vertices and
    # neighbours synchronized with the faces
    seen = np.zeros((nf, 2), dtype=np.int64)
    for r in range(nr):
        fs = mesh.get_regn_face(r)
        vs = mesh.get_regn_vrtx(r)
        rr = mesh.get_regn_regn(r)
        n = fs.size
        if not (vs.size == n and rr.size == n):
            problems.append(f"region {r}: lists of different length")
            continue
        for j in range(n):
            f, a, b = fs[j], vs[j], vs[(j + 1) % n]
            if fv[f, 0] == a and fv[f, 1] == b:
                side = 0
            elif fv[f, 0] == b and fv[f, 1] == a:
                side = 1
            else:
                problems.append(f"region {r}: face {f} does not join "
                                f"vertices {a} and {b}")
                continue
            if fr[f, side] != r:
                problems.append(f"face {f}: region on side {side} is "
                                f"{fr[f, side]}, expected {r}")
            if rr[j] != fr[f, 1 - side]:
                problems.append(f"region {r}: neighbour {j} is not across "
                                f"face {f}")
            if mesh.ok_regn_face(r, j) != (side == 0):
                problems.append(f"region {r}: ok_regn_face({j}) is wrong")
            seen[f, side] += 1
    if np.any(seen[:, 0] != 1):
        problems.append("a face does not appear exactly once in its left "
                        "region")
    if np.any(seen[:, 1] != inner):
        problems.append("a face does not appear exactly once in its right "
                        "region")
    # transposed relations
    fv_csr = CSR(np.arange(0, 2 * nf + 1, 2), fv.ravel())
    if mesh.vrtx_face_csr != fv_csr.transpose(nv):
        problems.append("vertex-face relation is not the transpose of "
                        "face-vertex")
    if mesh.vrtx_regn_csr != mesh.regn_vrtx_csr.transpose(nv):
        problems.append("vertex-region relation is not the transpose of "
                        "region-vertex")
    for v in range(nv):
        fs, vv = mesh.get_vrtx_face(v), mesh.get_vrtx_vrtx(v)
        if np.any(np.diff(fs) <= 0):
            problems.append(f"vertex {v}: faces not in increasing order")
        for j, f in enumerate(fs):
            if {int(v), int(vv[j])} != set(fv[f].tolist()):
                problems.append(f"vertex {v}: vertex {j} is not the other "
                                f"end of face {f}")
            if mesh.ok_vrtx_face(v, j) != (fv[f, 0] == v):
                problems.append(f"vertex {v}: ok_vrtx_face({j}) is wrong")
    # boundary lists
    bnd = np.flatnonzero(~inner)
    if not np.array_equal(mesh.bnd_face_list, bnd):
        problems.append("boundary face list is inconsistent")
    if not np.array_equal(mesh.bnd_vrtx_list, np.unique(fv[bnd].ravel())):
        problems.append("boundary vertex list is inconsistent")
    if not np.array_equal(mesh.bnd_regn_list, np.unique(fr[bnd, 0])):
        problems.append("boundary region list is inconsistent")
    if bnd.size:
        counts = np.bincount(fv[bnd].ravel(), minlength=nv)
        if np.any(counts[mesh.bnd_vrtx_list] % 2 != 0):
            problems.append("the boundary faces do not form closed curves")
    return problems


def assert_valid(mesh: Mesh2D) -> None:
    """Raise ``AssertionError`` if :func:`check_mesh2d` finds problems."""
    problems = check_mesh2d(mesh)
    if problems:
        raise AssertionError("; ".join(problems[:10]))


__all__ = ["assert_valid", "check_mesh2d", "euler_characteristic"]
