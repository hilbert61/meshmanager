"""Builders of two-dimensional meshes.

Two paths are available.

* :func:`build_mesh2d` takes the vertex coordinates and, for each
  region, its vertices counterclockwise. The faces are numbered by the
  builder, in the order of their first appearance when the regions are
  visited in order and the faces of each region in local order.
* :func:`build_mesh2d_full` takes, in addition, the complete face data
  (face-vertex pairs, face-region pairs and region-face lists), as
  stored in a file of the ``.mesh`` format. The given numbering is
  adopted after a consistency check.

All indices start from zero. Readers of files that number from one
shift the indices before calling these functions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .constants import UNSET
from .csr import CSR
from .mesh2d import Mesh2D


class MeshError(ValueError):
    """Raised when the input does not describe a valid mesh."""


def _as_csr(regions) -> CSR:
    if isinstance(regions, CSR):
        return regions
    return CSR.from_lists(regions)


def _check_coords(coords) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise MeshError("coords must have shape (n_vertex, 2)")
    if not np.all(np.isfinite(coords)):
        raise MeshError("coords contain non-finite values")
    return coords


def _check_regions(coords: np.ndarray, regn_vrtx: CSR) -> None:
    nv = coords.shape[0]
    if regn_vrtx.n_rows == 0:
        raise MeshError("the mesh has no regions")
    idx = regn_vrtx.idx
    if idx.size and (idx.min() < 0 or idx.max() >= nv):
        raise MeshError("region-vertex index out of range")
    for r in range(regn_vrtx.n_rows):
        vs = regn_vrtx.row(r)
        if vs.size < 3:
            raise MeshError(f"region {r} has fewer than 3 vertices")
        if np.unique(vs).size != vs.size:
            raise MeshError(f"region {r} has a repeated vertex")
        x, y = coords[vs, 0], coords[vs, 1]
        area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        if area2 <= 0.0:
            raise MeshError(
                f"region {r} is not oriented counterclockwise")
    used = np.zeros(nv, dtype=bool)
    used[idx] = True
    if not used.all():
        missing = np.flatnonzero(~used)[:5].tolist()
        raise MeshError(f"vertices not used by any region: {missing}")


def build_mesh2d(coords, regn_vrtx: Sequence[Sequence[int]] | CSR
                 ) -> Mesh2D:
    """Build a mesh from vertex coordinates and region-vertex lists.

    Parameters
    ----------
    coords : array_like, shape (n_vertex, 2)
        Vertex coordinates.
    regn_vrtx : sequence of sequences of int, or CSR
        Vertices of each region, counterclockwise. A vertex lying on an
        edge of a neighbouring region (a hanging node) must appear in
        the vertex list of every region that contains it.

    Returns
    -------
    Mesh2D

    Raises
    ------
    MeshError
        If a region is degenerate or clockwise, if an edge is shared by
        more than two regions, or if two regions run through a shared
        edge in the same direction.
    """
    coords = _check_coords(coords)
    rv = _as_csr(regn_vrtx)
    _check_regions(coords, rv)
    face_of: dict[tuple[int, int], int] = {}
    face_vrtx: list[tuple[int, int]] = []
    face_regn: list[list[int]] = []
    regn_face = np.empty_like(rv.idx)
    for r in range(rv.n_rows):
        vs = rv.row(r)
        n = vs.size
        for j in range(n):
            a, b = int(vs[j]), int(vs[(j + 1) % n])
            key = (a, b) if a < b else (b, a)
            f = face_of.get(key)
            if f is None:
                f = len(face_vrtx)
                face_of[key] = f
                face_vrtx.append((a, b))
                face_regn.append([r, UNSET])
            else:
                if face_regn[f][1] != UNSET:
                    raise MeshError(
                        f"edge ({a}, {b}) is shared by more than two "
                        "regions")
                if face_vrtx[f] != (b, a):
                    raise MeshError(
                        f"regions {face_regn[f][0]} and {r} run through "
                        f"edge ({a}, {b}) in the same direction")
                face_regn[f][1] = r
            regn_face[rv.ptr[r] + j] = f
    return Mesh2D(coords, rv, CSR(rv.ptr, regn_face),
                  np.array(face_vrtx, dtype=np.int64).reshape(-1, 2),
                  np.array(face_regn, dtype=np.int64).reshape(-1, 2))


def build_mesh2d_full(coords, regn_vrtx, face_vrtx, face_regn,
                      regn_face) -> Mesh2D:
    """Build a mesh from its complete topological description.

    The face numbering, the face directions and the region-face lists
    are taken from the input, after checking that they are consistent
    with the region-vertex lists and with the conventions of
    :class:`~meshmanager.mesh2d.Mesh2D`.

    Parameters
    ----------
    coords : array_like, shape (n_vertex, 2)
        Vertex coordinates.
    regn_vrtx : sequence of sequences of int, or CSR
        Vertices of each region, counterclockwise.
    face_vrtx : array_like of int, shape (n_face, 2)
        The two vertices of each face, in the face direction.
    face_regn : array_like of int, shape (n_face, 2)
        Left and right region of each face; ``UNSET`` (or any negative
        value) for the missing right region of a boundary face.
    regn_face : sequence of sequences of int, or CSR
        Faces of each region; face ``j`` joins local vertices ``j`` and
        ``j + 1``.

    Returns
    -------
    Mesh2D

    Raises
    ------
    MeshError
        If the data are inconsistent.
    """
    coords = _check_coords(coords)
    rv = _as_csr(regn_vrtx)
    rf = _as_csr(regn_face)
    _check_regions(coords, rv)
    fv = np.asarray(face_vrtx, dtype=np.int64)
    fr = np.asarray(face_regn, dtype=np.int64).copy()
    nv, nr = coords.shape[0], rv.n_rows
    if fv.ndim != 2 or fv.shape[1] != 2 or fr.shape != fv.shape:
        raise MeshError("face_vrtx and face_regn must have shape "
                        "(n_face, 2)")
    nf = fv.shape[0]
    fr[fr < 0] = UNSET
    if fv.size and (fv.min() < 0 or fv.max() >= nv):
        raise MeshError("face-vertex index out of range")
    if np.any(fv[:, 0] == fv[:, 1]):
        raise MeshError("a face joins a vertex to itself")
    if np.any(fr[:, 0] == UNSET):
        raise MeshError("every face needs a left region")
    if fr.max() >= nr:
        raise MeshError("face-region index out of range")
    keys = np.sort(fv, axis=1)
    if np.unique(keys, axis=0).shape[0] != nf:
        raise MeshError("two faces join the same pair of vertices")
    if not np.array_equal(rf.ptr, rv.ptr):
        raise MeshError("region-face and region-vertex lists differ in "
                        "length")
    if rf.idx.size and (rf.idx.min() < 0 or rf.idx.max() >= nf):
        raise MeshError("region-face index out of range")
    seen = np.zeros((nf, 2), dtype=bool)
    for r in range(nr):
        vs, fs = rv.row(r), rf.row(r)
        n = vs.size
        for j in range(n):
            a, b, f = int(vs[j]), int(vs[(j + 1) % n]), int(fs[j])
            if (fv[f, 0], fv[f, 1]) == (a, b):
                side = 0
            elif (fv[f, 0], fv[f, 1]) == (b, a):
                side = 1
            else:
                raise MeshError(
                    f"face {f} of region {r} does not join its local "
                    f"vertices {a} and {b}")
            if fr[f, side] != r:
                raise MeshError(
                    f"face {f} lists region {fr[f, side]} on side "
                    f"{side}, but region {r} runs through it from that "
                    "side")
            if seen[f, side]:
                raise MeshError(f"face {f} used twice from side {side}")
            seen[f, side] = True
    expected = np.column_stack((np.ones(nf, dtype=bool), fr[:, 1] >= 0))
    if not np.array_equal(seen, expected):
        bad = np.flatnonzero(np.any(seen != expected, axis=1))[:5]
        raise MeshError(f"faces not matched by their regions: "
                        f"{bad.tolist()}")
    return Mesh2D(coords, rv, rf, fv, fr)


__all__ = ["MeshError", "build_mesh2d", "build_mesh2d_full"]
