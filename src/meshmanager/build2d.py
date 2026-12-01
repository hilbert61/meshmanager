"""Builders of two-dimensional meshes.

Three builders are available, as in the class ``mesh2Dv_builder`` of
MeshManager 2.0.

* :func:`build_mesh2d` builds the mesh from the vertex coordinates and
  the vertex list of each region. The faces are numbered in the
  lexicographic order of their sorted vertex pairs; each face takes the
  direction in which it is run through by its region of smaller index,
  which is its left region.
* :func:`build_mesh2d_from_faces` builds the mesh from the face-vertex
  and face-region pairs. The face list of each region starts from its
  face of smallest index and continues through the shared vertices. A
  face given with the larger region on its left is reversed.
* :func:`build_mesh2d_full` takes the complete description of the
  mesh, as stored in a file of the ``.mesh`` format, and keeps it after
  a consistency check.

All indices start from zero; a negative region index in the input marks
a missing region. Readers of files that number from one shift the
indices before calling these functions.
"""

from __future__ import annotations

import numpy as np

from .constants import UNSET
from .csr import CSR
from .mesh2d import Mesh2D


class MeshError(ValueError):
    """Raised when the input does not describe a valid mesh."""


def _as_csr(lists) -> CSR:
    return lists if isinstance(lists, CSR) else CSR.from_lists(lists)


def _check_coords(coords) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise MeshError("coords must have shape (n_vertex, 2)")
    if not np.all(np.isfinite(coords)):
        raise MeshError("coords contain non-finite values")
    return coords


def _check_regions(coords: np.ndarray, regn_vrtx: CSR) -> None:
    """Check region-vertex lists: size, repetitions, orientation, use."""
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
        if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) <= 0.0:
            raise MeshError(f"region {r} is not oriented counterclockwise")
    used = np.zeros(nv, dtype=bool)
    used[idx] = True
    if not used.all():
        missing = np.flatnonzero(~used)[:5].tolist()
        raise MeshError(f"vertices not used by any region: {missing}")


def _check_face_lengths(coords: np.ndarray, face_vrtx: np.ndarray) -> None:
    d = coords[face_vrtx[:, 1]] - coords[face_vrtx[:, 0]]
    zero = np.flatnonzero(np.hypot(d[:, 0], d[:, 1]) == 0.0)
    if zero.size:
        raise MeshError(f"face {int(zero[0])} has zero length (its two "
                        "vertices have the same coordinates)")


def _check_face_arrays(face_vrtx, face_regn, nv: int):
    fv = np.array(face_vrtx, dtype=np.int64)
    fr = np.array(face_regn, dtype=np.int64)
    if fv.ndim != 2 or fv.shape[1] != 2 or fr.shape != fv.shape:
        raise MeshError("face_vrtx and face_regn must have shape (n_face, 2)")
    if fv.shape[0] == 0:
        raise MeshError("the mesh has no faces")
    fr[fr < 0] = UNSET
    if fv.min() < 0 or fv.max() >= nv:
        raise MeshError("face-vertex index out of range")
    if np.any(fv[:, 0] == fv[:, 1]):
        raise MeshError("a face joins a vertex to itself")
    if np.any(fr[:, 0] == UNSET):
        raise MeshError("every face needs a left region")
    if np.any(fr[:, 0] == fr[:, 1]):
        raise MeshError("a face has the same region on both sides")
    keys = np.sort(fv, axis=1)
    if np.unique(keys, axis=0).shape[0] != fv.shape[0]:
        raise MeshError("two faces join the same pair of vertices")
    return fv, fr


def build_mesh2d(coords, regn_vrtx, fV=None, fR=None,
                 name: str = "mesh-2D") -> Mesh2D:
    """Build a mesh from vertex coordinates and region-vertex lists.

    Parameters
    ----------
    coords : array_like, shape (n_vertex, 2)
        Vertex coordinates.
    regn_vrtx : sequence of sequences of int, or CSR
        Vertices of each region, counterclockwise. A hanging node must
        appear in the vertex list of every region that contains it.
    fV, fR : array_like of int, optional
        External flags of vertices and regions (default ``UNSET``). The
        face flags are set to ``UNSET``.
    name : str, optional
        Mesh name.

    Returns
    -------
    Mesh2D
        Face ``j`` of each region joins its vertices ``j`` and ``j + 1``,
        so the region lists keep the order of ``regn_vrtx``.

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
    nr = rv.n_rows
    # all the sides of all the regions: (start, end, region)
    regn_of = np.repeat(np.arange(nr, dtype=np.int64), rv.lengths())
    local = np.arange(rv.idx.size) - np.repeat(rv.ptr[:-1], rv.lengths())
    nxt = rv.ptr[regn_of] + (local + 1) % rv.lengths()[regn_of]
    start, end = rv.idx, rv.idx[nxt]
    lo, hi = np.minimum(start, end), np.maximum(start, end)
    # sort by sorted vertex pair, then by region
    order = np.lexsort((regn_of, hi, lo))
    lo_s, hi_s = lo[order], hi[order]
    new_face = np.ones(order.size, dtype=bool)
    new_face[1:] = (lo_s[1:] != lo_s[:-1]) | (hi_s[1:] != hi_s[:-1])
    face_of_side = np.empty(order.size, dtype=np.int64)
    face_of_side[order] = np.cumsum(new_face) - 1
    nf = int(new_face.sum())
    counts = np.bincount(face_of_side, minlength=nf)
    if np.any(counts > 2):
        f = int(np.flatnonzero(counts > 2)[0])
        raise MeshError(f"face {f} is shared by more than two regions")
    first = order[new_face]  # side of the smaller region for each face
    face_vrtx = np.column_stack((start[first], end[first]))
    face_regn = np.full((nf, 2), UNSET, dtype=np.int64)
    face_regn[:, 0] = regn_of[first]
    second = order[~new_face]
    f2 = face_of_side[second]
    if np.any(start[second] != face_vrtx[f2, 1]):
        f = int(f2[np.flatnonzero(start[second] != face_vrtx[f2, 1])[0]])
        raise MeshError(f"the two regions of face {f} run through it in "
                        "the same direction")
    face_regn[f2, 1] = regn_of[second]
    _check_face_lengths(coords, face_vrtx)
    return Mesh2D(coords, CSR(rv.ptr, face_of_side), face_vrtx, face_regn,
                  fV=fV, fR=fR, name=name)


def build_mesh2d_from_faces(coords, face_vrtx, face_regn, fV=None,
                            fF=None, name: str = "mesh-2D") -> Mesh2D:
    """Build a mesh from the face-vertex and face-region pairs.

    Parameters
    ----------
    coords : array_like, shape (n_vertex, 2)
        Vertex coordinates.
    face_vrtx : array_like of int, shape (n_face, 2)
        The two vertices of each face.
    face_regn : array_like of int, shape (n_face, 2)
        The region on the left and the region on the right of each face
        (negative for a missing region). A face given with the region of
        larger index on its left is reversed, so that the left region
        has the smaller index.
    fV, fF : array_like of int, optional
        External flags of vertices and faces (default ``UNSET``). The
        region flags are set to ``UNSET``.
    name : str, optional
        Mesh name.

    Returns
    -------
    Mesh2D
        The face list of each region starts from its face of smallest
        index and follows the region counterclockwise.

    Raises
    ------
    MeshError
        If the faces of a region do not form a single closed curve, or if
        a region is clockwise.
    """
    coords = _check_coords(coords)
    fv, fr = _check_face_arrays(face_vrtx, face_regn, coords.shape[0])
    swap = (fr[:, 1] != UNSET) & (fr[:, 1] < fr[:, 0])
    fv[swap] = fv[swap, ::-1]
    fr[swap] = fr[swap, ::-1]
    nr = int(fr.max()) + 1
    regn_faces: list[list[int]] = [[] for _ in range(nr)]
    for f in range(fv.shape[0]):  # faces in increasing order
        regn_faces[fr[f, 0]].append(f)
        if fr[f, 1] != UNSET:
            regn_faces[fr[f, 1]].append(f)
    regn_face: list[list[int]] = []
    for r, faces in enumerate(regn_faces):
        if len(faces) < 3:
            raise MeshError(f"region {r} has fewer than 3 faces")
        nxt: dict[int, int] = {}
        for f in faces:
            a, b = (fv[f] if fr[f, 0] == r else fv[f, ::-1])
            if int(a) in nxt:
                raise MeshError(f"the faces of region {r} do not form a "
                                "closed curve")
            nxt[int(a)] = f
        chain = [faces[0]]
        f = faces[0]
        end = fv[f, 1] if fr[f, 0] == r else fv[f, 0]
        while len(chain) < len(faces):
            f = nxt.get(int(end))
            if f is None or f == faces[0]:
                raise MeshError(f"the faces of region {r} do not form a "
                                "single closed curve")
            chain.append(f)
            end = fv[f, 1] if fr[f, 0] == r else fv[f, 0]
        regn_face.append(chain)
    _check_face_lengths(coords, fv)
    mesh = Mesh2D(coords, CSR.from_lists(regn_face), fv, fr, fV=fV, fF=fF,
                  name=name)
    _check_regions(coords, mesh.regn_vrtx_csr)
    return mesh


def build_mesh2d_full(coords, regn_vrtx, regn_face, face_vrtx, face_regn,
                      fV=None, fF=None, name: str = "mesh-2D") -> Mesh2D:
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
    regn_face : sequence of sequences of int, or CSR
        Faces of each region; face ``j`` joins vertices ``j`` and
        ``j + 1``.
    face_vrtx : array_like of int, shape (n_face, 2)
        The two vertices of each face, in the face direction.
    face_regn : array_like of int, shape (n_face, 2)
        Left and right region of each face (negative for a missing
        region). On an interior face the left region must have the
        smaller index.
    fV, fF : array_like of int, optional
        External flags of vertices and faces (default ``UNSET``). The
        region flags are set to ``UNSET``.
    name : str, optional
        Mesh name.

    Returns
    -------
    Mesh2D

    Raises
    ------
    MeshError
        If the data are inconsistent.
    """
    coords = _check_coords(coords)
    rv, rf = _as_csr(regn_vrtx), _as_csr(regn_face)
    _check_regions(coords, rv)
    fv, fr = _check_face_arrays(face_vrtx, face_regn, coords.shape[0])
    nf, nr = fv.shape[0], rv.n_rows
    if fr.max() >= nr:
        raise MeshError("face-region index out of range")
    bad = (fr[:, 1] != UNSET) & (fr[:, 1] < fr[:, 0])
    if np.any(bad):
        raise MeshError(f"face {int(np.flatnonzero(bad)[0])} has the region "
                        "of larger index on its left")
    if not np.array_equal(rf.ptr, rv.ptr):
        raise MeshError("region-face and region-vertex lists differ in "
                        "length")
    if rf.idx.min() < 0 or rf.idx.max() >= nf:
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
                raise MeshError(f"face {f} of region {r} does not join its "
                                f"local vertices {a} and {b}")
            if fr[f, side] != r:
                raise MeshError(f"face {f} lists region {fr[f, side]} on "
                                f"side {side}, but region {r} runs through "
                                "it from that side")
            if seen[f, side]:
                raise MeshError(f"face {f} used twice from side {side}")
            seen[f, side] = True
    expected = np.column_stack((np.ones(nf, dtype=bool), fr[:, 1] != UNSET))
    if not np.array_equal(seen, expected):
        bad = np.flatnonzero(np.any(seen != expected, axis=1))[:5]
        raise MeshError(f"faces not matched by their regions: {bad.tolist()}")
    _check_face_lengths(coords, fv)
    return Mesh2D(coords, rf, fv, fr, fV=fV, fF=fF, name=name)


__all__ = ["MeshError", "build_mesh2d", "build_mesh2d_from_faces",
           "build_mesh2d_full"]
