"""Mesh refinement (port of ``mesh2D_refiner.hh``).

Four refinement routines are provided. Each one returns a new mesh and
the array ``parent`` that gives, for every new region, the index of
the region of the input mesh that contains it. The input mesh is never
modified.

- ``split_triangles``: regular splitting of a triangulation.
- ``refine_by_quads``: marked cells split into quadrilaterals around
  the centroid (hanging nodes in the unmarked neighbours).
- ``refine_by_triangles``: marked cells split into triangles around
  the centroid.
- ``refine_polygonal``: marked cells split into polygons around the
  centroid, with explicit refinement levels, so that repeated local
  refinement reuses the existing hanging nodes.

User flags are propagated as in MeshManager 2.0: the vertices of the
input mesh keep ``fV``, a new face midpoint takes ``fF`` of its face, a
new centroid takes ``fR`` of its region, and new regions inherit
``fR`` of their parent.
"""

from __future__ import annotations

import numpy as np

from .build2d import build_mesh2d
from .mesh2d import Mesh2D

__all__ = [
    "refine_by_quads",
    "refine_by_triangles",
    "refine_polygonal",
    "split_triangles",
]


def _mask(mesh: Mesh2D, marked) -> np.ndarray:
    """Boolean mask of the marked regions.

    ``marked`` is either a boolean array with one entry per region or
    a sequence of region indices.
    """
    nr = mesh.n_region()
    a = np.asarray(marked)
    if a.dtype == bool:
        if a.shape != (nr,):
            raise ValueError(
                f"a boolean mask must have {nr} entries, got {a.shape}")
        return a.copy()
    a = a.astype(np.int64).ravel()
    if a.size and (a.min() < 0 or a.max() >= nr):
        raise ValueError(f"region indices must be in [0, {nr})")
    mask = np.zeros(nr, dtype=bool)
    mask[a] = True
    return mask


def _check_star(mesh: Mesh2D, mask: np.ndarray) -> None:
    """Check that each marked region is star-shaped from its centroid."""
    for r in np.flatnonzero(mask):
        r = int(r)
        p = mesh.coords[mesh.get_regn_vrtx(r)] - mesh.coords_R(r)
        q = np.roll(p, -1, axis=0)
        cross = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
        if np.any(cross <= 1e-14 * mesh.get_regn_measure(r)):
            raise ValueError(
                f"region {r} is not star-shaped with respect to its "
                "centroid and cannot be refined")


def _face_marked(mesh: Mesh2D, mask: np.ndarray) -> np.ndarray:
    """Faces of the marked regions."""
    fr = mesh.face_regn_array
    r1 = np.where(fr[:, 1] >= 0, fr[:, 1], fr[:, 0])
    return mask[fr[:, 0]] | mask[r1]


def _with_midpoints(mesh: Mesh2D, r: int, idx_face) -> list[int]:
    """Vertices of region ``r`` with the new face midpoints inserted."""
    out = []
    for v, f in zip(mesh.get_regn_vrtx(r), mesh.get_regn_face(r),
                    strict=True):
        out.append(int(v))
        if idx_face[f] >= 0:
            out.append(int(idx_face[f]))
    return out


def split_triangles(mesh: Mesh2D):
    """Split every triangle into four (``build_split_triangular_mesh``).

    The midpoints of the edges of each triangle are joined. The new
    vertex of face ``f`` has index ``n_vertex + f``. If the input is a
    Delaunay triangulation with acute angles, so is the result.

    Parameters
    ----------
    mesh : Mesh2D
        A triangulation.

    Returns
    -------
    split : Mesh2D
        The split mesh, named ``Split-of-<name>``. The four children of
        region ``r`` are regions ``4r`` to ``4r+3``; the last one is
        the central triangle.
    parent : ndarray of int
        Parent region of each new region.
    """
    nv = mesh.n_vertex()
    if np.any(mesh.regn_vrtx_csr.lengths() != 3):
        raise ValueError("split_triangles needs a mesh of triangles")
    coords = np.vstack((mesh.coords, mesh.face_mid_array))
    fv = np.concatenate((mesh.fV, mesh.fF))
    regions = []
    for r in range(mesh.n_region()):
        v = mesh.get_regn_vrtx(r)
        m = nv + mesh.get_regn_face(r)
        regions += [[v[0], m[0], m[2]], [v[1], m[1], m[0]],
                    [v[2], m[2], m[1]], [m[0], m[1], m[2]]]
    parent = np.repeat(np.arange(mesh.n_region()), 4)
    new = build_mesh2d(coords, regions, fV=fv, fR=mesh.fR[parent],
                       name=f"Split-of-{mesh.get_mesh_name()}")
    return new, parent


def refine_by_quads(mesh: Mesh2D, marked):
    """Split the marked regions into quadrilaterals.

    Port of ``build_locally_refined_mesh_by_quads``. A marked region
    with ``n`` vertices is replaced by ``n`` quadrilaterals, each made
    of a vertex, the midpoint of the next face, the centroid and the
    midpoint of the previous face. An unmarked region that shares a
    face with a marked one receives the midpoint as a hanging node.

    Parameters
    ----------
    mesh : Mesh2D
    marked : array_like of bool, or sequence of int
        Boolean mask with one entry per region, or region indices.

    Returns
    -------
    refined : Mesh2D
        Named ``Refined-of-<name>``. Vertices: those of the input mesh,
        then the face midpoints (in face order), then the centroids (in
        region order). Regions: in the order of their parents, the
        children of a region replacing it.
    parent : ndarray of int
        Parent region of each new region.
    """
    mask = _mask(mesh, marked)
    _check_star(mesh, mask)
    nv = mesh.n_vertex()
    fmark = _face_marked(mesh, mask)
    idx_face = np.full(mesh.n_face(), -1, dtype=np.int64)
    idx_face[fmark] = nv + np.arange(np.count_nonzero(fmark))
    n0 = nv + np.count_nonzero(fmark)
    idx_regn = np.full(mesh.n_region(), -1, dtype=np.int64)
    idx_regn[mask] = n0 + np.arange(np.count_nonzero(mask))
    coords = np.vstack((mesh.coords, mesh.face_mid_array[fmark],
                        mesh.regn_coords_array[mask]))
    fv = np.concatenate((mesh.fV, mesh.fF[fmark], mesh.fR[mask]))
    regions, parent = [], []
    for r in range(mesh.n_region()):
        if not mask[r]:
            regions.append(_with_midpoints(mesh, r, idx_face))
            parent.append(r)
            continue
        v = mesh.get_regn_vrtx(r)
        m = idx_face[mesh.get_regn_face(r)]
        n = len(v)
        for k in range(n):
            regions.append([int(v[k]), int(m[k]), int(idx_regn[r]),
                            int(m[(k - 1) % n])])
            parent.append(r)
    parent = np.array(parent, dtype=np.int64)
    new = build_mesh2d(coords, regions, fV=fv, fR=mesh.fR[parent],
                       name=f"Refined-of-{mesh.get_mesh_name()}")
    return new, parent


def refine_by_triangles(mesh: Mesh2D, marked):
    """Split the marked regions into triangles around the centroid.

    Port of ``build_locally_refined_mesh_by_triangles``. A marked
    region with ``n`` vertices is replaced by the ``n`` triangles that
    join each face to the centroid. No vertex is added on the faces,
    so the unmarked regions do not change.

    Parameters
    ----------
    mesh : Mesh2D
    marked : array_like of bool, or sequence of int

    Returns
    -------
    refined : Mesh2D
        Named ``Refined-of-<name>``. Vertices: those of the input mesh,
        then the centroids (in region order). Regions: in the order of
        their parents.
    parent : ndarray of int
        Parent region of each new region.
    """
    mask = _mask(mesh, marked)
    _check_star(mesh, mask)
    nv = mesh.n_vertex()
    idx_regn = np.full(mesh.n_region(), -1, dtype=np.int64)
    idx_regn[mask] = nv + np.arange(np.count_nonzero(mask))
    coords = np.vstack((mesh.coords, mesh.regn_coords_array[mask]))
    fv = np.concatenate((mesh.fV, mesh.fR[mask]))
    regions, parent = [], []
    for r in range(mesh.n_region()):
        v = [int(i) for i in mesh.get_regn_vrtx(r)]
        if not mask[r]:
            regions.append(v)
            parent.append(r)
            continue
        n = len(v)
        for k in range(n):
            regions.append([v[k], v[(k + 1) % n], int(idx_regn[r])])
            parent.append(r)
    parent = np.array(parent, dtype=np.int64)
    new = build_mesh2d(coords, regions, fV=fv, fR=mesh.fR[parent],
                       name=f"Refined-of-{mesh.get_mesh_name()}")
    return new, parent


def refine_polygonal(mesh: Mesh2D, marked, regn_level=None,
                     vrtx_level=None):
    """Split the marked regions into polygons, tracking levels.

    Port of ``build_locally_refined_polygonal_mesh``, with the
    refinement levels kept in explicit arrays instead of the user
    flags. A new midpoint is added on every face of a marked region;
    its level is one plus the larger level of the regions that share
    the face. A marked region of level ``L`` is cut along the segments
    that join its centroid to its vertices of level ``L + 1``; the
    sub-regions have level ``L + 1``. A hanging node left by an earlier
    refinement of a neighbour of the same level has level ``L + 1`` and
    is therefore reused as a cut point.

    Parameters
    ----------
    mesh : Mesh2D
    marked : array_like of bool, or sequence of int
    regn_level : array_like of int, optional
        Level of each region (default 0).
    vrtx_level : array_like of int, optional
        Level of each vertex (default 0).

    Returns
    -------
    refined : Mesh2D
        Named ``Refined-of-<name>``. Vertices: those of the input mesh,
        then the centroids of the marked regions, then the face
        midpoints. Regions: the sub-regions of the marked regions
        first, then the unmarked regions, as in MeshManager 2.0.
    regn_level, vrtx_level : ndarray of int
        Levels of the regions and vertices of the refined mesh.
    parent : ndarray of int
        Parent region of each new region.
    """
    mask = _mask(mesh, marked)
    nr, nv, nf = mesh.n_region(), mesh.n_vertex(), mesh.n_face()
    rl = (np.zeros(nr, dtype=np.int64) if regn_level is None
          else np.asarray(regn_level, dtype=np.int64).copy())
    vl = (np.zeros(nv, dtype=np.int64) if vrtx_level is None
          else np.asarray(vrtx_level, dtype=np.int64).copy())
    if rl.shape != (nr,) or vl.shape != (nv,):
        raise ValueError("regn_level and vrtx_level must have one entry "
                         "per region and per vertex")
    _check_star(mesh, mask)
    nc = np.count_nonzero(mask)
    idx_regn = np.full(nr, -1, dtype=np.int64)
    idx_regn[mask] = nv + np.arange(nc)
    fmark = _face_marked(mesh, mask)
    idx_face = np.full(nf, -1, dtype=np.int64)
    idx_face[fmark] = nv + nc + np.arange(np.count_nonzero(fmark))
    fr = mesh.face_regn_array
    r1 = np.where(fr[:, 1] >= 0, fr[:, 1], fr[:, 0])
    face_level = 1 + np.maximum(rl[fr[:, 0]], rl[r1])
    coords = np.vstack((mesh.coords, mesh.regn_coords_array[mask],
                        mesh.face_mid_array[fmark]))
    fv = np.concatenate((mesh.fV, mesh.fR[mask], mesh.fF[fmark]))
    level = np.concatenate((vl, rl[mask] + 1, face_level[fmark]))

    regions, parent, new_rl = [], [], []
    for r in np.flatnonzero(mask):
        r = int(r)
        ring = _with_midpoints(mesh, r, idx_face)
        target = rl[r] + 1
        cuts = [k for k, i in enumerate(ring) if level[i] == target]
        if len(cuts) < 2:
            raise ValueError(
                f"region {r} (level {rl[r]}) has fewer than two "
                f"vertices of level {target}; the levels are "
                "inconsistent")
        n = len(ring)
        for a, b in zip(cuts, cuts[1:] + [cuts[0] + n], strict=True):
            sub = [ring[k % n] for k in range(a, b + 1)]
            regions.append(sub + [int(idx_regn[r])])
            parent.append(r)
            new_rl.append(target)
    for r in np.flatnonzero(~mask):
        r = int(r)
        regions.append(_with_midpoints(mesh, r, idx_face))
        parent.append(r)
        new_rl.append(rl[r])
    parent = np.array(parent, dtype=np.int64)
    new = build_mesh2d(coords, regions, fV=fv, fR=mesh.fR[parent],
                       name=f"Refined-of-{mesh.get_mesh_name()}")
    return new, np.array(new_rl, dtype=np.int64), level, parent
