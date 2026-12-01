"""Dual meshes (port of ``mesh2D_dualize.hh``).

The dual of a two-dimensional mesh has one cell for each vertex of the
primal mesh. Its vertices are a centre of every primal cell (the
centroid, or the circumcentre for triangles), the midpoint of every
boundary face and every boundary vertex. The dual cell of an interior
vertex joins the centres of the cells around it; the dual cell of a
boundary vertex also includes the vertex itself and the midpoints of
its two boundary faces. If the primal mesh is a Delaunay triangulation
and the circumcentres are used, the dual mesh is its Voronoi diagram.
"""

from __future__ import annotations

import numpy as np

from .build2d import MeshError, build_mesh2d
from .constants import UNSET
from .mesh2d import Mesh2D

_VARIANTS = ("plain", "boundary_quads", "no_boundary_hanging")


def _walk(mesh: Mesh2D, v: int):
    """Cells around vertex ``v`` in counterclockwise order.

    For a boundary vertex the walk starts from the cell on the left of
    the boundary face leaving ``v`` and stops at the boundary face
    arriving at ``v``; these two faces are returned as well (``UNSET``
    for an interior vertex).
    """
    regions = mesh.get_vrtx_regn(v)

    def local(r):
        vs = mesh.get_regn_vrtx(r)
        return int(np.nonzero(vs == v)[0][0])

    if mesh.is_boundary_vrtx(v):
        first = UNSET
        for f in mesh.get_vrtx_face(v):
            if mesh.is_boundary_face(f) and mesh.face_vrtx(f, 0) == v:
                first = int(f)
                break
        if first == UNSET:
            raise MeshError(f"no boundary face leaves vertex {v}")
        r = int(mesh.face_regn(first, 0))
    else:
        first, r = UNSET, int(regions[0])
    seq = []
    while True:
        seq.append(r)
        k = local(r)
        nr = len(mesh.get_regn_vrtx(r))
        back = (k - 1) % nr                      # face arriving at v
        nxt = int(mesh.get_regn_regn(r)[back])
        if nxt == UNSET:
            last = int(mesh.get_regn_face(r)[back])
            break
        if nxt == seq[0]:
            last = UNSET
            break
        r = nxt
        if len(seq) > len(regions):
            raise MeshError(f"cannot order the cells around vertex {v}")
    if len(seq) != len(regions):
        raise MeshError(f"cannot order the cells around vertex {v}")
    return seq, first, last


def _circumcentres(mesh: Mesh2D):
    sizes = mesh.regn_vrtx_csr.lengths()
    if np.any(sizes != 3):
        raise ValueError("circumcentres need a mesh of triangles")
    p = mesh.coords[np.array([mesh.get_regn_vrtx(r)
                              for r in range(mesh.n_region())])]
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    ab, ac = b - a, c - a
    d = 2.0 * (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    nab, nac = np.sum(ab * ab, 1), np.sum(ac * ac, 1)
    ux = (ac[:, 1] * nab - ab[:, 1] * nac) / d
    uy = (ab[:, 0] * nac - ac[:, 0] * nab) / d
    return a + np.column_stack((ux, uy))


def _straight(mesh: Mesh2D, v: int) -> bool:
    """True if the two boundary faces at ``v`` are aligned."""
    bf = [f for f in mesh.get_vrtx_face(v) if mesh.is_boundary_face(f)]
    n0, n1 = mesh.get_nor(bf[0]), mesh.get_nor(bf[1])
    return abs(1.0 - float(np.dot(n0, n1))) < 1e-8


def dual_mesh(mesh: Mesh2D, variant: str = "plain",
              centers: str = "centroid") -> Mesh2D:
    """Dual mesh of a two-dimensional mesh.

    Parameters
    ----------
    mesh : Mesh2D
        Primal mesh. The construction is guaranteed to give a valid
        mesh for convex primal cells; otherwise an invalid dual cell is
        rejected by the builder.
    variant : {"plain", "boundary_quads", "no_boundary_hanging"}
        ``"plain"``: one dual cell per primal vertex
        (``build_dual_mesh``). ``"boundary_quads"``: the dual cells of
        the boundary vertices with four incident faces, which are
        hexagons, are split into two quadrilaterals; the cells of the
        interior vertices come first
        (``build_dual_mesh_with_boundary_quads``).
        ``"no_boundary_hanging"``: a boundary vertex whose two boundary
        faces are aligned is not a vertex of the dual mesh, so that the
        dual cells have no straight angle there
        (``build_dual_mesh_no_boundary_hanging_nodes``).
    centers : {"centroid", "circumcenter"}
        Centre of the primal cells. Circumcentres are defined for
        triangles only; coincident circumcentres (e.g. of two right
        triangles sharing their hypotenuse) are merged.

    Returns
    -------
    Mesh2D
        The dual mesh, named ``Dual-of-<name>``; flags are ``UNSET``.
        Its vertices are the cell centres (in the order of the cells),
        the midpoints of the boundary faces and the boundary vertices
        (in the order of the boundary lists), the last ones only if
        used.
    """
    if variant not in _VARIANTS:
        raise ValueError(f"variant must be one of {_VARIANTS}")
    if centers == "centroid":
        cen = mesh.regn_coords_array
    elif centers == "circumcenter":
        cen = _circumcentres(mesh)
    else:
        raise ValueError("centers must be 'centroid' or 'circumcenter'")
    coords = [tuple(c) for c in cen]
    face_idx = {}
    for f in mesh.bnd_face_list:
        face_idx[int(f)] = len(coords)
        coords.append(tuple(mesh.coords_F(int(f))))
    vrtx_idx = {}
    for v in mesh.bnd_vrtx_list:
        v = int(v)
        if variant == "no_boundary_hanging" and _straight(mesh, v):
            continue
        vrtx_idx[v] = len(coords)
        coords.append(tuple(mesh.coords[v]))

    def cell(v):
        seq, first, last = _walk(mesh, v)
        if first == UNSET:
            return seq, None
        head = [vrtx_idx[v]] if v in vrtx_idx else []
        return head + [face_idx[first]] + seq + [face_idx[last]], seq

    regions = []
    if variant != "boundary_quads":
        for v in range(mesh.n_vertex()):
            regions.append(cell(v)[0])
    else:
        for v in range(mesh.n_vertex()):
            if not mesh.is_boundary_vrtx(v):
                regions.append(cell(v)[0])
        for v in mesh.bnd_vrtx_list:
            v = int(v)
            c, seq = cell(v)
            if len(mesh.get_vrtx_face(v)) != 4:
                regions.append(c)
            else:
                r0, r1, r2 = seq
                regions.append([c[0], c[1], r0, r1])
                regions.append([c[0], r1, r2, c[-1]])

    coords = np.array(coords)
    if centers == "circumcenter":
        coords, regions = _merge(coords, regions)
    return build_mesh2d(coords, regions,
                        name=f"Dual-of-{mesh.get_mesh_name()}")


def _merge(coords, regions, tol=1e-12):
    """Merge coincident vertices and drop the unused ones."""
    scale = max(1.0, float(np.abs(coords).max()))
    keys = np.round(coords / (tol * scale)).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True,
                                  return_inverse=True)
    inverse = inverse.ravel()
    new_regions = []
    for reg in regions:
        ids = [int(inverse[k]) for k in reg]
        ids = [k for i, k in enumerate(ids) if k != ids[i - 1]]
        new_regions.append(ids)
    used = sorted({k for r in new_regions for k in r})
    renum = {k: m for m, k in enumerate(used)}
    return coords[first[used]], [[renum[k] for k in r]
                                 for r in new_regions]


def clean_up_boundary_nodes(mesh: Mesh2D) -> Mesh2D:
    """Remove the boundary vertices that lie on a straight side.

    A boundary vertex with exactly two incident faces, both on the
    boundary and aligned, is removed, and the two faces are joined.
    Vertex and region flags are kept; the mesh name is kept.

    Parameters
    ----------
    mesh : Mesh2D

    Returns
    -------
    Mesh2D
        A new mesh.
    """
    keep = np.ones(mesh.n_vertex(), dtype=bool)
    for v in mesh.bnd_vrtx_list:
        v = int(v)
        fl = mesh.get_vrtx_face(v)
        if len(fl) == 2:
            d = np.abs(mesh.get_nor(int(fl[1])) - mesh.get_nor(int(fl[0])))
            if d.sum() < 1e-12:
                keep[v] = False
    new = np.cumsum(keep) - 1
    regions = [[int(new[v]) for v in mesh.get_regn_vrtx(r) if keep[v]]
               for r in range(mesh.n_region())]
    return build_mesh2d(mesh.coords[keep], regions, fV=mesh.fV[keep],
                        fR=mesh.fR, name=mesh.get_mesh_name())


__all__ = ["clean_up_boundary_nodes", "dual_mesh"]
