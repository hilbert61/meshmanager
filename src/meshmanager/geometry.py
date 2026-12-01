"""Geometric kernels for polygonal meshes.

The functions of this module work on whole arrays and are used by
:class:`~meshmanager.mesh2d.Mesh2D` to compute its geometric
quantities once, when the mesh is built.

Areas and centroids are computed as in MeshManager 2.0
(``set_regn_geom_factors``): each polygon is split into the triangles
that join the average of its vertices to its sides, and the signed
areas and first moments of these triangles are summed. The first moment
of a triangle is computed with the vertex quadrature rule, which is
exact for linear functions. Because the triangle areas are signed, the
sums are exact for every simple polygon, convex or not, even when the
vertex average lies outside the polygon.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .csr import CSR

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def face_geometry(coords: FloatArray, face_vrtx: IntArray):
    """Length, midpoint, unit tangent and unit normal of the faces.

    Parameters
    ----------
    coords : ndarray, shape (n_vertex, 2)
        Vertex coordinates.
    face_vrtx : ndarray of int, shape (n_face, 2)
        Face-vertex pairs; face ``f`` is directed from ``face_vrtx[f, 0]``
        to ``face_vrtx[f, 1]``.

    Returns
    -------
    length : ndarray, shape (n_face,)
    midpoint : ndarray, shape (n_face, 2)
    tangent : ndarray, shape (n_face, 2)
        Unit vector from the first to the second vertex.
    normal : ndarray, shape (n_face, 2)
        Unit tangent rotated clockwise, ``(t_y, -t_x)``; it points from
        the left region to the right region.
    """
    x0 = coords[face_vrtx[:, 0]]
    x1 = coords[face_vrtx[:, 1]]
    d = x1 - x0
    length = np.hypot(d[:, 0], d[:, 1])
    tangent = d / length[:, None]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    midpoint = 0.5 * (x0 + x1)
    return length, midpoint, tangent, normal


def region_geometry(coords: FloatArray, regn_vrtx: CSR):
    """Area, centroid and vertex average of the regions.

    Parameters
    ----------
    coords : ndarray, shape (n_vertex, 2)
        Vertex coordinates.
    regn_vrtx : CSR
        Vertices of each region, counterclockwise.

    Returns
    -------
    area : ndarray, shape (n_region,)
    centroid : ndarray, shape (n_region, 2)
        Barycentre of the region (area-weighted).
    vertex_average : ndarray, shape (n_region, 2)
        Arithmetic mean of the vertex coordinates.
    """
    nr = regn_vrtx.n_rows
    lengths = regn_vrtx.lengths()
    regn_of = np.repeat(np.arange(nr), lengths)
    local = np.arange(regn_vrtx.idx.size) - np.repeat(regn_vrtx.ptr[:-1],
                                                      lengths)
    nxt = regn_vrtx.ptr[regn_of] + (local + 1) % lengths[regn_of]
    xa = coords[regn_vrtx.idx]
    xb = coords[regn_vrtx.idx[nxt]]
    vavg = np.empty((nr, 2))
    for s in range(2):
        vavg[:, s] = np.bincount(regn_of, weights=xa[:, s], minlength=nr)
    vavg /= lengths[:, None]
    xe = vavg[regn_of]
    # signed area of the sub-triangle (xE, xa, xb)
    u, w = xa - xe, xb - xe
    a_t = 0.5 * (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0])
    area = np.bincount(regn_of, weights=a_t, minlength=nr)
    centroid = np.empty((nr, 2))
    for s in range(2):
        moment = a_t * (xe[:, s] + xa[:, s] + xb[:, s]) / 3.0
        centroid[:, s] = np.bincount(regn_of, weights=moment,
                                     minlength=nr) / area
    return area, centroid, vavg


def region_diameters(coords: FloatArray, regn_vrtx: CSR) -> FloatArray:
    """Diameter of each region: the largest vertex-to-vertex distance."""
    nr = regn_vrtx.n_rows
    diam = np.empty(nr)
    lengths = regn_vrtx.lengths()
    # regions with the same number of vertices are processed together
    for n in np.unique(lengths):
        rows = np.flatnonzero(lengths == n)
        starts = regn_vrtx.ptr[rows]
        pts = coords[regn_vrtx.idx[starts[:, None] + np.arange(n)]]
        diff = pts[:, :, None, :] - pts[:, None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        diam[rows] = dist.reshape(rows.size, -1).max(axis=1)
    return diam


def region_max_face_length(regn_face: CSR,
                           face_length: FloatArray) -> FloatArray:
    """Length of the longest face of each region."""
    return np.maximum.reduceat(face_length[regn_face.idx],
                               regn_face.ptr[:-1])


__all__ = ["face_geometry", "region_diameters", "region_geometry",
           "region_max_face_length"]
