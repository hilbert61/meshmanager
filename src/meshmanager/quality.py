"""Quality indicator for polygonal meshes.

The indicator is the one of Sorgente, Biasotti, Manzini and Spagnuolo,
as restated in equation (30) of their survey (Computer Graphics Forum
42(2), 2023, doi 10.1111/cgf.14779). For a polygon ``E`` with area
``A_E`` and diameter ``h_E`` four scores in ``[0, 1]`` are computed:

- ``rho1 = A_K / A_E``, where ``K`` is the kernel of ``E``, the set of
  points from which the whole polygon is visible. It is 1 for convex
  polygons and 0 for polygons that are not star-shaped.
- ``rho2 = min(sqrt(A_E), h_min) / h_E``, where ``h_min`` is the length
  of the shortest edge.
- ``rho3 = 3 / n_E``, where ``n_E`` is the number of edges, hanging
  nodes included.
- ``rho4 = min over the straight sides s of E of
  min_{e in s} |e| / max_{e in s} |e|``. A straight side is a maximal
  chain of collinear edges; it has more than one edge only when
  hanging nodes lie on it.

The element indicator is
``rho = sqrt((rho1 rho2 + rho1 rho3 + rho1 rho4) / 3)``. The mesh
indicator is the mean of the element indicators; the minimum is also
returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .mesh2d import Mesh2D

FloatArray = NDArray[np.float64]

__all__ = [
    "MeshQuality",
    "kernel_polygon",
    "mesh_quality",
    "polygon_quality",
    "straight_sides",
]

DEFAULT_TOL = 1e-10


def _shoelace(p: FloatArray) -> float:
    """Signed area of a polygon with vertices ``p`` (CCW positive)."""
    if p.shape[0] < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _diameter(p: FloatArray) -> float:
    d = p[:, None, :] - p[None, :, :]
    return float(np.sqrt(np.max(np.sum(d * d, axis=-1))))


def _as_points(points) -> FloatArray:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 3:
        raise ValueError("a polygon needs an (n, 2) array with n >= 3")
    return p


def kernel_polygon(points, tol: float = DEFAULT_TOL) -> FloatArray:
    """Vertices of the kernel of a simple polygon.

    The kernel is the intersection of the left half-planes of the
    edges, for a polygon whose vertices are listed counterclockwise.
    It is computed by clipping the bounding box of the polygon with
    each half-plane in turn (Sutherland--Hodgman); the result is a
    convex polygon.

    Parameters
    ----------
    points : array_like, shape (n, 2)
        Vertices, counterclockwise.
    tol : float
        Relative tolerance; a point whose distance from the outside of
        a half-plane is below ``tol`` times the diameter is kept.

    Returns
    -------
    ndarray, shape (m, 2)
        Kernel vertices, counterclockwise; ``m = 0`` if the kernel is
        empty or has zero area.
    """
    p = _as_points(points)
    eps = tol * _diameter(p)
    lo, hi = p.min(axis=0), p.max(axis=0)
    poly = np.array([[lo[0], lo[1]], [hi[0], lo[1]],
                     [hi[0], hi[1]], [lo[0], hi[1]]])
    n = p.shape[0]
    for k in range(n):
        a, b = p[k], p[(k + 1) % n]
        t = b - a
        length = np.hypot(t[0], t[1])
        if length == 0.0:
            continue
        # signed distance from the edge line, positive on the left
        dist = (t[0] * (poly[:, 1] - a[1])
                - t[1] * (poly[:, 0] - a[0])) / length
        if np.all(dist >= -eps):
            continue
        out = []
        m = poly.shape[0]
        for i in range(m):
            j = (i + 1) % m
            di, dj = dist[i], dist[j]
            if di >= -eps:
                out.append(poly[i])
            if (di >= -eps) != (dj >= -eps):
                s = di / (di - dj)
                out.append(poly[i] + s * (poly[j] - poly[i]))
        if len(out) < 3:
            return np.empty((0, 2))
        poly = np.array(out)
    if _shoelace(poly) <= eps * eps:
        return np.empty((0, 2))
    return poly


def straight_sides(points, tol: float = DEFAULT_TOL) -> list[list[int]]:
    """Group the edges of a polygon into straight sides.

    Edge ``k`` joins vertex ``k`` to vertex ``k+1``. A vertex is a
    corner unless its two edges are collinear and point the same way
    (a hanging node, or any vertex in the middle of a straight side).
    The test is ``|sin(angle)| <= tol`` together with a positive dot
    product.

    Returns
    -------
    list of list of int
        The edges of each straight side, in order; the first side
        starts at the first corner.
    """
    p = _as_points(points)
    n = p.shape[0]
    e = np.roll(p, -1, axis=0) - p            # edge k: p[k] -> p[k+1]
    ep = np.roll(e, 1, axis=0)                # edge entering vertex k
    cross = ep[:, 0] * e[:, 1] - ep[:, 1] * e[:, 0]
    dot = np.sum(ep * e, axis=1)
    norm = np.hypot(ep[:, 0], ep[:, 1]) * np.hypot(e[:, 0], e[:, 1])
    flat = (np.abs(cross) <= tol * norm) & (dot > 0.0)
    corners = np.flatnonzero(~flat)
    if corners.size == 0:
        raise ValueError("the polygon has no corner")
    sides = []
    for i, c in enumerate(corners):
        nxt = corners[(i + 1) % corners.size]
        length = (nxt - c) % n or n
        sides.append([int((c + j) % n) for j in range(length)])
    return sides


def polygon_quality(points, tol: float = DEFAULT_TOL):
    """The four scores and the indicator of one polygon.

    Parameters
    ----------
    points : array_like, shape (n, 2)
        Vertices, counterclockwise, hanging nodes included.
    tol : float
        Relative tolerance of :func:`kernel_polygon` and
        :func:`straight_sides`.

    Returns
    -------
    tuple of float
        ``(rho1, rho2, rho3, rho4, rho)``.
    """
    p = _as_points(points)
    area = _shoelace(p)
    if area <= 0.0:
        raise ValueError("the vertices must be counterclockwise")
    n = p.shape[0]
    h = _diameter(p)
    edge = np.hypot(*(np.roll(p, -1, axis=0) - p).T)
    if _is_convex(p, tol):
        rho1 = 1.0
    else:
        rho1 = min(1.0, _shoelace(kernel_polygon(p, tol)) / area)
    rho2 = min(np.sqrt(area), edge.min()) / h
    rho3 = 3.0 / n
    rho4 = min(edge[s].min() / edge[s].max()
               for s in straight_sides(p, tol))
    rho = np.sqrt(rho1 * (rho2 + rho3 + rho4) / 3.0)
    return float(rho1), float(rho2), float(rho3), float(rho4), float(rho)


def _is_convex(p: FloatArray, tol: float) -> bool:
    e = np.roll(p, -1, axis=0) - p
    ep = np.roll(e, 1, axis=0)
    cross = ep[:, 0] * e[:, 1] - ep[:, 1] * e[:, 0]
    norm = np.hypot(ep[:, 0], ep[:, 1]) * np.hypot(e[:, 0], e[:, 1])
    return bool(np.all(cross >= -tol * norm))


@dataclass(frozen=True)
class MeshQuality:
    """Quality scores of every region of a mesh.

    Attributes
    ----------
    rho1, rho2, rho3, rho4, rho : ndarray, shape (n_region,)
        Kernel, size, edge-number and edge-ratio scores, and the
        element indicator.
    """

    rho1: FloatArray
    rho2: FloatArray
    rho3: FloatArray
    rho4: FloatArray
    rho: FloatArray

    @property
    def mean(self) -> float:
        """Mesh indicator: mean of the element indicators."""
        return float(self.rho.mean())

    @property
    def min(self) -> float:
        """Smallest element indicator."""
        return float(self.rho.min())

    @property
    def worst(self) -> int:
        """Index of the region with the smallest indicator."""
        return int(np.argmin(self.rho))


def mesh_quality(mesh: Mesh2D, tol: float = DEFAULT_TOL) -> MeshQuality:
    """Quality indicator of every region of a two-dimensional mesh.

    The vertices of each region are taken from the mesh, hanging
    nodes included, so that the edges are the mesh faces.
    """
    csr = mesh.regn_vrtx_csr
    coords = mesh.coords
    nr = mesh.n_region()
    out = np.empty((5, nr))
    for r in range(nr):
        pts = coords[csr.idx[csr.ptr[r]:csr.ptr[r + 1]]]
        out[:, r] = polygon_quality(pts, tol)
    out.flags.writeable = False
    return MeshQuality(*out)
