"""Layered meshes of the unit square aligned with horizontal interfaces.

The square is divided into ``L`` horizontal layers by the interfaces
``y = y_1 < ... < y_{L-1}``. Every cell lies in one layer, and its
region flag (``fR``) is the index of that layer, counted from the bottom
starting at zero. Two families are provided.

``layered_quad_mesh`` is a grid of quadrilaterals whose interfaces are
grid lines. The interior nodes can be moved at random; a node on an
interface or on the boundary moves only along it, so that the
interfaces stay straight and every cell stays in its layer.

``layered_voronoi_mesh`` builds a Voronoi mesh of each layer
independently, with the mirror construction of
:func:`~meshmanager.generators.voronoi.voronoi_mesh` applied to the
strip of the layer. The meshes of two neighbouring layers have
different vertices on their common interface. Each cell with an edge on
the interface receives the interface vertices of the other layer that
lie inside that edge, so that the glued mesh is conforming. These
vertices are hanging nodes: the cell keeps its shape, and its straight
side is split into several edges. This is the situation of the
corner-point grids along a fault (Chapter 23 of the book).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi

from ..build2d import build_mesh2d
from ..mesh2d import Mesh2D

__all__ = ["layer_interfaces", "layered_quad_mesh", "layered_voronoi_mesh"]

_TOL = 1e-10


def layer_interfaces(layers: int, interfaces=None) -> np.ndarray:
    """Return ``[0, y_1, ..., y_{L-1}, 1]``.

    Parameters
    ----------
    layers : int
        Number of layers ``L >= 1``.
    interfaces : array_like, optional
        The ``L - 1`` interior interfaces, strictly increasing in
        ``(0, 1)``; equally spaced (``y_j = j/L``) by default.
    """
    if layers < 1:
        raise ValueError("layers must be at least 1")
    if interfaces is None:
        return np.linspace(0.0, 1.0, layers + 1)
    y = np.asarray(interfaces, dtype=float).ravel()
    if y.size != layers - 1:
        raise ValueError("give layers - 1 interfaces")
    y = np.concatenate(([0.0], y, [1.0]))
    if np.any(np.diff(y) <= _TOL):
        raise ValueError("the interfaces must be strictly increasing "
                         "inside (0, 1)")
    return y


# ---------------------------------------------------------------------------
# quadrilaterals
# ---------------------------------------------------------------------------

def layered_quad_mesh(nx: int, layers: int = 4,
                      ny_per_layer: int | None = None,
                      perturb: float = 0.0, seed: int | None = 2,
                      interfaces=None) -> Mesh2D:
    """Quadrilateral mesh with horizontal layers.

    Parameters
    ----------
    nx : int
        Number of cells along ``x``.
    layers : int, optional
        Number of layers (default 4).
    ny_per_layer : int, optional
        Number of cell rows in each layer; by default
        ``max(1, nx // layers)``, which gives square cells for equally
        spaced interfaces when ``layers`` divides ``nx``.
    perturb : float, optional
        Random displacement of the nodes, as a fraction of the local
        grid size, ``0 <= perturb < 1/2`` (default 0). Interior nodes
        move in both directions, nodes on the vertical sides only along
        ``y``, nodes on an interface or on a horizontal side only
        along ``x``; the four corners and the ends of the interfaces
        are fixed.
    seed : int or None, optional
        Seed of the NumPy random generator (default 2).
    interfaces : array_like, optional
        Interior interfaces (see :func:`layer_interfaces`).

    Returns
    -------
    Mesh2D
        ``nx * layers * ny_per_layer`` quadrilaterals, the region flag
        of each one equal to its layer; named
        ``LayeredQuad-<nx>x<ny>-L<layers>-p<perturb>``.
    """
    if nx < 1:
        raise ValueError("nx must be positive")
    if not 0.0 <= perturb < 0.5:
        raise ValueError("perturb must lie in [0, 1/2)")
    yl = layer_interfaces(layers, interfaces)
    nyl = max(1, nx // layers) if ny_per_layer is None else ny_per_layer
    if nyl < 1:
        raise ValueError("ny_per_layer must be positive")
    ny = layers * nyl
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.concatenate([np.linspace(yl[j], yl[j + 1], nyl + 1)[:-1]
                         for j in range(layers)] + [[1.0]])
    X, Y = np.meshgrid(xs, ys)  # noqa: N806
    coords = np.column_stack((X.ravel(), Y.ravel()))
    if perturb > 0.0:
        rng = np.random.default_rng(seed)
        hx = 1.0 / nx
        # local vertical size: the smaller of the two rows at the node
        dy = np.diff(ys)
        hy = np.minimum(np.concatenate(([dy[0]], dy)),
                        np.concatenate((dy, [dy[-1]])))
        on_line = np.zeros(ny + 1, dtype=bool)
        on_line[::nyl] = True  # interfaces and horizontal sides
        for j in range(ny + 1):
            for i in range(nx + 1):
                v = i + (nx + 1) * j
                side = i in (0, nx)
                if not side:
                    coords[v, 0] += perturb * hx * rng.uniform(-1.0, 1.0)
                if not on_line[j]:
                    coords[v, 1] += perturb * hy[j] * rng.uniform(-1.0, 1.0)
    regions = [[i + (nx + 1) * j, i + 1 + (nx + 1) * j,
                i + 1 + (nx + 1) * (j + 1), i + (nx + 1) * (j + 1)]
               for j in range(ny) for i in range(nx)]
    flags = [j // nyl for j in range(ny) for _ in range(nx)]
    return build_mesh2d(coords, regions, fR=flags,
                        name=f"LayeredQuad-{nx}x{ny}-L{layers}-p{perturb:g}")


# ---------------------------------------------------------------------------
# Voronoi
# ---------------------------------------------------------------------------

def _strip_cells(seeds, a, b):
    """Voronoi cells of the seeds clipped to the strip ``[0,1] x [a,b]``.

    Returns the vertex coordinates of each cell, counterclockwise.
    """
    x, y = seeds[:, 0], seeds[:, 1]
    mirrors = np.vstack((seeds,
                         np.column_stack((-x, y)),
                         np.column_stack((2.0 - x, y)),
                         np.column_stack((x, 2.0 * a - y)),
                         np.column_stack((x, 2.0 * b - y))))
    vor = Voronoi(mirrors)
    v = vor.vertices.copy()
    v[np.abs(v[:, 0]) < _TOL, 0] = 0.0
    v[np.abs(v[:, 0] - 1.0) < _TOL, 0] = 1.0
    v[np.abs(v[:, 1] - a) < _TOL, 1] = a
    v[np.abs(v[:, 1] - b) < _TOL, 1] = b
    cells = []
    for i in range(seeds.shape[0]):
        reg = vor.regions[vor.point_region[i]]
        if -1 in reg or len(reg) < 3:
            raise RuntimeError("unbounded Voronoi cell")  # cannot happen
        pts = v[reg]
        keys = np.round(pts / _TOL).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        pts = pts[np.sort(first)]
        ang = np.arctan2(pts[:, 1] - seeds[i, 1], pts[:, 0] - seeds[i, 0])
        cells.append(pts[np.argsort(ang)])
    return cells


def _polygon_centroid(p):
    q = np.roll(p, -1, axis=0)
    cr = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    area = 0.5 * cr.sum()
    cx = ((p[:, 0] + q[:, 0]) * cr).sum() / (6.0 * area)
    cy = ((p[:, 1] + q[:, 1]) * cr).sum() / (6.0 * area)
    return np.array([cx, cy])


def _layer_seeds(rng, n, a, b):
    s = np.column_stack((rng.uniform(0.0, 1.0, n), rng.uniform(a, b, n)))
    inside = ((s[:, 0] > _TOL) & (s[:, 0] < 1.0 - _TOL)
              & (s[:, 1] > a + _TOL) & (s[:, 1] < b - _TOL))
    if not np.all(inside):  # pragma: no cover - probability zero
        raise RuntimeError("a random seed fell on the strip boundary")
    return s


def layered_voronoi_mesh(n_per_layer: int, layers: int = 4,
                         seed: int | None = 2, lloyd: int = 0,
                         interfaces=None) -> Mesh2D:
    """Voronoi mesh of each layer, glued along the interfaces.

    Parameters
    ----------
    n_per_layer : int
        Number of random seeds (cells) in each layer.
    layers : int, optional
        Number of layers (default 4).
    seed : int or None, optional
        Seed of the NumPy random generator (default 2); the seeds of
        all the layers are drawn from one generator, bottom layer
        first.
    lloyd : int, optional
        Number of Lloyd iterations, done in each layer separately.
    interfaces : array_like, optional
        Interior interfaces (see :func:`layer_interfaces`).

    Returns
    -------
    Mesh2D
        ``layers * n_per_layer`` convex cells (before the insertion of
        the hanging nodes), cell ``k`` of layer ``j`` numbered
        ``j * n_per_layer + k``, region flag ``j``; named
        ``LayeredVoronoi-<layers>x<n_per_layer>-L<lloyd>``.
    """
    if n_per_layer < 1:
        raise ValueError("n_per_layer must be positive")
    if lloyd < 0:
        raise ValueError("lloyd must be non-negative")
    yl = layer_interfaces(layers, interfaces)
    rng = np.random.default_rng(seed)
    polys, flags = [], []
    for j in range(layers):
        a, b = yl[j], yl[j + 1]
        s = _layer_seeds(rng, n_per_layer, a, b)
        cells = _strip_cells(s, a, b)
        for _ in range(lloyd):
            s = np.array([_polygon_centroid(c) for c in cells])
            cells = _strip_cells(s, a, b)
        polys.extend(cells)
        flags.extend([j] * n_per_layer)
    # global vertices: merge coincident points
    allp = np.vstack(polys)
    keys = np.round(allp / _TOL).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True,
                                  return_inverse=True)
    inverse = inverse.ravel()
    coords = allp[first]
    lists, pos = [], 0
    for c in polys:
        lists.append([int(k) for k in inverse[pos:pos + len(c)]])
        pos += len(c)
    # vertices on each interior interface, sorted by abscissa
    on_iface = {}
    for y in yl[1:-1]:
        ids = np.flatnonzero(np.abs(coords[:, 1] - y) < _TOL)
        coords[ids, 1] = y
        on_iface[float(y)] = ids[np.argsort(coords[ids, 0])]
    # insert the hanging nodes into the cells along the interfaces
    glued = []
    for cell in lists:
        out = []
        m = len(cell)
        for t in range(m):
            p, q = cell[t], cell[(t + 1) % m]
            out.append(p)
            yp, yq = coords[p, 1], coords[q, 1]
            if yp != yq or float(yp) not in on_iface:
                continue
            xp, xq = coords[p, 0], coords[q, 0]
            ids = on_iface[float(yp)]
            xi = coords[ids, 0]
            lo, hi = min(xp, xq), max(xp, xq)
            mid = ids[(xi > lo + _TOL) & (xi < hi - _TOL)]
            if xq < xp:
                mid = mid[::-1]
            out.extend(int(k) for k in mid)
        glued.append(out)
    return build_mesh2d(
        coords, glued, fR=flags,
        name=f"LayeredVoronoi-{layers}x{n_per_layer}-L{lloyd}")
