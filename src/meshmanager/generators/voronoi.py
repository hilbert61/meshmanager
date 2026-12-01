"""Voronoi meshes of the unit square, with optional Lloyd smoothing.

The Voronoi diagram of the seeds is computed with SciPy (Qhull). To
clip the cells to the unit square exactly, every seed is reflected
across the four sides of the square, and the diagram is computed for
the seeds together with their four mirror images. A point outside the
square is closer to the mirror image of a seed than to the seed
itself, so the cell of every original seed lies inside the square, and
its sides on the boundary are the bisectors between the seed and its
mirror images, that is, the sides of the square.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi

from ..build2d import build_mesh2d
from ..csr import CSR
from ..geometry import region_geometry
from ..mesh2d import Mesh2D

_TOL = 1e-10


def _check_seeds(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 1:
        raise ValueError("the seeds must be an array of shape (n, 2), "
                         "n >= 1")
    if np.any(p <= 0.0) or np.any(p >= 1.0):
        raise ValueError("the seeds must lie inside the unit square")
    rounded = np.round(p / _TOL)
    if np.unique(rounded, axis=0).shape[0] != p.shape[0]:
        raise ValueError("two seeds coincide")
    return p


def _cells(seeds):
    """Vertex coordinates and counterclockwise vertex lists of the cells."""
    n = seeds.shape[0]
    x, y = seeds[:, 0], seeds[:, 1]
    mirrors = np.vstack((seeds,
                         np.column_stack((-x, y)),
                         np.column_stack((2.0 - x, y)),
                         np.column_stack((x, -y)),
                         np.column_stack((x, 2.0 - y))))
    vor = Voronoi(mirrors)
    # snap to the boundary and merge coincident vertices
    v = vor.vertices.copy()
    for k in (0, 1):
        v[np.abs(v[:, k]) < _TOL, k] = 0.0
        v[np.abs(v[:, k] - 1.0) < _TOL, k] = 1.0
    keys = np.round(v / _TOL).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True,
                                  return_inverse=True)
    inverse = inverse.ravel()
    cells = []
    for i in range(n):
        reg = vor.regions[vor.point_region[i]]
        if -1 in reg or len(reg) < 3:
            raise RuntimeError("unbounded Voronoi cell")  # cannot happen
        ids = list(dict.fromkeys(int(inverse[k]) for k in reg))
        pts = v[first[ids]]
        ang = np.arctan2(pts[:, 1] - seeds[i, 1], pts[:, 0] - seeds[i, 0])
        cells.append([ids[k] for k in np.argsort(ang)])
    used = sorted({k for c in cells for k in c})
    renum = {k: m for m, k in enumerate(used)}
    coords = v[first[used]]
    return coords, [[renum[k] for k in c] for c in cells]


def _centroids(coords, cells):
    rv = CSR.from_lists(cells)
    _, centroids, _ = region_geometry(coords, rv)
    return centroids


def voronoi_mesh(n_seeds: int | None = None, seed: int | None = 2,
                 lloyd: int = 0, points=None,
                 return_seeds: bool = False):
    """Voronoi mesh of the unit square.

    Parameters
    ----------
    n_seeds : int, optional
        Number of random seeds, uniformly distributed in the square.
    seed : int or None, optional
        Seed of the random generator (default 2).
    lloyd : int, optional
        Number of Lloyd iterations: each one moves the seeds to the
        centroids of their cells and recomputes the diagram, which makes
        the mesh closer to a centroidal Voronoi tessellation.
    points : array_like, shape (n, 2), optional
        Given seeds, strictly inside the square; overrides ``n_seeds``.
    return_seeds : bool, optional
        Also return the final seeds (cell ``k`` belongs to seed ``k``).

    Returns
    -------
    Mesh2D, or (Mesh2D, numpy.ndarray)
        One convex cell per seed, in the order of the seeds, named
        ``Voronoi-<n>-L<lloyd>``.
    """
    if lloyd < 0:
        raise ValueError("lloyd must be non-negative")
    if points is None:
        if n_seeds is None or n_seeds < 1:
            raise ValueError("give n_seeds >= 1 or points")
        rng = np.random.default_rng(seed)
        points = rng.uniform(0.0, 1.0, (n_seeds, 2))
    seeds = _check_seeds(points)
    coords, cells = _cells(seeds)
    for _ in range(lloyd):
        seeds = _centroids(coords, cells)
        coords, cells = _cells(seeds)
    mesh = build_mesh2d(coords, cells,
                        name=f"Voronoi-{seeds.shape[0]}-L{lloyd}")
    return (mesh, seeds) if return_seeds else mesh


def centroidal_energy(mesh: Mesh2D, seeds) -> float:
    """Energy of a Voronoi mesh with respect to its seeds.

    The energy is the sum over the cells of the integral of the squared
    distance from the seed of the cell, computed exactly on triangles
    fanned from the seed. A Lloyd iteration does not increase it.

    Parameters
    ----------
    mesh : Mesh2D
        Mesh with one cell per seed, in the order of the seeds.
    seeds : array_like, shape (n_region, 2)
        The seeds.

    Returns
    -------
    float
    """
    s = np.asarray(seeds, dtype=float)
    total = 0.0
    for r in range(mesh.n_region()):
        p = mesh.coords[mesh.get_regn_vrtx(r)] - s[r]
        a, b = p, np.roll(p, -1, axis=0)
        area = 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        # integral of |x|^2 over the triangle (0, a, b)
        quad = (np.sum(a * a, 1) + np.sum(b * b, 1) + np.sum(a * b, 1))
        total += float(np.sum(area * quad / 6.0))
    return total


__all__ = ["centroidal_energy", "voronoi_mesh"]
