"""Coordinate maps of the unit square (port of ``CoordinateMap``).

A coordinate map moves the vertices ``(i/nx, j/ny)`` of a uniform
``nx x ny`` grid of the unit square. The maps are numbered as in
MeshManager 2.0; the parameters ``wx`` and ``wy`` (``wi`` and ``wj``
in the C++ code) have a meaning that depends on the map:

- map 0: identity;
- map 1: sine map: ``x + wx sin(2 pi x) sin(2 pi y)``,
  ``y + wy sin(2 pi x) sin(2 pi y)``;
- map 2: random map: every interior vertex is moved by ``wx * U(-dx/2, dx/2)``
  and ``wy * U(-dy/2, dy/2)``, boundary vertices are fixed;
- map 3: shear: ``(x + wx y, wy x + y)``;
- map 4: Kershaw map (``nx`` and ``ny`` even, ``0 < wx <= 1/4``,
  ``0 < wy <= 1/2``);
- map 5: parallelogram: ``wx`` is the angle in degrees between the y axis and
  the oblique sides, ``wy > 0`` the aspect ratio;
- map 6: power map: ``(x**wx, y**wy)`` with ``wx, wy > 0``;
- map 8: sloped quadrilaterals: ``x`` is kept and ``y`` is interpolated
  between the lines through ``(0, wx)``, ``(1, 0)`` at the bottom and
  ``(0, 1)``, ``(1, 1 - wy)`` at the top.

Maps 7 and 9 of the C++ code served specific test cases and are not
provided.
"""

from __future__ import annotations

import numpy as np

MAPS = (0, 1, 2, 3, 4, 5, 6, 8)


def _kershaw_y(i, j, nx, ny, wx, wy):
    """Return the y coordinate of the Kershaw map (port of ``KershawMap``)."""
    if nx % 2 or ny % 2:
        raise ValueError("the Kershaw map needs even nx and ny")
    if not (0.0 < wx <= 0.25 and 0.0 < wy <= 0.5):
        raise ValueError("the Kershaw map needs 0 < wx <= 1/4 and "
                        "0 < wy <= 1/2")
    kx, ky = int(wx * nx), ny // 2
    dy0, dy1 = wy / ky, (1.0 - wy) / ky
    jf = j.astype(float)
    yl = np.where(j < ky, dy0 * jf, wy + dy1 * (jf - ky))
    yr = np.where(j < ky, dy1 * jf, (1.0 - wy) + dy0 * (jf - ky))
    i_f = i.astype(float)
    y = np.empty_like(yl)
    b0 = i < kx
    b1 = (kx <= i) & (i < 2 * kx)
    b2 = (2 * kx <= i) & (i < nx - 2 * kx)
    b3 = (nx - 2 * kx <= i) & (i < nx - kx)
    b4 = i >= nx - kx
    y[b0] = yl[b0]
    if kx:
        y[b1] = (yl + (yr - yl) * (i_f - kx) / kx)[b1]
        y[b3] = (yl + (yr - yl) * (i_f - nx + 2 * kx) / kx)[b3]
    if nx - 4 * kx:
        y[b2] = (yr + (yl - yr) * (i_f - 2 * kx) / (nx - 4 * kx))[b2]
    y[b4] = yr[b4]
    return y


def map_grid(nx: int, ny: int, cmap: int = 0, wx: float = 0.0,
            wy: float = 0.0, seed: int | None = 2):
    """Coordinates of the mapped vertices of an ``nx x ny`` grid.

    Parameters
    ----------
    nx, ny : int
        Number of cells along x and y.
    cmap : int, optional
        Map number (see the module documentation).
    wx, wy : float, optional
        Map parameters.
    seed : int or None, optional
        Seed of the random map (map 2); default 2, as ``srandom(2)`` in
        the C++ code (the numbers themselves differ).

    Returns
    -------
    numpy.ndarray, shape ((nx+1)*(ny+1), 2)
        Vertex ``(i, j)`` is row ``i + (nx+1)*j``.
    """
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be positive")
    if cmap not in MAPS:
        raise ValueError(f"unknown coordinate map {cmap}; available: "
                        f"{MAPS}")
    i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
    i, j = i.ravel(), j.ravel()
    dx, dy = 1.0 / nx, 1.0 / ny
    s, t = dx * i, dy * j
    if cmap == 0:
        x, y = s, t
    elif cmap == 1:
        b = np.sin(2.0 * np.pi * s) * np.sin(2.0 * np.pi * t)
        x, y = s + wx * b, t + wy * b
    elif cmap == 2:
        rng = np.random.default_rng(seed)
        inner = (i > 0) & (i < nx) & (j > 0) & (j < ny)
        x, y = s.copy(), t.copy()
        n = int(inner.sum())
        x[inner] += wx * rng.uniform(-dx / 2, dx / 2, n)
        y[inner] += wy * rng.uniform(-dy / 2, dy / 2, n)
    elif cmap == 3:
        x, y = s + wx * t, wy * s + t
    elif cmap == 4:
        x, y = s, _kershaw_y(i, j, nx, ny, wx, wy)
    elif cmap == 5:
        if wy <= 0.0:
            raise ValueError("map 5 needs wy > 0")
        a = np.pi / 2 - np.pi * wx / 180.0
        x, y = s + np.cos(a) * wy * t, np.sin(a) * wy * t
    elif cmap == 6:
        if wx <= 0.0 or wy <= 0.0:
            raise ValueError("map 6 needs wx > 0 and wy > 0")
        x, y = s ** wx, t ** wy
    else:  # cmap == 8
        t0 = wx + j / ny * (1.0 - wx)
        t1 = j / ny * (1.0 - wy)
        x, y = s, t0 + (t1 - t0) * s
    return np.column_stack((x, y))


def map_points(x, y, cmap: int = 0, wx: float = 0.0, wy: float = 0.0,
               nx: int | None = None, ny: int | None = None,
               rng: np.random.Generator | None = None):
    """Apply a coordinate map to arbitrary points.

    This is the point-wise form of the maps (the ``sxy(x, y)`` and
    ``txy(x, y)`` methods of ``CoordinateMap``), used to remap vertices
    that do not belong to a uniform grid. The Kershaw map is defined
    only on grids and is not available here. The random map moves every
    given point (the caller excludes the points that must stay fixed)
    by ``wx * U(-dx/2, dx/2)`` and ``wy * U(-dy/2, dy/2)`` with
    ``dx = 1/nx``, ``dy = 1/ny``.

    Parameters
    ----------
    x, y : array_like
        Coordinates of the points.
    cmap : int, optional
        Map number, one of 0, 1, 2, 3, 5, 6, 8.
    wx, wy : float, optional
        Map parameters.
    nx, ny : int, optional
        Grid size, needed by the random map only.
    rng : numpy.random.Generator, optional
        Random generator of the random map.

    Returns
    -------
    tuple of numpy.ndarray
        The mapped coordinates.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if cmap == 0:
        return x.copy(), y.copy()
    if cmap == 1:
        b = np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)
        return x + wx * b, y + wy * b
    if cmap == 2:
        if nx is None or ny is None or rng is None:
            raise ValueError("the random map needs nx, ny and rng")
        dx, dy = 1.0 / nx, 1.0 / ny
        return (x + wx * rng.uniform(-dx / 2, dx / 2, x.shape),
                y + wy * rng.uniform(-dy / 2, dy / 2, y.shape))
    if cmap == 3:
        return x + wx * y, wy * x + y
    if cmap == 5:
        if wy <= 0.0:
            raise ValueError("map 5 needs wy > 0")
        a = np.pi / 2 - np.pi * wx / 180.0
        return x + np.cos(a) * y * wy, np.sin(a) * y * wy
    if cmap == 6:
        if wx <= 0.0 or wy <= 0.0:
            raise ValueError("map 6 needs wx > 0 and wy > 0")
        return x ** wx, y ** wy
    if cmap == 8:
        t0 = wx + y * (1.0 - wx)
        t1 = y * (1.0 - wy)
        return x.copy(), t0 + (t1 - t0) * x
    raise ValueError(f"coordinate map {cmap} is not available for "
                     f"points")
