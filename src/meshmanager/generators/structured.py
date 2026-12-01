"""Quadrilateral and triangular meshes of the unit square.

Port of ``build_quad_mesh``, ``build_bil_quad_mesh``,
``build_mquad_mesh``, ``build_tria_mesh`` and
``build_regular_polygon_mesh`` of MeshManager 2.0. Vertex ``(i, j)``
of the grid has index ``i + (nx+1)*j``; regions are listed in the
order of the C++ loops; mesh names follow the C++ convention.
"""

from __future__ import annotations

import numpy as np

from ..build2d import build_mesh2d
from ..mesh2d import Mesh2D
from .cmap import map_grid


def _ny(nx, ny):
    return nx if ny is None else ny


def _v(i, j, nx):
    return i + (nx + 1) * j


def quad_mesh(nx: int, ny: int | None = None, cmap: int = 0,
              wx: float = 0.0, wy: float = 0.0,
              seed: int | None = 2) -> Mesh2D:
    """Quadrilateral mesh of the unit square (flag ``10c``).

    Parameters
    ----------
    nx, ny : int
        Number of cells along x and y (``ny = nx`` by default).
    cmap, wx, wy, seed
        Coordinate map and its parameters, see
        :func:`~meshmanager.generators.cmap.map_grid`.

    Returns
    -------
    Mesh2D
        ``nx*ny`` quadrilaterals, named ``Quad-<100+cmap>-<nx>x<ny>``.
    """
    ny = _ny(nx, ny)
    coords = map_grid(nx, ny, cmap, wx, wy, seed)
    regions = [[_v(i, j, nx), _v(i + 1, j, nx), _v(i + 1, j + 1, nx),
                _v(i, j + 1, nx)] for j in range(ny) for i in range(nx)]
    return build_mesh2d(coords, regions,
                        name=f"Quad-{100 + cmap}-{nx}x{ny}")


def bilinear_quad_mesh(xvrt, yvrt, nx: int,
                       ny: int | None = None) -> Mesh2D:
    """Uniform grid mapped bilinearly onto a quadrilateral.

    Parameters
    ----------
    xvrt, yvrt : sequence of 4 floats
        Vertices of the target quadrilateral, counterclockwise; the
        corners ``(0,0)``, ``(1,0)``, ``(1,1)``, ``(0,1)`` of the unit
        square are mapped to them in this order.
    nx, ny : int
        Number of cells along the two directions.

    Returns
    -------
    Mesh2D
        Named ``Quad-100-<nx>x<ny>``, as in the C++ code.
    """
    ny = _ny(nx, ny)
    xv, yv = np.asarray(xvrt, float), np.asarray(yvrt, float)
    if xv.shape != (4,) or yv.shape != (4,):
        raise ValueError("xvrt and yvrt must have 4 entries")
    g = map_grid(nx, ny)
    s, t = g[:, 0], g[:, 1]
    phi = np.column_stack(((1 - s) * (1 - t), s * (1 - t), s * t,
                           (1 - s) * t))
    coords = np.column_stack((phi @ xv, phi @ yv))
    regions = [[_v(i, j, nx), _v(i + 1, j, nx), _v(i + 1, j + 1, nx),
                _v(i, j + 1, nx)] for j in range(ny) for i in range(nx)]
    return build_mesh2d(coords, regions, name=f"Quad-100-{nx}x{ny}")


def mquad_mesh(nx: int, ny: int | None = None, cmap: int = 0,
               wx: float = 0.0, wy: float = 0.0,
               seed: int | None = 2) -> Mesh2D:
    """Quadrilateral mesh with the four corner cells split in two.

    The corner cells (the cells with two boundary edges) are each split
    into two triangles whose common edge ends at the corner of the
    domain, so that no cell has two edges on the boundary.

    Parameters
    ----------
    nx, ny : int
        Number of cells along x and y, at least 2.
    cmap, wx, wy, seed
        Coordinate map and its parameters.

    Returns
    -------
    Mesh2D
        ``nx*ny - 4`` quadrilaterals followed by 8 triangles, named
        ``Quad-<100+cmap>-<nx>x<ny>``.
    """
    ny = _ny(nx, ny)
    if nx < 2 or ny < 2:
        raise ValueError("mquad_mesh needs nx >= 2 and ny >= 2")
    coords = map_grid(nx, ny, cmap, wx, wy, seed)
    corners = {(0, 0), (0, ny - 1), (nx - 1, 0), (nx - 1, ny - 1)}
    regions = [[_v(i, j, nx), _v(i + 1, j, nx), _v(i + 1, j + 1, nx),
                _v(i, j + 1, nx)] for j in range(ny) for i in range(nx)
               if (i, j) not in corners]

    def v(i, j):
        return _v(i, j, nx)

    for i, j in ((0, 0), (0, ny - 1), (nx - 1, 0), (nx - 1, ny - 1)):
        if (i, j) in ((0, 0), (nx - 1, ny - 1)):
            regions += [[v(i, j), v(i + 1, j), v(i + 1, j + 1)],
                        [v(i + 1, j + 1), v(i, j + 1), v(i, j)]]
        else:
            regions += [[v(i, j), v(i + 1, j), v(i, j + 1)],
                        [v(i + 1, j + 1), v(i, j + 1), v(i + 1, j)]]
    return build_mesh2d(coords, regions,
                        name=f"Quad-{100 + cmap}-{nx}x{ny}")


def tria_mesh(nx: int, ny: int | None = None, topology: int = 0,
              cmap: int = 0, wx: float = 0.0, wy: float = 0.0,
              seed: int | None = 2) -> Mesh2D:
    """Triangular mesh of the unit square (flag ``2tc``).

    Parameters
    ----------
    nx, ny : int
        Number of grid cells along x and y.
    topology : {0, 1, 2}, optional
        0: each cell split by the diagonal from ``(i, j+1)`` to
        ``(i+1, j)``; 1: by the diagonal from ``(i, j)`` to
        ``(i+1, j+1)``; 2: criss-cross, four triangles sharing a new
        vertex at the average of the four (mapped) cell vertices.
    cmap, wx, wy, seed
        Coordinate map and its parameters.

    Returns
    -------
    Mesh2D
        ``2*nx*ny`` (topologies 0, 1) or ``4*nx*ny`` (topology 2)
        triangles, named ``Tria-<200+10*topology+cmap>-<nx>x<ny>``.
        Regions are listed cell by cell with ``i`` in the outer loop.
    """
    ny = _ny(nx, ny)
    if topology not in (0, 1, 2):
        raise ValueError("topology must be 0, 1 or 2")
    coords = map_grid(nx, ny, cmap, wx, wy, seed)
    nv = (nx + 1) * (ny + 1)

    def v(i, j):
        return _v(i, j, nx)

    if topology == 2:
        c = coords.reshape(ny + 1, nx + 1, 2)
        centres = (c[:-1, :-1] + c[:-1, 1:] + c[1:, 1:] + c[1:, :-1]) / 4
        coords = np.vstack((coords, centres.reshape(-1, 2)))
    regions = []
    for i in range(nx):
        for j in range(ny):
            if topology == 0:
                regions += [[v(i, j), v(i + 1, j), v(i, j + 1)],
                            [v(i, j + 1), v(i + 1, j), v(i + 1, j + 1)]]
            elif topology == 1:
                regions += [[v(i, j), v(i + 1, j), v(i + 1, j + 1)],
                            [v(i, j), v(i + 1, j + 1), v(i, j + 1)]]
            else:
                k = nv + i + j * nx
                regions += [[k, v(i, j), v(i + 1, j)],
                            [k, v(i + 1, j + 1), v(i, j + 1)],
                            [k, v(i, j + 1), v(i, j)],
                            [k, v(i + 1, j), v(i + 1, j + 1)]]
    flag = 200 + 10 * topology + cmap
    return build_mesh2d(coords, regions, name=f"Tria-{flag}-{nx}x{ny}")


def regular_polygon_mesh(n: int) -> Mesh2D:
    """One regular polygon with ``n`` vertices on the unit circle.

    Vertex ``k`` is ``(cos(2 pi k/n), sin(2 pi k/n))``; the mesh is
    named ``Regular Polygonal Mesh``.
    """
    if n < 3:
        raise ValueError("a polygon needs at least 3 vertices")
    a = 2.0 * np.pi * np.arange(n) / n
    coords = np.column_stack((np.cos(a), np.sin(a)))
    return build_mesh2d(coords, [list(range(n))],
                        name="Regular Polygonal Mesh")
