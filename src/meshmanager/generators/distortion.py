"""Meshes of the unit square with controlled distortion.

Two families whose cells degenerate through a single parameter, used
to study the robustness of polygonal discretizations:

- :func:`small_edge_mesh`: squares with an extra vertex on every grid
  edge at fraction ``eps`` of its length, so that the cells keep their
  shape while some of their edges become arbitrarily short;
- :func:`collapsing_quad_mesh`: trapezoids whose shorter parallel side
  has length ``t`` times the grid size, so that the cells collapse
  towards triangles as ``t -> 0``.

Both families are conforming and reduce to the uniform square mesh of
:func:`~meshmanager.generators.structured.quad_mesh` in the limit of no
distortion (``t = 1``; ``eps -> 0`` only in the geometric sense, since
the extra vertices remain). Vertex ``(i, j)`` of the grid has index
``i + (nx+1)*j``, as in :mod:`meshmanager.generators.structured`, and
regions are listed row by row.
"""

from __future__ import annotations

import numpy as np

from ..build2d import build_mesh2d
from ..mesh2d import Mesh2D

__all__ = ["collapsing_quad_mesh", "small_edge_mesh"]


def _ny(nx, ny):
    return nx if ny is None else ny


def _check_n(nx, ny):
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be positive")


def small_edge_mesh(nx: int, eps: float, ny: int | None = None,
                    direction: str = "both") -> Mesh2D:
    """Uniform squares with a vertex near one end of each grid edge.

    Every edge of the ``nx`` by ``ny`` grid of the unit square receives
    one extra vertex at fraction ``eps`` of its length from its lower
    (vertical edges) or left (horizontal edges) end. The vertex is
    shared by the two cells on either side of the edge, so that the
    mesh is conforming. Each cell is a square with four hanging-type
    vertices, that is, a convex octagon with four short edges, of
    length ``eps*hx`` or ``eps*hy``, and four long edges, of length
    ``(1-eps)*hx`` or ``(1-eps)*hy``, where ``hx = 1/nx`` and
    ``hy = 1/ny``.

    Parameters
    ----------
    nx, ny : int
        Number of cells along x and y (``ny = nx`` by default).
    eps : float
        Relative position of the extra vertices, ``0 < eps < 1/2``.
    direction : {"both", "x", "y"}
        Edges that receive the extra vertex: all of them, only the
        horizontal ones ("x"), or only the vertical ones ("y"). With
        "x" or "y" the cells are hexagons with two short edges.

    Returns
    -------
    Mesh2D
        ``nx*ny`` cells, named ``SmallEdge-<nx>x<ny>-eps<eps>``.
    """
    ny = _ny(nx, ny)
    _check_n(nx, ny)
    if not 0.0 < eps < 0.5:
        raise ValueError("eps must lie in (0, 1/2)")
    if direction not in ("both", "x", "y"):
        raise ValueError("direction must be 'both', 'x' or 'y'")
    hx, hy = 1.0 / nx, 1.0 / ny
    gx, gy = np.meshgrid(np.arange(nx + 1) * hx, np.arange(ny + 1) * hy)
    coords = [np.column_stack((gx.ravel(), gy.ravel()))]
    nv = (nx + 1) * (ny + 1)

    def v(i, j):
        return i + (nx + 1) * j

    hnode = vnode = None
    if direction in ("both", "x"):
        # horizontal edge (i, j) -- (i+1, j)
        hnode = nv + np.arange(nx * (ny + 1)).reshape(ny + 1, nx)
        hi, hj = np.meshgrid(np.arange(nx), np.arange(ny + 1))
        coords.append(np.column_stack(((hi.ravel() + eps) * hx,
                                       hj.ravel() * hy)))
        nv += nx * (ny + 1)
    if direction in ("both", "y"):
        # vertical edge (i, j) -- (i, j+1)
        vnode = nv + np.arange((nx + 1) * ny).reshape(ny, nx + 1)
        vi, vj = np.meshgrid(np.arange(nx + 1), np.arange(ny))
        coords.append(np.column_stack((vi.ravel() * hx,
                                       (vj.ravel() + eps) * hy)))
    regions = []
    for j in range(ny):
        for i in range(nx):
            cell = [v(i, j)]
            if hnode is not None:
                cell.append(int(hnode[j, i]))
            cell.append(v(i + 1, j))
            if vnode is not None:
                cell.append(int(vnode[j, i + 1]))
            cell.append(v(i + 1, j + 1))
            if hnode is not None:
                cell.append(int(hnode[j + 1, i]))
            cell.append(v(i, j + 1))
            if vnode is not None:
                cell.append(int(vnode[j, i]))
            regions.append(cell)
    name = f"SmallEdge-{nx}x{ny}-eps{eps:g}"
    if direction != "both":
        name += f"-{direction}"
    return build_mesh2d(np.vstack(coords), regions, name=name)


def collapsing_quad_mesh(nx: int, t: float,
                         ny: int | None = None) -> Mesh2D:
    """Trapezoids that collapse towards triangles as ``t -> 0``.

    The vertices of the ``nx`` by ``ny`` grid of the unit square on the
    odd horizontal lines ``j = 1, 3, ...`` are shifted along x by
    ``+delta`` (odd ``i``) or ``-delta`` (even ``i``), with
    ``delta = (1-t)*h/2`` and ``h = 1/nx``; the vertices on the
    boundary of the square are not moved. In every row, one cell in
    two is then a trapezoid whose parallel sides have lengths ``h`` and
    ``t*h``, and its neighbours are trapezoids with sides ``h`` and
    ``(2-t)*h``; the short side is at the top in even rows and at the
    bottom in odd rows. The two cells of each row next to the
    boundary have sides ``h`` and ``h*(1+t)/2`` or ``h*(3-t)/2``.

    Parameters
    ----------
    nx, ny : int
        Number of cells along x and y (``ny = nx`` by default); both
        must be even.
    t : float
        Ratio of the short to the long parallel side of the narrow
        cells, ``0 < t <= 1``; ``t = 1`` gives the uniform square mesh.

    Returns
    -------
    Mesh2D
        ``nx*ny`` quadrilaterals, named
        ``Collapsing-<nx>x<ny>-t<t>``.
    """
    ny = _ny(nx, ny)
    _check_n(nx, ny)
    if nx % 2 or ny % 2:
        raise ValueError("nx and ny must be even")
    if not 0.0 < t <= 1.0:
        raise ValueError("t must lie in (0, 1]")
    h = 1.0 / nx
    delta = 0.5 * (1.0 - t) * h
    gx, gy = np.meshgrid(np.arange(nx + 1) * h,
                         np.arange(ny + 1) / ny)
    shift = np.where(np.arange(nx + 1) % 2 == 1, delta, -delta)
    shift[0] = shift[-1] = 0.0
    gx[1::2, :] += shift
    coords = np.column_stack((gx.ravel(), gy.ravel()))

    def v(i, j):
        return i + (nx + 1) * j

    regions = [[v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1)]
               for j in range(ny) for i in range(nx)]
    return build_mesh2d(coords, regions,
                        name=f"Collapsing-{nx}x{ny}-t{t:g}")
