"""Built-in mesh generators (port of the MeshManager 2.0 constructors).

The function :func:`builtin_mesh` selects a family by the mesh flag of
the C++ code: the hundreds digit gives the family, the last digit the
coordinate map (:mod:`meshmanager.generators.cmap`). Families available
in this version:

- ``10c``: quadrilaterals (:func:`quad_mesh`);
- ``2tc``: triangles with topology ``t`` (:func:`tria_mesh`).

The other families of the C++ code (3xx, 5xx, 6xx, 8xx) are added in a
later step.
"""

from __future__ import annotations

from ..mesh2d import Mesh2D
from .cmap import MAPS, map_grid
from .structured import (
    bilinear_quad_mesh,
    mquad_mesh,
    quad_mesh,
    regular_polygon_mesh,
    tria_mesh,
)

_LATER = (3, 5, 6, 8)


def builtin_mesh(mesh_flag: int, nx: int, ny: int | None = None,
                 wx: float = 0.0, wy: float = 0.0,
                 seed: int | None = 2) -> Mesh2D:
    """Build a mesh from a MeshManager 2.0 mesh flag.

    Parameters
    ----------
    mesh_flag : int
        Three-digit flag ``fdc``: family ``f``, sub-family ``d`` and
        coordinate map ``c``.
    nx, ny : int
        Number of cells along x and y (``ny = nx`` by default).
    wx, wy : float, optional
        Parameters of the coordinate map.
    seed : int or None, optional
        Seed of the random map.

    Returns
    -------
    Mesh2D

    Raises
    ------
    ValueError
        For an unknown flag.
    NotImplementedError
        For a family of the C++ code not yet ported.
    """
    family, sub, cmap = mesh_flag // 100, (mesh_flag // 10) % 10, \
        mesh_flag % 10
    if family == 1 and sub == 0:
        return quad_mesh(nx, ny, cmap, wx, wy, seed)
    if family == 2:
        return tria_mesh(nx, ny, sub, cmap, wx, wy, seed)
    if family in _LATER:
        raise NotImplementedError(f"mesh family {family}xx is not "
                                  f"available yet")
    raise ValueError(f"unknown mesh flag {mesh_flag}")


__all__ = [
    "MAPS",
    "bilinear_quad_mesh",
    "builtin_mesh",
    "map_grid",
    "mquad_mesh",
    "quad_mesh",
    "regular_polygon_mesh",
    "tria_mesh",
]
