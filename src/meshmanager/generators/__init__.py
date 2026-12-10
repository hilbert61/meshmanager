"""Built-in mesh generators (port of the MeshManager 2.0 constructors).

The function :func:`builtin_mesh` selects a family by the mesh flag of
the C++ code: the hundreds digit gives the family, the last digit the
coordinate map (:mod:`meshmanager.generators.cmap`). Families available
in this version:

- ``10c``: quadrilaterals (:func:`quad_mesh`);
- ``2tc``: triangles with topology ``t`` (:func:`tria_mesh`);
- ``30c``: L-shaped cells (:func:`lshape_cells_mesh`);
- ``5xx``: rotated triangles (:func:`rotated_tria_mesh`);
- ``60c``: double quadrilateral mesh (:func:`double_quad_mesh`);
- ``8vo``: non-convex octagons (:func:`nonconvex_octo_mesh`).

Further generators without a mesh flag: :func:`mquad_mesh`,
:func:`bilinear_quad_mesh`, :func:`regular_polygon_mesh`,
:func:`nonconvex_nonrandom_octo_mesh`, :func:`hole_quad_mesh`,
:func:`two_skewed_quads_mesh`, and the composite domains
:func:`lshaped_domain_mesh` and :func:`four_quads_domain_mesh`, and
the Voronoi meshes :func:`voronoi_mesh`, the distorted
families :func:`small_edge_mesh` and :func:`collapsing_quad_mesh`, and
the layered meshes :func:`layered_quad_mesh` and
:func:`layered_voronoi_mesh`.
"""

from __future__ import annotations

from ..mesh2d import Mesh2D
from .cmap import MAPS, map_grid, map_points
from .distortion import collapsing_quad_mesh, small_edge_mesh
from .layered import layer_interfaces, layered_quad_mesh, layered_voronoi_mesh
from .special import (
    double_quad_mesh,
    four_quads_domain_mesh,
    hole_quad_mesh,
    lshape_cells_mesh,
    lshaped_domain_mesh,
    nonconvex_nonrandom_octo_mesh,
    nonconvex_octo_mesh,
    rotated_tria_mesh,
    two_skewed_quads_mesh,
)
from .structured import (
    bilinear_quad_mesh,
    mquad_mesh,
    quad_mesh,
    regular_polygon_mesh,
    tria_mesh,
)
from .voronoi import centroidal_energy, voronoi_mesh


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
    """
    family, sub, cmap = mesh_flag // 100, (mesh_flag // 10) % 10, \
        mesh_flag % 10
    if family == 1 and sub == 0:
        return quad_mesh(nx, ny, cmap, wx, wy, seed)
    if family == 2:
        return tria_mesh(nx, ny, sub, cmap, wx, wy, seed)
    if family == 3 and sub == 0:
        return lshape_cells_mesh(nx, ny, cmap, wx, wy, seed)
    if family == 5:
        return rotated_tria_mesh(nx, ny)
    if family == 6 and sub == 0:
        return double_quad_mesh(nx, cmap, wx, wy, seed)
    if family == 8:
        return nonconvex_octo_mesh(nx, ny, sub, cmap, wx, wy, seed)
    raise ValueError(f"unknown mesh flag {mesh_flag}")


__all__ = [
    "MAPS",
    "bilinear_quad_mesh",
    "builtin_mesh",
    "centroidal_energy",
    "collapsing_quad_mesh",
    "double_quad_mesh",
    "four_quads_domain_mesh",
    "hole_quad_mesh",
    "layer_interfaces",
    "layered_quad_mesh",
    "layered_voronoi_mesh",
    "lshape_cells_mesh",
    "lshaped_domain_mesh",
    "map_grid",
    "map_points",
    "mquad_mesh",
    "nonconvex_nonrandom_octo_mesh",
    "nonconvex_octo_mesh",
    "quad_mesh",
    "regular_polygon_mesh",
    "rotated_tria_mesh",
    "small_edge_mesh",
    "tria_mesh",
    "two_skewed_quads_mesh",
    "voronoi_mesh",
]
