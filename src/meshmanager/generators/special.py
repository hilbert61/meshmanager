"""Meshes with special cells and meshes of composite domains.

Port of ``LShapeMesh``, ``build_rotated_tria_mesh``,
``build_double_quad_mesh``, ``build_NonConvexOcto_mesh`` and
``build_NonConvexNonRandomOcto_mesh`` (``mesh2D_builtin.hh``),
``build_hquad_mesh`` (``mesh2D_quadhole.hh``), ``build_qskw_mesh``
(``mesh2D_two_skewed_quads.hh``) and of the L-shaped and four-quadrant
domain constructions (``mesh2D_special.hh``) of MeshManager 2.0.
Vertex numbering, region order and mesh names follow the C++ code,
except where the documentation of a function says otherwise.
"""

from __future__ import annotations

import numpy as np

from ..build2d import build_mesh2d
from ..constants import UNSET
from ..mesh2d import Mesh2D
from .cmap import map_grid, map_points

_EPS = 1e-12


# ----------------------------------------------------------------------
# L-shaped cells (3xx)
# ----------------------------------------------------------------------

# local vertices of the two L-shaped cells of a block (``vind``)
_VIND = ((0, 1, 2, 9, 8, 5, 4), (2, 3, 7, 6, 5, 8, 9))


def lshape_cells_mesh(nx: int, ny: int | None = None, cmap: int = 0,
                      wx: float = 0.0, wy: float = 0.0,
                      seed: int | None = 2) -> Mesh2D:
    """Mesh of the unit square made of non-convex L-shaped cells.

    The square is divided into ``nx x ny`` blocks. Each block is the
    union of two L-shaped hexagons with seven vertices (one of them a
    straight angle), whose vertices lie on a ``3nx x 2ny`` grid moved by
    the coordinate map ``cmap``.

    Parameters
    ----------
    nx, ny : int
        Number of blocks along x and y (``ny = nx`` by default).
    cmap, wx, wy, seed
        Coordinate map of the ``3nx x 2ny`` grid and its parameters.

    Returns
    -------
    Mesh2D
        ``2*nx*ny`` cells and ``5*nx*ny + 3*nx + ny + 1`` vertices,
        named ``LShape-<cmap>-<nx>x<ny>``.
    """
    ny = nx if ny is None else ny
    nvx, nvy = 3 * nx + 1, 2 * ny + 1
    grid = map_grid(nvx - 1, nvy - 1, cmap, wx, wy, seed)
    vmap = np.full((nvx, nvy), UNSET, dtype=np.int64)
    coords = []
    for j in range(0, nvy, 2):                     # external vertices
        for i in range(nvx):
            vmap[i, j] = len(coords)
            coords.append(grid[i + nvx * j])
    for j in range(1, nvy, 2):                     # internal vertices
        for k in range(nx):
            for i in (3 * k + 1, 3 * k + 2):
                vmap[i, j] = len(coords)
                coords.append(grid[i + nvx * j])

    def vertex(ir, il, bi, bj):
        k = _VIND[ir][il]
        if k < 8:
            return vmap[3 * bi + k % 4, 2 * bj + 2 * (k // 4)]
        return vmap[3 * bi + k - 7, 2 * bj + 1]

    regions = [[int(vertex(ir, il, bi, bj)) for il in range(7)]
               for bi in range(nx) for bj in range(ny) for ir in (0, 1)]
    return build_mesh2d(np.array(coords), regions,
                        name=f"LShape-{cmap}-{nx}x{ny}")


# ----------------------------------------------------------------------
# rotated triangles (5xx)
# ----------------------------------------------------------------------

def rotated_tria_mesh(nd: int, ny: int | None = None) -> Mesh2D:
    """Mesh of the unit square made of rows of isosceles triangles.

    Each of the ``nd`` horizontal strips contains a middle row of
    vertices at the centres of the cell sides, so that the triangles
    point alternately up and down; the triangles touching the vertical
    sides are halved.

    Parameters
    ----------
    nd : int
        Number of strips and of grid cells per row.
    ny : int, optional
        Not used; it only enters the name, as in the C++ code
        (default ``nd``).

    Returns
    -------
    Mesh2D
        ``nd*(4*nd + 2)`` triangles, named
        ``Rotated-Mesh-500-<nd>x<ny>``.
    """
    ny = nd if ny is None else ny
    d = 1.0 / nd
    coords = []
    for j in range(nd + 1):
        coords += [(i * d, j * d) for i in range(nd + 1)]
        if j < nd:
            yj = j * d + d / 2
            coords += [(0.0, yj)]
            coords += [(i * d - d / 2, yj) for i in range(1, nd + 1)]
            coords += [(1.0, yj)]
    regions = []
    m0, m1, m2 = 0, nd + 1, 2 * nd + 3
    for _ in range(nd):
        regions += [[m0 + i, m0 + 1 + i, m1 + 1 + i] for i in range(nd)]
        regions += [[m0 + i, m1 + 1 + i, m1 + i] for i in range(nd + 1)]
        regions += [[m1 + i, m1 + 1 + i, m2 + i] for i in range(nd + 1)]
        regions += [[m1 + 1 + i, m2 + 1 + i, m2 + i] for i in range(nd)]
        m0 = m2
        m1 = m0 + nd + 1
        m2 = m1 + nd + 2
    return build_mesh2d(np.array(coords), regions,
                        name=f"Rotated-Mesh-500-{nd}x{ny}")


# ----------------------------------------------------------------------
# double quadrilateral mesh (6xx)
# ----------------------------------------------------------------------

def double_quad_mesh(nx: int, cmap: int = 0, wx: float = 0.0,
                     wy: float = 0.0, seed: int | None = 2) -> Mesh2D:
    """Quadrilaterals with a coarse lower half and a fine upper half.

    The lower half of the unit square has ``2nx x nx`` cells, the upper
    half ``4nx x 2nx`` cells. The coarse cells along the interface
    ``y = 1/2`` become pentagons, whose fifth vertex is the midpoint of
    the upper side (a hanging node of the coarse mesh). The two halves
    are built from two coordinate maps, on a ``2nx x 2nx`` and a
    ``4nx x 4nx`` grid; the interface stays at ``y = 1/2`` and the top
    side at ``y = 1``.

    Parameters
    ----------
    nx : int
        Size parameter.
    cmap, wx, wy, seed
        Coordinate map and its parameters.

    Returns
    -------
    Mesh2D
        ``10*nx**2`` cells and ``(2nx+1)(5nx+1)`` vertices, named
        ``DoubleQuad-<600+cmap>-<nx>x<nx>``.
    """
    n2 = 2 * nx
    gb = map_grid(n2, n2, cmap, wx, wy, seed)             # bottom map
    gt = map_grid(2 * n2, 2 * n2, cmap, wx, wy, seed)     # top map
    nvb = (n2 + 1) * nx
    x0, y0 = gb[(n2 + 1) * nx]                            # vertex (0, nx)
    nt = 2 * n2 + 1
    nv = nvb + nt * (n2 + 1)
    coords = np.empty((nv, 2))
    coords[:nvb] = gb[:nvb]                               # rows j < nx
    for i in range(0, 2 * n2 + 1, 2):                     # interface
        coords[nvb + i] = gb[i // 2 + (n2 + 1) * nx, 0], 0.5
    for i in range(1, 2 * n2 + 1, 2):
        coords[nvb + i] = 0.5 * (coords[nvb + i - 1] + coords[nvb + i + 1])
    for j in range(1, n2 + 1):                            # top rows
        for i in range(nt):
            k = nvb + i + nt * j
            if j == n2:
                coords[k] = i / (2 * n2), 1.0
            else:
                coords[k] = gt[i + nt * j] + (x0, y0)

    def b(i, j):
        return i + (n2 + 1) * j

    def t(i, j):
        return nvb + i + nt * j

    regions = [[b(i, j), b(i + 1, j), b(i + 1, j + 1), b(i, j + 1)]
               for j in range(nx - 1) for i in range(n2)]
    regions += [[b(i, nx - 1), b(i + 1, nx - 1), t(2 * i + 2, 0),
                 t(2 * i + 1, 0), t(2 * i, 0)] for i in range(n2)]
    regions += [[t(i, j), t(i + 1, j), t(i + 1, j + 1), t(i, j + 1)]
                for j in range(n2) for i in range(2 * n2)]
    return build_mesh2d(coords, regions,
                        name=f"DoubleQuad-{600 + cmap}-{nx}x{nx}")


# ----------------------------------------------------------------------
# non-convex octagons (8xx)
# ----------------------------------------------------------------------

class _OctoShift:
    """Midpoint displacement of the octagonal meshes (``OctoMap``)."""

    def __init__(self, nx, ny, omap, wx, wy, rng):
        if omap not in (0, 1, 2, 3):
            raise ValueError("the octagon map must be 0, 1, 2 or 3")
        self.dx, self.dy = 1.0 / nx, 1.0 / ny
        self.omap, self.wx, self.wy, self.rng = omap, wx, wy, rng
        self.si = self.sj = 1.0

    def change_sign(self, variant):
        if variant == 1:
            self.si = -self.si
        elif variant == 2:
            self.sj = -self.sj

    def move(self, x, y, shift_x, shift_y):
        m = self.omap
        if m == 1:
            return (x + self.si * 0.5 * self.dx * self.wx,
                    y + self.sj * 0.5 * self.dy * self.wy)
        if m == 2:
            return (x + self.wx * self.rng.uniform(-self.dx / 2,
                                                   self.dx / 2),
                    y + self.wy * self.rng.uniform(-self.dy / 2,
                                                   self.dy / 2))
        if m == 3:
            return (x + self.si * 0.5 * self.dx * self.wx * shift_x,
                    y + self.sj * 0.5 * self.dy * self.wy * shift_y)
        return x, y


def _octo_mesh(nx, ny, variant, omap, wx, wy, seed, map_corners):
    ny = nx if ny is None else ny
    if variant not in (0, 1, 2):
        raise ValueError("the variant must be 0, 1 or 2")
    rng = np.random.default_rng(seed)
    if map_corners:
        octo = _OctoShift(nx, ny, omap, wx / 2, wy / 2, rng)
    else:
        octo = _OctoShift(nx, ny, omap, wx, wy, rng)
    dx, dy = 1.0 / nx, 1.0 / ny
    nvh = (nx + 1) * (ny + 1)
    nvv = nvh + nx * (ny + 1)
    nv = nvv + (nx + 1) * ny
    coords = np.empty((nv, 2))
    for i in range(nx + 1):                         # cell corners
        for j in range(ny + 1):
            x, y = dx * i, dy * j
            if map_corners and 0 < i < nx and 0 < j < ny:
                (x,), (y,) = map_points([x], [y], omap, wx, wy, nx, ny,
                                        rng)
            coords[i + (nx + 1) * j] = x, y
    for j in range(ny + 1):                         # horizontal faces
        octo.change_sign(variant)
        for i in range(nx):
            x, y = dx * (i + 0.5), dy * j
            if 0 < j < ny:
                x, y = octo.move(x, y, False, True)
            coords[nvh + i + nx * j] = x, y
    for i in range(nx + 1):                         # vertical faces
        octo.change_sign(variant)
        for j in range(ny):
            x, y = dx * i, dy * (j + 0.5)
            if 0 < i < nx:
                x, y = octo.move(x, y, True, False)
            coords[nvv + j + ny * i] = x, y

    def c(i, j):
        return i + (nx + 1) * j

    def h(i, j):
        return nvh + i + nx * j

    def v(i, j):
        return nvv + j + ny * i

    regions = [[c(i, j), h(i, j), c(i + 1, j), v(i + 1, j),
                c(i + 1, j + 1), h(i, j + 1), c(i, j + 1), v(i, j)]
               for j in range(ny) for i in range(nx)]
    flag = 800 + 10 * variant + omap
    return build_mesh2d(coords, regions,
                        name=f"Non-Convex Octo-{flag}-{nx}x{ny}")


def nonconvex_octo_mesh(nx: int, ny: int | None = None, variant: int = 0,
                        omap: int = 0, wx: float = 0.0, wy: float = 0.0,
                        seed: int | None = 2) -> Mesh2D:
    """Octagonal cells with displaced edge midpoints (flag ``8vo``).

    Every cell of an ``nx x ny`` grid becomes an octagon whose extra
    vertices are the midpoints of its sides. The interior midpoints are
    moved by the octagon map ``omap`` with half the parameters
    ``wx/2``, ``wy/2``: 0, not moved; 1, shifted by
    ``(+-wx dx/4, +-wy dy/4)``; 2, moved at random; 3, shifted across
    the side only. The sign of the shift is flipped before every row of
    midpoints according to ``variant``: 0, never; 1, the x sign; 2, the
    y sign. The interior cell corners are moved by the coordinate map
    with the same number (map 3 is the affine shear). With a positive
    shift the octagons are non-convex.

    Returns
    -------
    Mesh2D
        ``nx*ny`` octagons, named
        ``Non-Convex Octo-<800+10*variant+omap>-<nx>x<ny>``.
    """
    return _octo_mesh(nx, ny, variant, omap, wx, wy, seed, True)


def nonconvex_nonrandom_octo_mesh(nx: int, ny: int | None = None,
                                  variant: int = 0, omap: int = 0,
                                  wx: float = 0.0, wy: float = 0.0,
                                  seed: int | None = 2) -> Mesh2D:
    """Octagonal cells on a fixed Cartesian grid of corners.

    As :func:`nonconvex_octo_mesh`, but the cell corners are not moved
    and the octagon map uses the full parameters ``wx``, ``wy``.
    """
    return _octo_mesh(nx, ny, variant, omap, wx, wy, seed, False)


# ----------------------------------------------------------------------
# quadrilaterals with a hole
# ----------------------------------------------------------------------

def hole_quad_mesh(nx: int, ny: int | None = None, cmap: int = 0,
                   wx: float = 0.0, wy: float = 0.0,
                   seed: int | None = 2,
                   hole: float | None = None) -> Mesh2D:
    """Quadrilateral mesh of the unit square with a central square hole.

    By default the hole is made of the ``2 x 2`` central cells, as in
    the C++ code, so that it shrinks under refinement. With ``hole =
    side`` the hole is the central square of the given side, which must
    be a whole number of cells in both directions. The vertices are
    numbered with ``i`` in the outer loop; their flags are 1 on the
    outer boundary, 2 on the boundary of the hole and 0 elsewhere.

    Parameters
    ----------
    nx, ny : int
        Number of cells along x and y.
    cmap, wx, wy, seed
        Coordinate map and its parameters (the map moves every vertex
        that is not on the outer boundary).
    hole : float, optional
        Side of a fixed-size hole, ``0 < hole < 1``.

    Returns
    -------
    Mesh2D
        Named ``Hole-Quad-<100+cmap>-<nx>x<ny>``.
    """
    ny = nx if ny is None else ny
    if hole is None:
        i0, i1, j0, j1 = nx // 2 - 1, nx // 2 + 1, ny // 2 - 1, ny // 2 + 1
        if i0 < 0 or j0 < 0:
            raise ValueError("the default hole needs nx >= 2 and ny >= 2")
    else:
        if not 0.0 < hole < 1.0:
            raise ValueError("the hole side must be in (0, 1)")
        ci, cj = (1 - hole) * nx / 2, (1 - hole) * ny / 2
        if abs(ci - round(ci)) > 1e-9 or abs(cj - round(cj)) > 1e-9:
            raise ValueError("the hole must be a whole number of cells "
                             "in both directions")
        i0, j0 = round(ci), round(cj)
        i1, j1 = nx - i0, ny - j0
        if i0 < 1 or j0 < 1 or i1 <= i0 or j1 <= j0:
            raise ValueError("the hole does not fit in the grid")
    grid = map_grid(nx, ny, cmap, wx, wy, seed)
    index = np.full((nx + 1, ny + 1), UNSET, dtype=np.int64)
    coords, flags = [], []
    for i in range(nx + 1):
        for j in range(ny + 1):
            if i0 < i < i1 and j0 < j < j1:
                continue
            index[i, j] = len(coords)
            coords.append(grid[i + (nx + 1) * j])
            f = 0
            if i in (0, nx) or j in (0, ny):
                f = 1
            if (i in (i0, i1) and j0 <= j <= j1) or \
                    (j in (j0, j1) and i0 <= i <= i1):
                f = 2
            flags.append(f)
    regions = [[int(index[i, j]), int(index[i + 1, j]),
                int(index[i + 1, j + 1]), int(index[i, j + 1])]
               for j in range(ny) for i in range(nx)
               if not (i0 <= i < i1 and j0 <= j < j1)]
    return build_mesh2d(np.array(coords), regions, fV=flags,
                        name=f"Hole-Quad-{100 + cmap}-{nx}x{ny}")


# ----------------------------------------------------------------------
# two skewed quadrilateral blocks
# ----------------------------------------------------------------------

def two_skewed_quads_mesh(nx: int, ny: int | None = None, wx: float = 0.5,
                          wy: float = 0.25, nlev: int = 0,
                          mesh_flag: int = 0) -> Mesh2D:
    """Two Cartesian blocks joined by a skewed strip.

    The left block is the unit square, the right block the unit square
    translated by ``(1 + wx, -wy)``; both have ``nx x ny`` cells. They
    are joined by a strip of ``2**nlev x ny`` cells whose horizontal
    sides are straight lines from ``(1, j/ny)`` to ``(1 + wx,
    j/ny - wy)``.

    Parameters
    ----------
    nx, ny : int
        Number of cells of each block.
    wx : float
        Width of the strip, ``wx > 0``.
    wy : float
        Vertical offset of the right block.
    nlev : int, optional
        The strip has ``2**nlev`` columns of cells.
    mesh_flag : int, optional
        Only used in the name.

    Returns
    -------
    Mesh2D
        ``2*nx*ny + 2**nlev * ny`` quadrilaterals, named
        ``Two Skewed Quads-<100+mesh_flag>-<nx>x<ny> [<wx>,<wy>]``.

    Notes
    -----
    The C++ code lists the cells clockwise and, in the two blocks, mixes
    two vertex numberings, which agree only for ``nx = ny``; it also
    allocates more vertices than it uses when ``nlev > 0``. This port
    keeps the vertex numbering of the C++ code and lists every cell
    counterclockwise.
    """
    ny = nx if ny is None else ny
    if wx <= 0.0:
        raise ValueError("two_skewed_quads_mesh needs wx > 0")
    mx = 2 ** nlev
    coords, idx = [], {}
    for block, (ox, oy) in enumerate(((0.0, 0.0), (1.0 + wx, -wy))):
        for i in range(nx + 1):
            for j in range(ny + 1):
                idx[block * (nx + 1) + i, j] = len(coords)
                coords.append((ox + i / nx, oy + j / ny))
    for i in range(1, mx):                          # strip vertices
        xi = 1.0 + wx / mx * i
        for j in range(ny + 1):
            t0 = j / ny
            idx[i + 2 * (nx + 1) - 1, j] = len(coords)
            coords.append((xi, t0 - wy * (xi - 1.0) / wx))
    regions = []
    for block in (0, 1):
        o = block * (nx + 1)
        regions += [[idx[o + i, j], idx[o + i + 1, j],
                     idx[o + i + 1, j + 1], idx[o + i, j + 1]]
                    for j in range(ny) for i in range(nx)]
    for j in range(ny):
        for i in range(mx):
            if nlev == 0:
                i0, ip = i + nx, i + nx + 1
            elif i == 0:
                i0, ip = i + nx, i + 2 * (nx + 1)
            elif i < mx - 1:
                i0, ip = i - 1 + 2 * (nx + 1), i + 2 * (nx + 1)
            else:
                i0, ip = i - 1 + 2 * (nx + 1), nx + 1
            regions.append([idx[i0, j], idx[ip, j], idx[ip, j + 1],
                            idx[i0, j + 1]])
    name = (f"Two Skewed Quads-{100 + mesh_flag}-{nx}x{ny} "
            f"[{wx:4.2f},{wy:4.2f}]")
    return build_mesh2d(np.array(coords), regions, name=name)


# ----------------------------------------------------------------------
# composite domains by reflection
# ----------------------------------------------------------------------

def _close(a, b):
    return abs(a - b) < _EPS


def _remap(coords, fixed, cmap, wx, wy, nx, ny, seed):
    if cmap == 0:
        return coords
    rng = np.random.default_rng(seed)
    out = coords.copy()
    free = ~fixed
    x, y = map_points(coords[free, 0], coords[free, 1], cmap, wx, wy,
                      nx, ny, rng)
    out[free, 0], out[free, 1] = x, y
    return out


def _check_base(base):
    if not np.allclose(base.bbox(), (0.0, 0.0, 1.0, 1.0)):
        raise ValueError("the base mesh must cover the unit square")


def lshaped_domain_mesh(base: Mesh2D, cmap: int = 0, wx: float = 0.0,
                        wy: float = 0.0, nx: int | None = None,
                        ny: int | None = None,
                        seed: int | None = 2) -> Mesh2D:
    """Mesh of the L-shaped domain built from a mesh of the unit square.

    The domain is ``(-1, 1)^2`` minus ``[0, 1] x [-1, 0]``. It is the
    union of the base mesh, its reflection across the side ``x = 0``
    and its reflection across the origin. The cells of each copy are
    listed together (base, reflected, point-reflected), and the flags
    of the base mesh are copied. If ``cmap`` is not 0, the coordinate
    map moves every vertex that does not lie on the lines ``x = -1``,
    ``x = 1``, ``y = -1``, ``y = 1``, on the segment of ``y = 0`` with
    ``0 <= x <= 1`` or on the segment of ``x = 0`` with
    ``-1 <= y <= 1``, as in the C++ code.

    Parameters
    ----------
    base : Mesh2D
        Mesh of the unit square.
    cmap, wx, wy : optional
        Coordinate map (0, 1, 2, 3, 5, 6 or 8) and its parameters.
    nx, ny : int, optional
        Grid size used by the random map.
    seed : int or None, optional
        Seed of the random map.

    Returns
    -------
    Mesh2D
        ``3 * base.n_region()`` cells, named
        ``L-Shaped-domain-<base name>``.
    """
    _check_base(base)
    xy = base.coords
    nv = xy.shape[0]
    coords = [tuple(p) for p in xy]
    fv = list(base.fV)
    left = np.empty(nv, dtype=np.int64)
    for k, (x, y) in enumerate(xy):
        if _close(x, 0.0):
            left[k] = k
        else:
            left[k] = len(coords)
            coords.append((-x, y))
            fv.append(base.fV[k])
    orig = np.empty(nv, dtype=np.int64)
    for k, (x, y) in enumerate(xy):
        if _close(y, 0.0):
            orig[k] = left[k]
        elif _close(x, 0.0):
            orig[k] = len(coords)
            coords.append((0.0, -y))
            fv.append(base.fV[k])
        else:
            orig[k] = len(coords)
            coords.append((-x, -y))
            fv.append(base.fV[k])
    regions, fr = [], []
    for r in range(base.n_region()):
        vs = base.get_regn_vrtx(r)
        regions += [vs.tolist(), left[vs[::-1]].tolist(), orig[vs].tolist()]
        fr += [base.get_fR(r)] * 3
    coords = np.array(coords)
    x, y = coords[:, 0], coords[:, 1]
    fixed = (np.isclose(np.abs(x), 1.0, atol=_EPS)
             | np.isclose(np.abs(y), 1.0, atol=_EPS)
             | (np.isclose(y, 0.0, atol=_EPS) & (x >= -_EPS))
             | np.isclose(x, 0.0, atol=_EPS))
    coords = _remap(coords, fixed, cmap, wx, wy, nx, ny, seed)
    return build_mesh2d(coords, regions, fV=fv, fR=fr,
                        name=f"L-Shaped-domain-{base.get_mesh_name()}")


def four_quads_domain_mesh(base: Mesh2D, cmap: int = 0, wx: float = 0.0,
                           wy: float = 0.0, nx: int | None = None,
                           ny: int | None = None,
                           seed: int | None = 2) -> Mesh2D:
    """Mesh of ``(-1, 1)^2`` built from a mesh of the unit square.

    The domain is the union of the base mesh and its reflections across
    ``x = 0``, across ``y = 0`` and across the origin. The cells of each
    copy are listed together (base, left, bottom, point-reflected) and
    the flags of the base mesh are copied. If ``cmap`` is not 0, the
    coordinate map moves every vertex that does not lie on the boundary
    or on the two axes, as in the C++ code.

    Returns
    -------
    Mesh2D
        ``4 * base.n_region()`` cells, named
        ``FourQuads-domain-<base name>``.
    """
    _check_base(base)
    xy = base.coords
    nv = xy.shape[0]
    coords = [tuple(p) for p in xy]
    fv = list(base.fV)

    def reflect(on_axis, image):
        out = np.empty(nv, dtype=np.int64)
        for k, (x, y) in enumerate(xy):
            if on_axis(x, y):
                out[k] = k
            else:
                out[k] = len(coords)
                coords.append(image(x, y))
                fv.append(base.fV[k])
        return out

    left = reflect(lambda x, y: _close(x, 0.0), lambda x, y: (-x, y))
    bottom = reflect(lambda x, y: _close(y, 0.0), lambda x, y: (x, -y))
    orig = np.empty(nv, dtype=np.int64)
    for k, (x, y) in enumerate(xy):
        if _close(y, 0.0):
            orig[k] = left[k]
        elif _close(x, 0.0):
            orig[k] = bottom[k]
        else:
            orig[k] = len(coords)
            coords.append((-x, -y))
            fv.append(base.fV[k])
    regions, fr = [], []
    for r in range(base.n_region()):
        vs = base.get_regn_vrtx(r)
        regions += [vs.tolist(), left[vs[::-1]].tolist(),
                    bottom[vs[::-1]].tolist(), orig[vs].tolist()]
        fr += [base.get_fR(r)] * 4
    coords = np.array(coords)
    x, y = coords[:, 0], coords[:, 1]
    fixed = (np.isclose(np.abs(x), 1.0, atol=_EPS)
             | np.isclose(np.abs(y), 1.0, atol=_EPS)
             | np.isclose(x, 0.0, atol=_EPS)
             | np.isclose(y, 0.0, atol=_EPS))
    coords = _remap(coords, fixed, cmap, wx, wy, nx, ny, seed)
    return build_mesh2d(coords, regions, fV=fv, fR=fr,
                        name=f"FourQuads-domain-{base.get_mesh_name()}")


__all__ = [
    "double_quad_mesh",
    "four_quads_domain_mesh",
    "hole_quad_mesh",
    "lshape_cells_mesh",
    "lshaped_domain_mesh",
    "nonconvex_nonrandom_octo_mesh",
    "nonconvex_octo_mesh",
    "rotated_tria_mesh",
    "two_skewed_quads_mesh",
]
