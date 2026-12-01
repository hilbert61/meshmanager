import numpy as np
import pytest

from meshmanager import UNSET, check_mesh2d, euler_characteristic
from meshmanager.generators import (
    builtin_mesh,
    double_quad_mesh,
    four_quads_domain_mesh,
    hole_quad_mesh,
    lshape_cells_mesh,
    lshaped_domain_mesh,
    map_points,
    nonconvex_nonrandom_octo_mesh,
    nonconvex_octo_mesh,
    quad_mesh,
    rotated_tria_mesh,
    tria_mesh,
    two_skewed_quads_mesh,
)


def valid(m, area, euler=1):
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == euler
    assert np.all(m.regn_area_array > 0.0)
    assert m.regn_area_array.sum() == pytest.approx(area)


def n_reflex(m, r):
    """Number of reflex vertices of region r."""
    p = m.coords[m.get_regn_vrtx(r)]
    a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
    cross = b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]
    return int(np.sum(cross < -1e-14))


@pytest.mark.parametrize(("nx", "ny", "cmap", "w"), [
    (1, 1, 0, 0.0), (3, 2, 0, 0.0), (2, 2, 1, 0.05), (4, 4, 4, 0.25),
    (3, 3, 2, 0.6)])
def test_lshape_cells_mesh(nx, ny, cmap, w):
    m = lshape_cells_mesh(nx, ny, cmap, w, 2 * w)
    valid(m, 1.0)
    assert m.n_vertex() == 5 * nx * ny + 3 * nx + ny + 1
    assert m.n_region() == 2 * nx * ny
    assert np.all(m.regn_vrtx_csr.lengths() == 7)
    assert m.get_mesh_name() == f"LShape-{cmap}-{nx}x{ny}"
    if cmap == 0:
        assert all(n_reflex(m, r) == 1 for r in range(m.n_region()))
        assert m.coords[m.get_regn_vrtx(0)] == pytest.approx(np.array(
            [[0, 0], [1 / (3 * nx), 0], [2 / (3 * nx), 0],
             [2 / (3 * nx), 1 / (2 * ny)], [1 / (3 * nx), 1 / (2 * ny)],
             [1 / (3 * nx), 1 / ny], [0, 1 / ny]]))


@pytest.mark.parametrize("nd", [1, 2, 4, 5])
def test_rotated_tria_mesh(nd):
    m = rotated_tria_mesh(nd)
    valid(m, 1.0)
    assert m.n_vertex() == (nd + 1) ** 2 + nd * (nd + 2)
    assert m.n_region() == nd * (4 * nd + 2)
    assert np.all(m.regn_vrtx_csr.lengths() == 3)
    assert m.get_mesh_name() == f"Rotated-Mesh-500-{nd}x{nd}"


@pytest.mark.parametrize(("nx", "cmap", "w"), [
    (1, 0, 0.0), (2, 0, 0.0), (3, 1, 0.05), (2, 2, 0.5)])
def test_double_quad_mesh(nx, cmap, w):
    m = double_quad_mesh(nx, cmap, w, w)
    valid(m, 1.0)
    assert m.n_vertex() == (2 * nx + 1) * (5 * nx + 1)
    assert m.n_region() == 10 * nx ** 2
    sizes = m.regn_vrtx_csr.lengths()
    assert np.count_nonzero(sizes == 5) == 2 * nx
    assert np.count_nonzero(sizes == 4) == 10 * nx ** 2 - 2 * nx
    # interface at y = 1/2, top side at y = 1
    for r in np.nonzero(sizes == 5)[0]:
        p = m.coords[m.get_regn_vrtx(r)]
        assert p[2:, 1] == pytest.approx([0.5, 0.5, 0.5])
        assert p[3] == pytest.approx((p[2] + p[4]) / 2)   # hanging node
    assert m.get_mesh_name() == f"DoubleQuad-{600 + cmap}-{nx}x{nx}"


OCTO = [(v, o, w) for v in (0, 1, 2)
        for o, w in ((0, 0.0), (1, 0.1), (2, 0.6), (3, 0.6))]


@pytest.mark.parametrize(("variant", "omap", "w"), OCTO)
@pytest.mark.parametrize("fn", [nonconvex_octo_mesh,
                                nonconvex_nonrandom_octo_mesh])
def test_octo_meshes(fn, variant, omap, w):
    nx, ny = 4, 3
    m = fn(nx, ny, variant, omap, w, w)
    valid(m, 1.0)
    assert m.n_vertex() == (nx + 1) * (ny + 1) + nx * (ny + 1) + \
        (nx + 1) * ny
    assert m.n_region() == nx * ny
    assert np.all(m.regn_vrtx_csr.lengths() == 8)
    assert m.get_mesh_name() == \
        f"Non-Convex Octo-{800 + 10 * variant + omap}-{nx}x{ny}"


def test_octo_meshes_are_nonconvex():
    # shift of all midpoints in the same direction: every cell except
    # the bottom-left one has an inward (reflex) midpoint
    m = nonconvex_nonrandom_octo_mesh(4, 4, 0, 3, 0.5, 0.5)
    reflex = [n_reflex(m, r) for r in range(m.n_region())]
    assert reflex[0] == 0 and all(k > 0 for k in reflex[1:])
    # alternating sign (variant 1): the vertical midpoints alternate
    m = nonconvex_nonrandom_octo_mesh(4, 4, 1, 3, 0.5, 0.0)
    x = [m.coords[m.get_regn_vrtx(r)[3], 0] for r in (0, 1, 2)]
    assert x[0] - 0.25 == pytest.approx(-(x[1] - 0.5))
    with pytest.raises(ValueError, match="variant"):
        nonconvex_octo_mesh(2, 2, 3)
    with pytest.raises(ValueError, match="octagon map"):
        nonconvex_octo_mesh(2, 2, 0, 5)


@pytest.mark.parametrize(("nx", "ny"), [(4, 4), (6, 6), (5, 7)])
def test_hole_quad_mesh_default(nx, ny):
    m = hole_quad_mesh(nx, ny)
    valid(m, 1.0 - 4.0 / (nx * ny), euler=0)
    assert m.n_region() == nx * ny - 4
    fv = m.fV
    assert np.count_nonzero(fv == 2) == 8              # 2x2-cell hole
    assert np.count_nonzero(fv == 1) == 2 * (nx + ny)
    assert np.all(fv[m.bnd_vrtx_list] > 0)             # all boundaries
    assert m.get_mesh_name() == f"Hole-Quad-100-{nx}x{ny}"


@pytest.mark.parametrize(("n", "side"), [(8, 0.5), (10, 0.2), (12, 0.5)])
def test_hole_quad_mesh_fixed_size(n, side):
    m = hole_quad_mesh(n, hole=side)
    valid(m, 1.0 - side ** 2, euler=0)
    holes = m.coords[m.fV == 2]
    assert holes.min() == pytest.approx((1 - side) / 2)
    assert holes.max() == pytest.approx((1 + side) / 2)


def test_hole_quad_mesh_errors():
    with pytest.raises(ValueError, match="whole number of cells"):
        hole_quad_mesh(7, hole=0.5)
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        hole_quad_mesh(8, hole=1.0)
    with pytest.raises(ValueError, match="nx >= 2"):
        hole_quad_mesh(1)


@pytest.mark.parametrize(("nx", "ny", "nlev"), [(3, 3, 0), (2, 4, 2),
                                                (4, 2, 1)])
def test_two_skewed_quads_mesh(nx, ny, nlev):
    wx, wy = 0.5, 0.25
    m = two_skewed_quads_mesh(nx, ny, wx, wy, nlev)
    valid(m, 2.0 + wx)
    assert m.n_region() == 2 * nx * ny + 2 ** nlev * ny
    assert m.n_vertex() == 2 * (nx + 1) * (ny + 1) + \
        (2 ** nlev - 1) * (ny + 1)
    assert m.bbox() == pytest.approx((0.0, -wy, 2.0 + wx, 1.0))
    assert m.get_mesh_name() == \
        f"Two Skewed Quads-100-{nx}x{ny} [0.50,0.25]"
    with pytest.raises(ValueError, match="wx > 0"):
        two_skewed_quads_mesh(2, 2, 0.0)


def flagged(base):
    for r in range(base.n_region()):
        base.set_fR(r, r)
    base.set_fV(0, 7)
    return base


@pytest.mark.parametrize("base", [lambda: quad_mesh(4),
                                  lambda: tria_mesh(3, 4, topology=2)])
def test_lshaped_domain_mesh(base):
    b = flagged(base())
    m = lshaped_domain_mesh(b)
    valid(m, 3.0)
    assert m.n_region() == 3 * b.n_region()
    assert m.bbox() == pytest.approx((-1, -1, 1, 1))
    # the quadrant x > 0, y < 0 is empty
    assert not np.any((m.regn_coords_array[:, 0] > 0)
                      & (m.regn_coords_array[:, 1] < 0))
    assert m.fR.tolist() == np.repeat(b.fR, 3).tolist()
    assert m.get_fV(0) == 7
    assert m.get_mesh_name() == f"L-Shaped-domain-{b.get_mesh_name()}"


@pytest.mark.parametrize("base", [lambda: quad_mesh(4),
                                  lambda: tria_mesh(3, 4, topology=1)])
def test_four_quads_domain_mesh(base):
    b = flagged(base())
    m = four_quads_domain_mesh(b)
    valid(m, 4.0)
    assert m.n_region() == 4 * b.n_region()
    assert m.bbox() == pytest.approx((-1, -1, 1, 1))
    # symmetric under the reflections
    c = m.regn_coords_array
    for sx, sy in ((-1, 1), (1, -1), (-1, -1)):
        mirrored = np.sort((c * (sx, sy)).round(12), axis=0)
        assert mirrored == pytest.approx(np.sort(c.round(12), axis=0))
    assert m.fR.tolist() == np.repeat(b.fR, 4).tolist()


def test_domain_remap():
    b = quad_mesh(4)
    m = lshaped_domain_mesh(b, cmap=1, wx=0.05, wy=0.05)
    valid(m, 3.0)
    # interior vertices off the fixed lines are moved, the others not
    ref = lshaped_domain_mesh(b)
    moved = np.any(np.abs(m.coords - ref.coords) > 1e-14, axis=1)
    x, y = ref.coords[:, 0], ref.coords[:, 1]
    assert not np.any(moved & ((np.abs(x) == 1) | (np.abs(y) == 1)
                               | (x == 0)))
    assert np.any(moved)
    m = four_quads_domain_mesh(b, cmap=2, wx=0.5, wy=0.5, nx=4, ny=4)
    valid(m, 4.0)
    with pytest.raises(ValueError, match="needs nx, ny and rng"):
        four_quads_domain_mesh(b, cmap=2, wx=0.5, wy=0.5)
    with pytest.raises(ValueError, match="not available for points"):
        lshaped_domain_mesh(b, cmap=4)
    with pytest.raises(ValueError, match="unit square"):
        lshaped_domain_mesh(quad_mesh(2).change_bbox(0, 0, 2, 1))


def test_map_points():
    x, y = np.array([0.25, 0.5]), np.array([0.25, 0.75])
    assert map_points(x, y)[0].tolist() == x.tolist()
    s, t = map_points(x, y, 3, 0.5, 0.2)
    assert s.tolist() == pytest.approx([0.375, 0.875])
    assert t.tolist() == pytest.approx([0.3, 0.85])
    s, t = map_points(x, y, 8, 0.2, 0.4)
    assert t[0] == pytest.approx(0.2 + 0.25 * 0.8 + (0.25 * 0.6 - 0.4)
                                 * 0.25)
    with pytest.raises(ValueError, match="map 5"):
        map_points(x, y, 5, 10.0, 0.0)


@pytest.mark.parametrize(("flag", "name"), [
    (300, "LShape-0-4x4"), (302, "LShape-2-4x4"),
    (500, "Rotated-Mesh-500-4x4"), (601, "DoubleQuad-601-4x4"),
    (813, "Non-Convex Octo-813-4x4")])
def test_builtin_mesh_special(flag, name):
    m = builtin_mesh(flag, 4, 4, 0.05, 0.05)
    assert m.get_mesh_name() == name
    assert check_mesh2d(m) == []


def test_unset_flags_by_default():
    assert np.all(lshape_cells_mesh(2).fR == UNSET)
