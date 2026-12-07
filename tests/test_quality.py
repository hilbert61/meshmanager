import numpy as np
import pytest
from meshes2d import hanging_node, l_shaped_cell
from scipy.optimize import linprog

from meshmanager import build_mesh2d
from meshmanager.generators import (
    builtin_mesh,
    nonconvex_nonrandom_octo_mesh,
    quad_mesh,
    voronoi_mesh,
)
from meshmanager.quality import (
    MeshQuality,
    kernel_polygon,
    mesh_quality,
    polygon_quality,
    straight_sides,
)
from meshmanager.refine import refine_by_quads


def shoelace(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * (x @ np.roll(y, -1) - np.roll(x, -1) @ y)


def regular(n, r=1.0):
    t = 2.0 * np.pi * np.arange(n) / n
    return r * np.column_stack((np.cos(t), np.sin(t)))


def lp_depth(p):
    """Largest t such that a point lies at distance t inside every edge
    line; the kernel is nonempty iff t > 0 (independent oracle)."""
    a_ub, b_ub = [], []
    for k in range(len(p)):
        a, t = p[k], p[(k + 1) % len(p)] - p[k]
        nrm = np.array([-t[1], t[0]]) / np.hypot(*t)
        a_ub.append([-nrm[0], -nrm[1], 1.0])
        b_ub.append(-nrm @ a)
    res = linprog([0.0, 0.0, -1.0], A_ub=a_ub, b_ub=b_ub,
                  bounds=[(None, None)] * 2 + [(None, 1.0)])
    return -res.fun


CROSS = np.array([(1, 0), (2, 0), (2, 1), (3, 1), (3, 2), (2, 2), (2, 3),
                  (1, 3), (1, 2), (0, 2), (0, 1), (1, 1)], dtype=float)
SLOT = np.array([(0, 0), (3, 0), (3, 1), (1, 1), (1, 2), (3, 2), (3, 3),
                 (0, 3)], dtype=float)


# ----------------------------------------------------------------------
# kernel
# ----------------------------------------------------------------------

def test_kernel_of_convex_polygon_is_the_polygon():
    p = regular(7)
    assert shoelace(kernel_polygon(p)) == pytest.approx(shoelace(p))


def test_kernel_of_l_shape_is_unit_square():
    coords, regions = l_shaped_cell()
    k = kernel_polygon(coords[regions[0]])
    assert shoelace(k) == pytest.approx(1.0)
    assert k.min(axis=0) == pytest.approx([0.0, 0.0])
    assert k.max(axis=0) == pytest.approx([1.0, 1.0])


def test_kernel_of_cross_is_central_square():
    k = kernel_polygon(CROSS)
    assert shoelace(k) == pytest.approx(1.0)
    assert k.min(axis=0) == pytest.approx([1.0, 1.0])


def test_kernel_of_slotted_square_is_empty():
    assert kernel_polygon(SLOT).shape == (0, 2)
    assert lp_depth(SLOT) < 0.0


def test_kernel_with_collinear_edges():
    p = np.array([(0, 0), (0.5, 0), (1, 0), (1, 1), (0, 1)], dtype=float)
    assert shoelace(kernel_polygon(p)) == pytest.approx(1.0)


# ----------------------------------------------------------------------
# straight sides
# ----------------------------------------------------------------------

def test_straight_sides_without_hanging_nodes():
    assert straight_sides(regular(5)) == [[0], [1], [2], [3], [4]]


def test_straight_sides_with_hanging_nodes():
    p = np.array([(0, 0), (0.5, 0), (1, 0), (1, 1 / 3), (1, 1),
                  (0, 1)], dtype=float)
    assert straight_sides(p) == [[0, 1], [2, 3], [4], [5]]


def test_straight_sides_start_at_a_corner():
    # vertex 0 is a hanging node: the first side starts at vertex 1
    p = np.array([(0.5, 0), (1, 0), (1, 1), (0, 1), (0, 0)], dtype=float)
    assert straight_sides(p) == [[1], [2], [3], [4, 0]]


def test_reflex_vertex_is_a_corner():
    coords, regions = l_shaped_cell()
    assert len(straight_sides(coords[regions[0]])) == 6


# ----------------------------------------------------------------------
# polygon scores
# ----------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 4, 5, 6, 8, 12])
def test_regular_polygons(n):
    p = regular(n)
    area = 0.5 * n * np.sin(2.0 * np.pi / n)
    side = 2.0 * np.sin(np.pi / n)
    diam = 2.0 if n % 2 == 0 else 2.0 * np.sin(np.pi * (n // 2) / n)
    rho1, rho2, rho3, rho4, rho = polygon_quality(p)
    assert rho1 == 1.0 and rho4 == 1.0
    assert rho2 == pytest.approx(min(np.sqrt(area), side) / diam)
    assert rho3 == pytest.approx(3.0 / n)
    assert rho == pytest.approx(np.sqrt((rho2 + rho3 + 1.0) / 3.0))


def test_equilateral_triangle_is_below_one():
    # rho2 = sqrt(sqrt(3)/4), so rho = 0.941..., not 1
    rho = polygon_quality(regular(3))[4]
    assert rho == pytest.approx(np.sqrt((3.0 ** 0.25 / 2.0 + 2.0) / 3.0))
    assert rho < 0.95


def test_scale_and_rotation_invariance():
    p = np.array([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], float)
    c, s = np.cos(0.7), np.sin(0.7)
    q = 3.5 * p @ np.array([[c, s], [-s, c]]) + [10.0, -4.0]
    assert polygon_quality(q) == pytest.approx(polygon_quality(p))


def test_l_shape_scores():
    coords, regions = l_shaped_cell()
    rho1, rho2, rho3, rho4, rho = polygon_quality(coords[regions[0]])
    assert rho1 == pytest.approx(1.0 / 3.0)
    assert rho2 == pytest.approx(1.0 / np.sqrt(8.0))
    assert rho3 == pytest.approx(0.5)
    assert rho4 == 1.0


def test_cross_scores():
    rho1 = polygon_quality(CROSS)[0]
    assert rho1 == pytest.approx(0.2)


def test_not_star_shaped_gives_zero():
    rho1, *_, rho = polygon_quality(SLOT)
    assert rho1 == 0.0 and rho == 0.0


@pytest.mark.parametrize("t", [0.5, 1.0 / 3.0, 0.1])
def test_hanging_node_ratio(t):
    p = np.array([(0, 0), (1, 0), (1, t), (1, 1), (0, 1)], dtype=float)
    rho1, _, rho3, rho4, _ = polygon_quality(p)
    assert rho1 == 1.0
    assert rho3 == pytest.approx(0.6)
    assert rho4 == pytest.approx(min(t, 1 - t) / max(t, 1 - t))


def test_two_hanging_nodes_on_one_side():
    p = np.array([(0, 0), (1, 0), (1, 0.25), (1, 0.5), (1, 1), (0, 1)],
                 dtype=float)
    assert polygon_quality(p)[3] == pytest.approx(0.5)


def test_degenerating_rectangles():
    prev = 1.0
    for eps in (1.0, 0.5, 0.1, 0.01, 0.001):
        p = np.array([(0, 0), (1, 0), (1, eps), (0, eps)])
        rho2 = polygon_quality(p)[1]
        assert rho2 == pytest.approx(eps / np.hypot(1.0, eps))
        assert rho2 < prev or eps == 1.0
        prev = rho2


def test_degenerating_kernel():
    # an L-shape whose arm thickness d -> 0: kernel d^2, area 4d - d^2
    for d in (0.5, 0.1, 0.01):
        p = np.array([(0, 0), (2, 0), (2, d), (d, d), (d, 2), (0, 2)])
        assert polygon_quality(p)[0] == pytest.approx(d / (4.0 - d))


def test_clockwise_polygon_is_rejected():
    with pytest.raises(ValueError):
        polygon_quality(regular(4)[::-1])


def test_bad_shape_is_rejected():
    with pytest.raises(ValueError):
        polygon_quality([[0.0, 0.0], [1.0, 0.0]])


# ----------------------------------------------------------------------
# meshes
# ----------------------------------------------------------------------

def test_mesh_quality_with_hanging_node():
    coords, regions = hanging_node()
    q = mesh_quality(build_mesh2d(coords, regions))
    assert isinstance(q, MeshQuality)
    assert q.rho3 == pytest.approx([0.6, 0.75, 0.75])
    assert q.rho4 == pytest.approx([1.0, 1.0, 1.0])
    assert q.mean == pytest.approx(q.rho.mean())
    assert q.min == pytest.approx(q.rho.min())
    assert q.worst == 0
    with pytest.raises(ValueError):
        q.rho[0] = 0.0


def test_uniform_square_mesh():
    q = mesh_quality(quad_mesh(4))
    expected = polygon_quality([[0, 0], [1, 0], [1, 1], [0, 1]])[4]
    assert q.rho == pytest.approx(np.full(16, expected))


def chapter5_meshes(n):
    hang = quad_mesh(n)
    marked = [(r % n + r // n) % 2 == 0 for r in range(hang.n_region())]
    return {
        "voronoi": voronoi_mesh(n * n, seed=1, lloyd=20),
        "quads": builtin_mesh(102, n, wx=0.5, wy=0.5),
        "octagons": nonconvex_nonrandom_octo_mesh(
            n, variant=1, omap=1, wx=0.75, wy=0.75),
        "hanging": refine_by_quads(hang, marked)[0],
    }


@pytest.mark.parametrize("n", [4, 8])
def test_chapter5_families(n):
    meshes = chapter5_meshes(n)
    qs = {name: mesh_quality(m) for name, m in meshes.items()}
    for q in qs.values():
        for a in (q.rho1, q.rho2, q.rho3, q.rho4, q.rho):
            assert np.all((a >= 0.0) & (a <= 1.0))
    # convex families
    for name in ("voronoi", "quads", "hanging"):
        assert np.all(qs[name].rho1 == 1.0)
    # hanging nodes at the midpoints: equal edges on every side
    assert np.all(qs["hanging"].rho4 == 1.0)
    # refined cells are squares; unrefined cells carry up to four
    # hanging nodes (fewer along the domain boundary)
    rho3 = set(np.round(qs["hanging"].rho3, 12))
    assert rho3 <= {0.375, round(3 / 7, 12), 0.5, 0.75}
    # nonconvex octagons: some cells are not star-shaped
    assert np.any(qs["octagons"].rho1 == 0.0)
    assert qs["octagons"].mean < min(q.mean for name, q in qs.items()
                                     if name != "octagons")


def test_octagon_kernels_match_linear_program():
    m = chapter5_meshes(8)["octagons"]
    q = mesh_quality(m)
    csr, x = m.regn_vrtx_csr, m.coords
    for r in range(m.n_region()):
        p = x[csr.idx[csr.ptr[r]:csr.ptr[r + 1]]]
        assert (lp_depth(p) > 1e-12) == (q.rho1[r] > 0.0)
