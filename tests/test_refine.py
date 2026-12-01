import numpy as np
import pytest

from meshmanager import check_mesh2d, euler_characteristic
from meshmanager.generators import (
    nonconvex_octo_mesh,
    quad_mesh,
    regular_polygon_mesh,
    rotated_tria_mesh,
    tria_mesh,
    voronoi_mesh,
)
from meshmanager.refine import (
    refine_by_quads,
    refine_by_triangles,
    refine_polygonal,
    split_triangles,
)


def valid(m, area=1.0):
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == 1
    assert np.all(m.regn_area_array > 0.0)
    assert m.regn_area_array.sum() == pytest.approx(area)


def children_areas(old, new, parent):
    sums = np.bincount(parent, weights=new.regn_area_array,
                       minlength=old.n_region())
    assert sums == pytest.approx(old.regn_area_array, abs=1e-15)


def angles(p):
    a = []
    for k in range(3):
        u, w = p[k - 1] - p[k], p[(k + 1) % 3] - p[k]
        a.append(np.arccos(u @ w / np.linalg.norm(u) / np.linalg.norm(w)))
    return sorted(a)


def flagged(m):
    for v in range(m.n_vertex()):
        m.set_fV(v, 1000 + v)
    for f in range(m.n_face()):
        m.set_fF(f, 2000 + f)
    for r in range(m.n_region()):
        m.set_fR(r, 3000 + r)
    return m


# ---------------------------------------------------------------- split
@pytest.mark.parametrize("make", [lambda: tria_mesh(3, 2, topology=1),
                                  lambda: tria_mesh(3, topology=2),
                                  lambda: rotated_tria_mesh(3)])
def test_split_triangles(make):
    b = flagged(make())
    s, parent = split_triangles(b)
    valid(s)
    assert s.n_region() == 4 * b.n_region()
    assert s.n_vertex() == b.n_vertex() + b.n_face()
    assert np.array_equal(parent, np.repeat(np.arange(b.n_region()), 4))
    children_areas(b, s, parent)
    assert s.regn_area_array == pytest.approx(
        b.regn_area_array[parent] / 4)
    for r in range(s.n_region()):
        a = angles(s.coords[s.get_regn_vrtx(r)])
        a0 = angles(b.coords[b.get_regn_vrtx(int(parent[r]))])
        assert a == pytest.approx(a0)
    assert np.array_equal(s.fV, np.concatenate((b.fV, b.fF)))
    assert np.array_equal(s.fR, b.fR[parent])
    assert s.get_mesh_name() == f"Split-of-{b.get_mesh_name()}"
    s2, _ = split_triangles(s)
    valid(s2)
    assert s2.n_region() == 16 * b.n_region()


def test_split_triangles_rejects_quads():
    with pytest.raises(ValueError, match="triangles"):
        split_triangles(quad_mesh(2))


# ---------------------------------------------------------------- quads
def test_refine_by_quads_uniform_is_the_finer_grid():
    q, parent = refine_by_quads(quad_mesh(3), np.ones(9, dtype=bool))
    valid(q)
    ref = quad_mesh(6)
    assert (q.n_vertex(), q.n_face(), q.n_region()) == \
        (ref.n_vertex(), ref.n_face(), ref.n_region())
    assert q.regn_area_array == pytest.approx(1 / 36)
    assert np.array_equal(np.bincount(parent), np.full(9, 4))


def test_refine_by_quads_local_hanging_nodes():
    b = flagged(quad_mesh(3))
    q, parent = refine_by_quads(b, [4])
    valid(q)
    children_areas(b, q, parent)
    assert np.array_equal(parent, [0, 1, 2, 3, 4, 4, 4, 4, 5, 6, 7, 8])
    sizes = q.regn_vrtx_csr.lengths()
    for r in range(q.n_region()):
        expect = 5 if int(parent[r]) in (1, 3, 5, 7) else 4
        assert sizes[r] == expect
    # flags: midpoints take fF, centroid takes fR
    assert np.array_equal(q.fV[:16], b.fV)
    assert set(q.fV[16:20]) <= {2000 + f for f in range(b.n_face())}
    assert q.fV[20] == 3004
    assert np.array_equal(q.fR, b.fR[parent])


def test_refine_by_quads_voronoi():
    b = voronoi_mesh(25, seed=3, lloyd=2)
    q, parent = refine_by_quads(b, [0, 7, 12])
    valid(q)
    children_areas(b, q, parent)
    for r in (0, 7, 12):
        assert np.count_nonzero(parent == r) == \
            len(b.get_regn_vrtx(r))


# ------------------------------------------------------------ triangles
def test_refine_by_triangles():
    b = flagged(voronoi_mesh(25, seed=3, lloyd=2))
    t, parent = refine_by_triangles(b, [1, 2, 3])
    valid(t)
    children_areas(b, t, parent)
    assert t.n_vertex() == b.n_vertex() + 3
    assert t.n_bvertex() == b.n_bvertex()
    for r in range(t.n_region()):
        if int(parent[r]) in (1, 2, 3):
            assert len(t.get_regn_vrtx(r)) == 3
        else:   # unmarked regions are unchanged
            assert np.array_equal(t.get_regn_vrtx(r),
                                  b.get_regn_vrtx(int(parent[r])))
    assert np.array_equal(t.fV[-3:], [3001, 3002, 3003])
    t2, _ = refine_by_triangles(regular_polygon_mesh(6), [0])
    valid(t2, area=regular_polygon_mesh(6).regn_area_array.sum())
    assert t2.n_region() == 6


# ------------------------------------------------------------ polygonal
def test_refine_polygonal_uniform():
    b = quad_mesh(3)
    m, rl, vl, parent = refine_polygonal(b, np.ones(9, dtype=bool))
    valid(m)
    assert m.n_region() == 36 and np.all(rl == 1)
    assert m.regn_area_array == pytest.approx(1 / 36)
    assert np.array_equal(vl[:16], np.zeros(16))
    assert np.all(vl[16:] == 1)


def test_refine_polygonal_order_levels_and_flags():
    b = flagged(quad_mesh(3))
    m, rl, vl, parent = refine_polygonal(b, [4])
    valid(m)
    children_areas(b, m, parent)
    assert np.array_equal(parent, [4, 4, 4, 4, 0, 1, 2, 3, 5, 6, 7, 8])
    assert np.array_equal(rl, [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert vl[16] == 1 and np.all(vl[17:] == 1)
    assert m.fV[16] == 3004
    assert np.array_equal(m.fR, b.fR[parent])
    assert m.get_mesh_name() == f"Refined-of-{b.get_mesh_name()}"
    # the input mesh is not modified
    assert b.n_region() == 9


def test_refine_polygonal_reuses_hanging_nodes():
    m, rl, vl, parent = refine_polygonal(quad_mesh(3), [4])
    k = int(np.flatnonzero(parent == 5)[0])    # neighbour of cell 4
    assert len(m.get_regn_vrtx(k)) == 5         # with a hanging node
    m2, rl2, vl2, p2 = refine_polygonal(m, [k], rl, vl)
    valid(m2)
    children_areas(m, m2, p2)
    assert np.count_nonzero(p2 == k) == 4       # not 5
    # each sub-cell contains exactly one level-0 vertex of the input
    for r in np.flatnonzero(p2 == k):
        ids = m2.get_regn_vrtx(int(r))
        assert np.count_nonzero(vl2[ids] == 0) == 1
    # by contrast, refine_by_quads makes one child per vertex
    q, pq = refine_by_quads(m, [k])
    assert np.count_nonzero(pq == k) == 5


def test_refine_polygonal_corner_sequence():
    m, rl, vl = quad_mesh(2), None, None
    for it in range(5):
        c = int(np.argmin(np.linalg.norm(m.regn_coords_array, axis=1)))
        m, rl, vl, parent = refine_polygonal(m, [c], rl, vl)
        valid(m)
        assert rl.max() == it + 1
        assert len(vl) == m.n_vertex()
    corner = int(np.argmin(np.linalg.norm(m.regn_coords_array, axis=1)))
    assert m.get_regn_measure(corner) == pytest.approx(0.25 / 4 ** 5)


@pytest.mark.parametrize("make", [lambda: voronoi_mesh(30, seed=1),
                                  lambda: tria_mesh(3, topology=2),
                                  lambda: nonconvex_octo_mesh(2)])
def test_refine_polygonal_families(make):
    b = make()
    m, rl, vl, parent = refine_polygonal(b, np.arange(0, b.n_region(), 2))
    valid(m)
    children_areas(b, m, parent)


# --------------------------------------------------------------- errors
def test_errors():
    b = quad_mesh(2)
    with pytest.raises(ValueError, match="mask"):
        refine_by_quads(b, np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="indices"):
        refine_by_triangles(b, [4])
    with pytest.raises(ValueError, match="entry"):
        refine_polygonal(b, [0], regn_level=[0, 0])
    with pytest.raises(ValueError, match="levels"):
        lev = np.full(9, 5)
        lev[4] = 0
        refine_polygonal(quad_mesh(3), [4], regn_level=lev)


def test_nonconvex_cell_not_star_shaped():
    from meshmanager import build_mesh2d
    # a thin C-shaped cell whose centroid lies outside it
    p = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 2), (3, 2), (3, 3), (0, 3)]
    m = build_mesh2d(p, [list(range(8))])
    for f in (refine_by_quads, refine_by_triangles):
        with pytest.raises(ValueError, match="star-shaped"):
            f(m, [0])
