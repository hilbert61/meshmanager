import numpy as np
import pytest
from scipy.spatial import Delaunay

from meshmanager import (
    build_mesh2d,
    check_mesh2d,
    euler_characteristic,
)
from meshmanager.dual import clean_up_boundary_nodes, dual_mesh
from meshmanager.generators import (
    quad_mesh,
    rotated_tria_mesh,
    tria_mesh,
    voronoi_mesh,
)

VARIANTS = ("plain", "boundary_quads", "no_boundary_hanging")
BASES = {"quads": lambda: quad_mesh(4),
         "remapped": lambda: quad_mesh(5, cmap=1, wx=0.05, wy=0.05),
         "criss-cross": lambda: tria_mesh(3, 4, topology=2),
         "rotated": lambda: rotated_tria_mesh(3),
         "voronoi": lambda: voronoi_mesh(40, seed=4, lloyd=2)}


def valid(m, area=1.0):
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == 1
    assert np.all(m.regn_area_array > 0.0)
    assert m.regn_area_array.sum() == pytest.approx(area)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", BASES)
def test_dual_mesh(name, variant):
    b = BASES[name]()
    d = dual_mesh(b, variant)
    valid(d)
    assert d.get_mesh_name() == f"Dual-of-{b.get_mesh_name()}"
    four = sum(len(b.get_vrtx_face(int(v))) == 4 for v in b.bnd_vrtx_list)
    extra = four if variant == "boundary_quads" else 0
    assert d.n_region() == b.n_vertex() + extra
    nv = b.n_region() + b.n_bface() + b.n_bvertex()
    if variant == "no_boundary_hanging":
        assert d.n_vertex() < nv
    else:
        assert d.n_vertex() == nv
    # the dual cell of an interior vertex contains that vertex (not
    # guaranteed for degree-3 vertices, where the centroids can leave
    # the vertex outside their triangle, as on Voronoi meshes)
    if variant == "plain" and name != "voronoi":
        for v in range(b.n_vertex()):
            if not b.is_boundary_vrtx(v):
                p = d.coords[d.get_regn_vrtx(v)] - b.coords[v]
                q = np.roll(p, -1, axis=0)
                assert np.all(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] > 0)


def test_dual_of_a_cartesian_grid():
    n = 4
    d = dual_mesh(quad_mesh(n))
    h2 = 1.0 / n ** 2
    g = quad_mesh(n)
    for v in range(g.n_vertex()):
        x, y = g.coords[v]
        k = (x in (0, 1)) + (y in (0, 1))       # 0 interior, 1 side, 2 corner
        assert d.get_regn_measure(v) == pytest.approx(h2 / 2 ** k)
        assert np.all(d.regn_vrtx_csr.lengths()[v] == (4 if k != 1 else 5))


def test_no_boundary_hanging_has_no_straight_boundary_vertices():
    d = dual_mesh(quad_mesh(4), "no_boundary_hanging")
    for v in d.bnd_vrtx_list:
        fl = [f for f in d.get_vrtx_face(int(v)) if d.is_boundary_face(f)]
        n0, n1 = d.get_nor(fl[0]), d.get_nor(fl[1])
        x, y = d.coords[int(v)]
        assert abs(np.dot(n0, n1) - 1) > 1e-8 or not \
            ((x in (0, 1)) and (y in (0, 1)))
    corners = {(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)}
    straight = [tuple(d.coords[int(v)]) for v in d.bnd_vrtx_list
                if len(d.get_vrtx_face(int(v))) == 2]
    assert set(straight) <= corners


def test_boundary_quads_splits_the_hexagons():
    b = rotated_tria_mesh(3)
    d = dual_mesh(b, "boundary_quads")
    n_int = sum(not b.is_boundary_vrtx(v) for v in range(b.n_vertex()))
    sizes = d.regn_vrtx_csr.lengths()
    tail = sizes[n_int:]
    assert 6 not in tail.tolist()
    assert np.count_nonzero(tail == 4) >= 2


def delaunay_mesh(seed=1):
    rng = np.random.default_rng(seed)
    g = (np.arange(6) + 0.5) / 6
    p = np.array([(x, y) for y in g for x in g])
    p += rng.uniform(-0.03, 0.03, p.shape)
    s = np.linspace(0, 1, 7)
    bnd = [(t, 0) for t in s] + [(t, 1) for t in s] + \
        [(0, t) for t in s[1:-1]] + [(1, t) for t in s[1:-1]]
    p = np.vstack((p, bnd))
    t = Delaunay(p).simplices.copy()
    e1, e2 = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    neg = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0
    t[neg] = t[neg][:, [0, 2, 1]]
    return build_mesh2d(p, t.tolist())


def test_circumcentre_dual_is_the_voronoi_diagram():
    b = delaunay_mesh()
    d = dual_mesh(b, centers="circumcenter")
    valid(d)
    rng = np.random.default_rng(0)
    for v in range(b.n_vertex()):
        p = d.coords[d.get_regn_vrtx(v)]
        x = rng.dirichlet(np.ones(len(p)), 10) @ p
        dist = np.linalg.norm(x[:, None] - b.coords[None], axis=2)
        assert np.all(np.argmin(dist, axis=1) == v)


def test_circumcentres_of_right_triangles_are_merged():
    d = dual_mesh(tria_mesh(4), centers="circumcenter")
    valid(d)
    ref = dual_mesh(quad_mesh(4))
    assert d.n_vertex() == ref.n_vertex() and d.n_region() == 25
    assert sorted(d.regn_area_array.round(12)) == \
        sorted(ref.regn_area_array.round(12))


def test_errors():
    with pytest.raises(ValueError, match="variant"):
        dual_mesh(quad_mesh(2), "other")
    with pytest.raises(ValueError, match="centers"):
        dual_mesh(quad_mesh(2), centers="other")
    with pytest.raises(ValueError, match="triangles"):
        dual_mesh(quad_mesh(2), centers="circumcenter")


def test_clean_up_boundary_nodes():
    d = dual_mesh(quad_mesh(3))
    for v in range(d.n_vertex()):
        d.set_fV(v, v)
    c = clean_up_boundary_nodes(d)
    valid(c)
    ref = dual_mesh(quad_mesh(3), "no_boundary_hanging")
    assert (c.n_vertex(), c.n_face(), c.n_region()) == \
        (ref.n_vertex(), ref.n_face(), ref.n_region())
    assert c.regn_area_array == pytest.approx(d.regn_area_array)
    kept = c.fV
    assert np.array_equal(c.coords, d.coords[kept])
    assert c.get_mesh_name() == d.get_mesh_name()
    # nothing to remove: unchanged
    q = quad_mesh(3)
    assert clean_up_boundary_nodes(q).n_vertex() == q.n_vertex()
