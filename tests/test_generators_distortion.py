import numpy as np
import pytest

from meshmanager import check_mesh2d, euler_characteristic
from meshmanager.generators import (
    collapsing_quad_mesh,
    quad_mesh,
    small_edge_mesh,
)
from meshmanager.quality import mesh_quality


def edge_lengths(m):
    csr, x = m.regn_vrtx_csr, m.coords
    out = []
    for r in range(m.n_region()):
        p = x[csr.idx[csr.ptr[r]:csr.ptr[r + 1]]]
        out.append(np.hypot(*(np.roll(p, -1, axis=0) - p).T))
    return out


def assert_valid(m, n_region):
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == 1
    assert m.n_region() == n_region
    assert m.regn_area_array.sum() == pytest.approx(1.0)


# ----------------------------------------------------------------------
# small_edge_mesh
# ----------------------------------------------------------------------

@pytest.mark.parametrize("nx, ny", [(1, 1), (4, 4), (3, 5)])
@pytest.mark.parametrize("eps", [0.25, 1e-2, 1e-8])
def test_small_edge_mesh_is_valid(nx, ny, eps):
    m = small_edge_mesh(nx, eps, ny=ny)
    assert_valid(m, nx * ny)
    nv = (nx + 1) * (ny + 1) + nx * (ny + 1) + (nx + 1) * ny
    assert m.n_vertex() == nv
    assert m.get_mesh_name() == f"SmallEdge-{nx}x{ny}-eps{eps:g}"


@pytest.mark.parametrize("direction, nvert", [("both", 8), ("x", 6),
                                               ("y", 6)])
def test_small_edge_cells(direction, nvert):
    nx, eps = 4, 0.1
    m = small_edge_mesh(nx, eps, direction=direction)
    assert_valid(m, nx * nx)
    h = 1.0 / nx
    for e in edge_lengths(m):
        assert len(e) == nvert
        short = np.sort(e)[: nvert - 4]
        assert short == pytest.approx(np.full(nvert - 4, eps * h))
    n_short = nvert - 4
    lengths = np.sort(np.concatenate(edge_lengths(m)))
    assert lengths[0] == pytest.approx(eps * h)
    assert np.count_nonzero(np.isclose(lengths, (1 - eps) * h)) == \
        n_short * nx * nx


def test_small_edge_rectangular_cells():
    nx, ny, eps = 2, 4, 0.2
    e = edge_lengths(small_edge_mesh(nx, eps, ny=ny))[0]
    expected = [eps / nx, (1 - eps) / nx, eps / ny, (1 - eps) / ny,
                (1 - eps) / nx, eps / nx, (1 - eps) / ny, eps / ny]
    assert e == pytest.approx(expected)


@pytest.mark.parametrize("eps", [0.3, 1e-3, 1e-8])
def test_small_edge_quality(eps):
    q = mesh_quality(small_edge_mesh(4, eps))
    assert np.all(q.rho1 == 1.0)
    assert q.rho2 == pytest.approx(np.full(16, eps / np.sqrt(2.0)))
    assert q.rho3 == pytest.approx(np.full(16, 3.0 / 8.0))
    assert q.rho4 == pytest.approx(np.full(16, eps / (1.0 - eps)))


def test_small_edge_shares_extra_vertices():
    nx = 3
    m = small_edge_mesh(nx, 0.1)
    # each grid edge is split into two faces; the 2 nx (nx-1) interior
    # grid edges give faces shared by two cells
    n_interior = 2 * (2 * nx * (nx - 1))
    assert m.n_face() == 2 * 2 * nx * (nx + 1)
    assert m.n_face() - len(m.bnd_face_list) == n_interior


@pytest.mark.parametrize("kwargs", [dict(eps=0.0), dict(eps=0.5),
                                    dict(eps=-0.1), dict(eps=0.1, nx=0),
                                    dict(eps=0.1, direction="z")])
def test_small_edge_errors(kwargs):
    args = dict(nx=4)
    args.update(kwargs)
    with pytest.raises(ValueError):
        small_edge_mesh(args.pop("nx"), **args)


# ----------------------------------------------------------------------
# collapsing_quad_mesh
# ----------------------------------------------------------------------

@pytest.mark.parametrize("nx, ny", [(2, 2), (4, 4), (6, 4)])
@pytest.mark.parametrize("t", [1.0, 0.5, 1e-3, 1e-8])
def test_collapsing_mesh_is_valid(nx, ny, t):
    m = collapsing_quad_mesh(nx, t, ny=ny)
    assert_valid(m, nx * ny)
    assert m.n_vertex() == (nx + 1) * (ny + 1)
    assert m.get_mesh_name() == f"Collapsing-{nx}x{ny}-t{t:g}"


def test_collapsing_with_t_one_is_the_square_mesh():
    m, q = collapsing_quad_mesh(6, 1.0), quad_mesh(6)
    assert np.allclose(m.coords, q.coords, rtol=0.0, atol=1e-15)
    assert m.regn_vrtx_csr.idx.tolist() == q.regn_vrtx_csr.idx.tolist()


def test_collapsing_boundary_is_fixed():
    m = collapsing_quad_mesh(8, 0.1)
    x = m.coords
    on_boundary = np.isclose(x, 0.0) | np.isclose(x, 1.0)
    assert np.all(x >= 0.0) and np.all(x <= 1.0)
    # the boundary vertices are those of the uniform grid
    q = quad_mesh(8).coords
    mask = on_boundary.any(axis=1)
    assert np.allclose(x[mask], q[mask], rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("t", [0.5, 0.1, 1e-4])
def test_collapsing_parallel_sides(t):
    nx = 8
    h = 1.0 / nx
    lengths = edge_lengths(collapsing_quad_mesh(nx, t))
    for r, e in enumerate(lengths):
        i, j = r % nx, r // nx
        if not 0 < i < nx - 1:
            continue
        bottom, top = e[0], e[2]
        if i % 2:   # narrow cell: sides h and t h
            assert sorted((bottom, top)) == pytest.approx([t * h, h])
            # short side at the top in even rows, at the bottom in odd
            assert (top < bottom) == (j % 2 == 0)
        else:       # wide cell: sides h and (2 - t) h
            assert sorted((bottom, top)) == pytest.approx([h, (2 - t) * h])
    assert min(map(np.min, lengths)) == pytest.approx(t * h)


def test_collapsing_boundary_cells():
    nx, t = 6, 0.2
    h = 1.0 / nx
    e = edge_lengths(collapsing_quad_mesh(nx, t))
    assert e[0][2] == pytest.approx(h * (3 - t) / 2)
    assert e[nx - 1][2] == pytest.approx(h * (1 + t) / 2)


def test_collapsing_quality():
    prev = None
    for t in (1.0, 0.1, 1e-2, 1e-3):
        q = mesh_quality(collapsing_quad_mesh(8, t))
        assert np.all(q.rho1 == 1.0)
        assert np.all(q.rho4 == 1.0)
        if prev is not None:
            assert q.rho2.min() < prev
        prev = q.rho2.min()
    # narrow cells: rho2 = t h / diameter -> linear in t
    r1 = mesh_quality(collapsing_quad_mesh(8, 1e-3)).rho2.min()
    r2 = mesh_quality(collapsing_quad_mesh(8, 1e-4)).rho2.min()
    assert r1 / r2 == pytest.approx(10.0, rel=1e-3)


@pytest.mark.parametrize("args", [(3, 0.5), (4, 0.5, 3), (4, 0.0),
                                  (4, 1.5), (0, 0.5)])
def test_collapsing_errors(args):
    with pytest.raises(ValueError):
        collapsing_quad_mesh(*args)
