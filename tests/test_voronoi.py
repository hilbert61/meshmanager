import numpy as np
import pytest

from meshmanager import check_mesh2d, euler_characteristic
from meshmanager.generators import centroidal_energy, voronoi_mesh


def convex(m, r):
    p = m.coords[m.get_regn_vrtx(r)]
    a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
    return np.all(b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0] >= -1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 10, 200])
@pytest.mark.parametrize("lloyd", [0, 3])
def test_voronoi_mesh(n, lloyd):
    m, s = voronoi_mesh(n, seed=7, lloyd=lloyd, return_seeds=True)
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == 1
    assert m.n_region() == n
    assert np.all(m.regn_area_array > 0.0)
    assert m.regn_area_array.sum() == pytest.approx(1.0)
    assert all(convex(m, r) for r in range(n))
    assert m.bbox() == (0.0, 0.0, 1.0, 1.0)
    assert m.get_mesh_name() == f"Voronoi-{n}-L{lloyd}"
    # boundary vertices lie exactly on the sides of the square
    b = m.coords[m.bnd_vrtx_list]
    assert np.all((b[:, 0] == 0) | (b[:, 0] == 1) | (b[:, 1] == 0)
                  | (b[:, 1] == 1))
    # every seed lies strictly inside its own (convex) cell
    for r in range(n):
        p = m.coords[m.get_regn_vrtx(r)] - s[r]
        q = np.roll(p, -1, axis=0)
        assert np.all(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] > 0)


def test_cells_are_the_voronoi_cells():
    m, s = voronoi_mesh(60, seed=3, return_seeds=True)
    rng = np.random.default_rng(0)
    for r in range(m.n_region()):
        # random points of the cell (convex combinations of vertices)
        p = m.coords[m.get_regn_vrtx(r)]
        w = rng.dirichlet(np.ones(len(p)), 20)
        x = w @ p
        d = np.linalg.norm(x[:, None, :] - s[None, :, :], axis=2)
        assert np.all(np.argmin(d, axis=1) == r)


def test_regular_seeds_give_squares():
    g = (np.arange(5) + 0.5) / 5
    pts = np.array([(x, y) for y in g for x in g])
    m = voronoi_mesh(points=pts)
    assert m.n_region() == 25 and m.n_vertex() == 36
    assert np.all(m.regn_vrtx_csr.lengths() == 4)
    assert m.regn_area_array == pytest.approx(np.full(25, 1 / 25))
    assert m.regn_coords_array == pytest.approx(pts)


def test_lloyd_decreases_the_energy():
    energies = []
    for k in range(8):
        m, s = voronoi_mesh(80, seed=11, lloyd=k, return_seeds=True)
        energies.append(centroidal_energy(m, s))
    assert np.all(np.diff(energies) <= 1e-15)
    assert energies[-1] < 0.8 * energies[0]
    # after the iterations the seeds approach the centroids
    gap = np.linalg.norm(s - m.regn_coords_array, axis=1).max()
    assert gap < 0.5 * m.h_max()


def test_centroidal_energy_of_a_square():
    m = voronoi_mesh(points=[[0.5, 0.5]])
    assert centroidal_energy(m, [[0.5, 0.5]]) == pytest.approx(1 / 6)
    assert centroidal_energy(m, [[0.0, 0.0]]) == pytest.approx(2 / 3)


def test_reproducible():
    a = voronoi_mesh(30, seed=5)
    b = voronoi_mesh(30, seed=5)
    c = voronoi_mesh(30, seed=6)
    assert np.array_equal(a.coords, b.coords)
    assert a.n_vertex() != c.n_vertex() or not np.array_equal(a.coords,
                                                              c.coords)


@pytest.mark.parametrize(("kwargs", "match"), [
    ({}, "n_seeds"), ({"n_seeds": 0}, "n_seeds"),
    ({"points": [[0.5, 1.0]]}, "inside"),
    ({"points": [[0.2, 0.2], [0.2, 0.2]]}, "coincide"),
    ({"points": [0.2, 0.3]}, "shape"),
    ({"n_seeds": 4, "lloyd": -1}, "lloyd")])
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        voronoi_mesh(**kwargs)
