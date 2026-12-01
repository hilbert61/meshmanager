import math
from pathlib import Path

import numpy as np
import pytest

from meshmanager import check_mesh2d, euler_characteristic
from meshmanager.generators import (
    MAPS,
    bilinear_quad_mesh,
    builtin_mesh,
    map_grid,
    mquad_mesh,
    quad_mesh,
    regular_polygon_mesh,
    tria_mesh,
)
from meshmanager.io import read_mesh_durham

DATA = Path(__file__).parent / "data"

# (map, wx, wy, exact area of the mapped unit square)
MAP_CASES = [(0, 0.0, 0.0, 1.0), (1, 0.075, 0.075, 1.0),
             (2, 0.8, 0.6, 1.0), (3, 0.3, 0.2, 1.0 - 0.3 * 0.2),
             (4, 0.25, 0.5, 1.0), (4, 0.125, 0.3, 1.0),
             (5, 30.0, 1.5, 1.5 * math.cos(math.pi / 6)),
             (6, 1.5, 0.7, 1.0), (8, 0.3, 0.2, 1.0 - 0.25)]


def valid(m, area):
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == 1
    assert np.all(m.regn_area_array > 0.0)
    assert m.regn_area_array.sum() == pytest.approx(area)


@pytest.mark.parametrize(("cmap", "wx", "wy", "area"), MAP_CASES)
@pytest.mark.parametrize(("nx", "ny"), [(8, 8), (16, 4)])
def test_quad_mesh(cmap, wx, wy, area, nx, ny):
    m = quad_mesh(nx, ny, cmap, wx, wy)
    valid(m, area)
    assert (m.n_vertex(), m.n_face(), m.n_region()) == (
        (nx + 1) * (ny + 1), nx * (ny + 1) + ny * (nx + 1), nx * ny)
    assert m.get_mesh_name() == f"Quad-{100 + cmap}-{nx}x{ny}"
    assert m.get_regn_vrtx(0).tolist() == [0, 1, nx + 2, nx + 1]


@pytest.mark.parametrize("fname", ["quads-remapped-5x5.mesh",
                                   "quads-remapped-80x80.mesh.gz"])
def test_sine_map_reproduces_the_durham_files(fname):
    ref = read_mesh_durham(DATA / fname)
    n = int(round(math.sqrt(ref.n_region())))
    m = quad_mesh(n, cmap=1, wx=0.075, wy=0.075)
    assert m.regn_vrtx_csr == ref.regn_vrtx_csr
    assert np.array_equal(m.face_vrtx_array, ref.face_vrtx_array)
    assert m.coords == pytest.approx(ref.coords, abs=1e-14)


def test_random_map():
    a = map_grid(10, 10, 2, 0.9, 0.9, seed=5)
    b = map_grid(10, 10, 2, 0.9, 0.9, seed=5)
    c = map_grid(10, 10, 2, 0.9, 0.9, seed=6)
    g = map_grid(10, 10)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    on_bnd = (g[:, 0] % 1 == 0) | (g[:, 1] % 1 == 0)
    assert np.array_equal(a[on_bnd], g[on_bnd])            # boundary fixed
    assert np.all(np.abs(a - g) <= 0.9 * 0.05 + 1e-15)     # |shift| <= w h/2


def test_kershaw_map():
    nx, ny, wx, wy = 16, 8, 0.25, 0.5
    xy = map_grid(nx, ny, 4, wx, wy).reshape(ny + 1, nx + 1, 2)
    assert np.allclose(xy[..., 0], np.arange(nx + 1) / nx)  # x unchanged
    assert np.allclose(xy[0, :, 1], 0) and np.allclose(xy[-1, :, 1], 1)
    kx = int(wx * nx)
    kinks = {kx, 2 * kx, nx - 2 * kx, nx - kx}
    second = np.diff(xy[..., 1], 2, axis=1)       # piecewise linear in x
    for i in range(1, nx):
        if i not in kinks:
            assert np.allclose(second[:, i - 1], 0.0)
    # the middle line zig-zags between y = wy and y = 1 - wy
    assert xy[ny // 2, 0, 1] == pytest.approx(wy)
    assert xy[ny // 2, nx // 2 - 1, 1] == pytest.approx(1 - wy)
    assert xy[ny // 2, nx, 1] == pytest.approx(1 - wy)


@pytest.mark.parametrize(("args", "match"), [
    ((7, 8, 4, 0.25, 0.5), "even"), ((8, 8, 4, 0.3, 0.5), "wx <= 1/4"),
    ((8, 8, 5, 10.0, 0.0), "wy > 0"), ((8, 8, 6, 0.0, 1.0), "wx > 0"),
    ((8, 8, 7, 0.0, 0.0), "unknown coordinate map"),
    ((8, 8, 9, 0.0, 0.0), "unknown coordinate map"),
    ((0, 8, 0, 0.0, 0.0), "positive")])
def test_map_errors(args, match):
    with pytest.raises(ValueError, match=match):
        map_grid(*args)


def test_maps_available():
    assert MAPS == (0, 1, 2, 3, 4, 5, 6, 8)


@pytest.mark.parametrize("topology", [0, 1, 2])
@pytest.mark.parametrize(("cmap", "wx", "wy", "area"), MAP_CASES)
def test_tria_mesh(topology, cmap, wx, wy, area):
    nx, ny = 8, 6 if cmap != 4 else 8
    m = tria_mesh(nx, ny, topology, cmap, wx, wy)
    valid(m, area)
    k = 2 if topology < 2 else 4
    nv = (nx + 1) * (ny + 1) + (nx * ny if topology == 2 else 0)
    nf = nx * (ny + 1) + ny * (nx + 1) + (k - 1 if k == 2 else 4) * nx * ny
    assert (m.n_vertex(), m.n_face(), m.n_region()) == (nv, nf, k * nx * ny)
    assert m.get_mesh_name() == \
        f"Tria-{200 + 10 * topology + cmap}-{nx}x{ny}"


def test_tria_diagonals():
    m0, m1 = tria_mesh(1, topology=0), tria_mesh(1, topology=1)
    assert m0.get_regn_vrtx(0).tolist() == [0, 1, 2]
    assert m0.get_regn_vrtx(1).tolist() == [2, 1, 3]
    assert m1.get_regn_vrtx(0).tolist() == [0, 1, 3]
    m2 = tria_mesh(2, 1, topology=2)
    assert m2.coords[6].tolist() == [0.25, 0.5]     # centre of cell (0, 0)
    assert m2.get_regn_vrtx(0).tolist() == [6, 0, 1]
    with pytest.raises(ValueError, match="topology"):
        tria_mesh(2, topology=3)


@pytest.mark.parametrize(("nx", "ny"), [(2, 2), (3, 5), (8, 8)])
def test_mquad_mesh(nx, ny):
    m = mquad_mesh(nx, ny, cmap=1, wx=0.05, wy=0.05)
    valid(m, 1.0)
    assert m.n_region() == nx * ny + 4
    sizes = m.regn_vrtx_csr.lengths()
    assert sizes.tolist() == [4] * (nx * ny - 4) + [3] * 8
    # no cell has two boundary faces
    for r in range(m.n_region()):
        nb = sum(m.is_boundary_face(f) for f in m.get_regn_face(r))
        assert nb <= 1
    with pytest.raises(ValueError, match="nx >= 2"):
        mquad_mesh(1, 3)


def test_bilinear_quad_mesh():
    xv, yv = [0.0, 2.0, 2.5, -0.5], [0.0, 0.5, 2.0, 1.5]
    m = bilinear_quad_mesh(xv, yv, 6, 4)
    a = 0.5 * abs(np.dot(xv, np.roll(yv, -1)) - np.dot(yv, np.roll(xv, -1)))
    valid(m, a)
    assert m.coords[[0, 6, 34, 28]].tolist() == [[0, 0], [2, 0.5],
                                                 [2.5, 2], [-0.5, 1.5]]
    with pytest.raises(ValueError, match="4 entries"):
        bilinear_quad_mesh([0, 1, 1], [0, 0, 1], 2)


@pytest.mark.parametrize("n", [3, 4, 7, 12])
def test_regular_polygon_mesh(n):
    m = regular_polygon_mesh(n)
    assert m.n_region() == 1 and m.n_face() == n
    assert m.get_regn_measure(0) == pytest.approx(
        0.5 * n * math.sin(2 * math.pi / n))
    with pytest.raises(ValueError):
        regular_polygon_mesh(2)


def test_builtin_mesh():
    assert builtin_mesh(101, 4, wx=0.05, wy=0.05).get_mesh_name() == \
        "Quad-101-4x4"
    assert builtin_mesh(214, 8, 4, 0.25, 0.5).get_mesh_name() == \
        "Tria-214-8x4"
    m = builtin_mesh(222, 3, 2, 0.5, 0.5, seed=1)
    assert m.n_region() == 24
    for flag in (310, 500, 600, 801):
        with pytest.raises(NotImplementedError):
            builtin_mesh(flag, 4)
    for flag in (110, 400, 7):
        with pytest.raises(ValueError):
            builtin_mesh(flag, 4)


def test_mesh_size_scales_like_1_over_n():
    h = [quad_mesh(n, cmap=1, wx=0.075, wy=0.075).h_max()
         for n in (5, 10, 20, 40)]
    ratios = np.array(h[:-1]) / np.array(h[1:])
    assert ratios == pytest.approx(2.0, rel=0.1)
