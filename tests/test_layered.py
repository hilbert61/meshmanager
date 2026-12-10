import numpy as np
import pytest

from meshmanager import check_mesh2d, euler_characteristic
from meshmanager.generators import (
    layer_interfaces,
    layered_quad_mesh,
    layered_voronoi_mesh,
    quad_mesh,
)

TOL = 1e-12


def cell_layers_ok(m, yl):
    """Every vertex of a cell lies in the band of its layer flag."""
    for r in range(m.n_region()):
        j = m.get_fR(r)
        y = m.coords[m.get_regn_vrtx(r), 1]
        if np.any(y < yl[j] - TOL) or np.any(y > yl[j + 1] + TOL):
            return False
    return True


def interface_faces(m, y):
    return [f for f in range(m.n_face())
            if np.all(np.abs(m.coords[m.get_face_vrtx(f), 1] - y) < TOL)]


def check_interfaces(m, yl):
    """Each interior interface is covered exactly by faces shared by the
    two layers that meet there."""
    for j in range(1, len(yl) - 1):
        faces = interface_faces(m, yl[j])
        length = 0.0
        for f in faces:
            regs = m.get_face_regn(f)
            assert len(regs) == 2
            assert sorted(m.get_fR(int(r)) for r in regs) == [j - 1, j]
            p = m.coords[m.get_face_vrtx(f)]
            length += abs(p[1, 0] - p[0, 0])
        assert length == pytest.approx(1.0)


def convex(m, r, tol=-1e-14):
    p = m.coords[m.get_regn_vrtx(r)]
    a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
    return np.all(b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0] >= tol)


def test_layer_interfaces():
    assert layer_interfaces(4) == pytest.approx([0, 0.25, 0.5, 0.75, 1])
    assert layer_interfaces(1) == pytest.approx([0, 1])
    assert layer_interfaces(3, [0.1, 0.7]) == pytest.approx([0, 0.1, 0.7, 1])
    with pytest.raises(ValueError):
        layer_interfaces(0)
    with pytest.raises(ValueError):
        layer_interfaces(3, [0.5])
    with pytest.raises(ValueError):
        layer_interfaces(3, [0.7, 0.1])


@pytest.mark.parametrize("perturb", [0.0, 0.2, 0.45])
@pytest.mark.parametrize("layers", [1, 2, 4])
def test_layered_quad_mesh(layers, perturb):
    m = layered_quad_mesh(8, layers, perturb=perturb, seed=3)
    yl = layer_interfaces(layers)
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == 1
    nyl = max(1, 8 // layers)
    assert m.n_region() == 8 * layers * nyl
    assert np.all(m.regn_area_array > 0.0)
    assert m.regn_area_array.sum() == pytest.approx(1.0)
    assert cell_layers_ok(m, yl)
    check_interfaces(m, yl)
    assert m.bbox() == (0.0, 0.0, 1.0, 1.0)
    for j in range(layers):
        area = m.regn_area_array[[r for r in range(m.n_region())
                                  if m.get_fR(r) == j]].sum()
        assert area == pytest.approx(yl[j + 1] - yl[j])


def test_layered_quad_mesh_unperturbed_is_the_grid():
    m = layered_quad_mesh(8, 4)
    q = quad_mesh(8)
    assert m.coords == pytest.approx(q.coords)
    assert [m.get_fR(r) for r in range(64)] == [r // 16 for r in range(64)]


def test_layered_quad_mesh_nonuniform_interfaces():
    m = layered_quad_mesh(6, 3, ny_per_layer=2, perturb=0.3,
                          interfaces=[0.2, 0.65])
    yl = layer_interfaces(3, [0.2, 0.65])
    assert check_mesh2d(m) == []
    assert m.n_region() == 36
    assert cell_layers_ok(m, yl)
    check_interfaces(m, yl)


def test_layered_quad_mesh_errors_and_reproducibility():
    with pytest.raises(ValueError):
        layered_quad_mesh(4, perturb=0.5)
    with pytest.raises(ValueError):
        layered_quad_mesh(0)
    a = layered_quad_mesh(8, perturb=0.3, seed=5)
    b = layered_quad_mesh(8, perturb=0.3, seed=5)
    c = layered_quad_mesh(8, perturb=0.3, seed=6)
    assert np.array_equal(a.coords, b.coords)
    assert not np.array_equal(a.coords, c.coords)
    assert a.get_mesh_name() == "LayeredQuad-8x8-L4-p0.3"


@pytest.mark.parametrize("lloyd", [0, 3])
@pytest.mark.parametrize("layers", [1, 2, 4])
@pytest.mark.parametrize("n", [1, 5, 40])
def test_layered_voronoi_mesh(n, layers, lloyd):
    m = layered_voronoi_mesh(n, layers, seed=7, lloyd=lloyd)
    yl = layer_interfaces(layers)
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == 1
    assert m.n_region() == n * layers
    assert np.all(m.regn_area_array > 0.0)
    assert m.regn_area_array.sum() == pytest.approx(1.0)
    assert cell_layers_ok(m, yl)
    check_interfaces(m, yl)
    # convex cells, hanging nodes being collinear vertices
    assert all(convex(m, r) for r in range(m.n_region()))
    assert m.get_mesh_name() == f"LayeredVoronoi-{layers}x{n}-L{lloyd}"
    for j in range(layers):
        ids = [r for r in range(m.n_region()) if m.get_fR(r) == j]
        assert ids == list(range(j * n, (j + 1) * n))
        assert m.regn_area_array[ids].sum() == pytest.approx(
            yl[j + 1] - yl[j])


def straight_vertices(m, r):
    """Number of vertices of a cell with a straight angle."""
    p = m.coords[m.get_regn_vrtx(r)]
    a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
    cr = b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]
    return int(np.sum(np.abs(cr) < 1e-14 * (np.linalg.norm(a, axis=1)
                                             * np.linalg.norm(b, axis=1)
                                             + 1.0)))


def test_hanging_nodes_only_on_interfaces():
    m = layered_voronoi_mesh(30, 4, seed=1, lloyd=2)
    yl = layer_interfaces(4)
    n_hanging = 0
    for r in range(m.n_region()):
        p = m.coords[m.get_regn_vrtx(r)]
        a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
        cr = b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]
        for k in np.flatnonzero(np.abs(cr) < 1e-14):
            # a straight angle: the vertex lies on an interface or on a
            # side of the square between two collinear edges
            y = p[k, 1]
            assert np.min(np.abs(yl[1:-1] - y)) < TOL
            n_hanging += 1
    assert n_hanging > 0
    one = layered_voronoi_mesh(30, 1, seed=1, lloyd=2)
    assert all(straight_vertices(one, r) == 0
               for r in range(one.n_region()))


def test_layered_voronoi_nonuniform_and_reproducible():
    m = layered_voronoi_mesh(20, 3, seed=4, interfaces=[0.15, 0.6])
    yl = layer_interfaces(3, [0.15, 0.6])
    assert check_mesh2d(m) == []
    assert cell_layers_ok(m, yl)
    check_interfaces(m, yl)
    a = layered_voronoi_mesh(20, 3, seed=4)
    b = layered_voronoi_mesh(20, 3, seed=4)
    assert np.array_equal(a.coords, b.coords)
    with pytest.raises(ValueError):
        layered_voronoi_mesh(0)
    with pytest.raises(ValueError):
        layered_voronoi_mesh(5, lloyd=-1)
