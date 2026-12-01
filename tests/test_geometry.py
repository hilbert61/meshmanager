import math

import numpy as np
import pytest
from meshes2d import (
    grid_2x2_full,
    hanging_node,
    l_shaped_cell,
    regular_polygon,
    remapped_quads,
    two_triangles,
    unit_square,
)

from meshmanager import UNSET, MeshError, build_mesh2d

SQ2 = math.sqrt(2.0)


def grid_2x2():
    data = grid_2x2_full()
    return data["coords"], data["regn_vrtx"]


def test_unit_square():
    m = build_mesh2d(*unit_square())
    assert m.get_regn_measure(0) == pytest.approx(1.0)
    assert m.coords_R(0).tolist() == pytest.approx([0.5, 0.5])
    assert m.h_regn(0) == pytest.approx(SQ2)
    assert m.h_regn_face(0) == pytest.approx(1.0)
    assert (m.h_max(), m.h_min(), m.h_sqr(), m.h_avg()) == pytest.approx(
        (SQ2, 1.0, 1.0, 1.0))
    assert m.bbox() == (0.0, 0.0, 1.0, 1.0)


def test_two_triangles():
    m = build_mesh2d(*two_triangles())
    assert m.regn_area_array.tolist() == pytest.approx([0.5, 0.5])
    assert m.coords_R(0).tolist() == pytest.approx([2 / 3, 1 / 3])
    assert m.coords_R(1).tolist() == pytest.approx([1 / 3, 2 / 3])
    (f,) = [f for f in range(m.n_face()) if m.is_internal_face(f)]
    assert m.get_face_measure(f) == pytest.approx(SQ2)
    assert m.coords_F(f).tolist() == pytest.approx([0.5, 0.5])


def test_l_shaped_cell():
    """Nonconvex: the vertex average (1, 1) is the reflex vertex."""
    m = build_mesh2d(*l_shaped_cell())
    assert m.vrtx_avg_R(0).tolist() == pytest.approx([1.0, 1.0])
    assert m.get_regn_measure(0) == pytest.approx(3.0)
    assert m.coords_R(0).tolist() == pytest.approx([5 / 6, 5 / 6])
    assert m.h_regn(0) == pytest.approx(2 * SQ2)
    assert m.h_regn_face(0) == pytest.approx(2.0)


def test_hanging_node():
    m = build_mesh2d(*hanging_node())
    assert m.regn_area_array.tolist() == pytest.approx([1.0, 0.25, 0.25])
    assert m.coords_R(0).tolist() == pytest.approx([0.5, 0.5])
    assert m.coords_R(1).tolist() == pytest.approx([1.25, 0.25])
    assert m.h_min() == pytest.approx(0.5)
    assert m.h_max() == pytest.approx(SQ2)
    assert m.h_sqr() == pytest.approx(1.0)
    assert m.h_avg() == pytest.approx(2 / 3)
    assert m.eval_mesh_size("havg") == pytest.approx(2 / 3)
    assert m.eval_mesh_size("other") == 0.0


@pytest.mark.parametrize("n", [3, 5, 6, 11])
def test_regular_polygon(n):
    m = build_mesh2d(*regular_polygon(n, radius=2.0, center=(1.0, -1.0)))
    area = 0.5 * n * 4.0 * math.sin(2 * math.pi / n)
    assert m.get_regn_measure(0) == pytest.approx(area)
    assert m.coords_R(0).tolist() == pytest.approx([1.0, -1.0])
    side = 2 * 2.0 * math.sin(math.pi / n)
    assert m.face_length_array == pytest.approx(np.full(n, side))


def shoelace(coords, vs):
    x, y = coords[vs, 0], coords[vs, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    c = x * yn - xn * y
    a = 0.5 * c.sum()
    return a, np.array([((x + xn) * c).sum(), ((y + yn) * c).sum()]) / (
        6 * a)


MESHES = {"unit_square": unit_square, "two_triangles": two_triangles,
          "l_shaped_cell": l_shaped_cell, "hanging_node": hanging_node,
          "grid_2x2": grid_2x2, "remapped_8": lambda: remapped_quads(8)}


@pytest.mark.parametrize("name", MESHES)
def test_area_and_centroid_against_the_shoelace_formula(name):
    m = build_mesh2d(*MESHES[name]())
    for r in range(m.n_region()):
        a, c = shoelace(m.coords, m.get_regn_vrtx(r))
        assert m.get_regn_measure(r) == pytest.approx(a)
        assert m.coords_R(r).tolist() == pytest.approx(c.tolist())


@pytest.mark.parametrize("name", MESHES)
def test_face_frames(name):
    m = build_mesh2d(*MESHES[name]())
    t, nrm = m.face_tng_array, m.face_nor_array
    assert np.linalg.norm(t, axis=1) == pytest.approx(np.ones(m.n_face()))
    assert np.einsum("ij,ij->i", t, nrm) == pytest.approx(
        np.zeros(m.n_face()), abs=1e-14)
    # normal = tangent rotated clockwise
    assert nrm[:, 0] == pytest.approx(t[:, 1])
    assert nrm[:, 1] == pytest.approx(-t[:, 0])
    for f in range(m.n_face()):
        a, b = m.get_face_vrtx(f)
        d = m.coords[b] - m.coords[a]
        assert m.get_face_measure(f) == pytest.approx(np.hypot(*d))
        assert m.get_tng(f, 0) == pytest.approx(d[0] / np.hypot(*d))
        assert m.get_nor(f, 1) == pytest.approx(-d[0] / np.hypot(*d))


@pytest.mark.parametrize("name", MESHES)
def test_closed_boundary_of_each_region(name):
    """Sum over the faces of length times outward normal is zero."""
    m = build_mesh2d(*MESHES[name]())
    for r in range(m.n_region()):
        total = np.zeros(2)
        for j, f in enumerate(m.get_regn_face(r)):
            sign = 1.0 if m.ok_regn_face(r, j) else -1.0
            total += sign * m.get_face_measure(f) * m.get_nor(f)
        assert total == pytest.approx([0.0, 0.0], abs=1e-13)


@pytest.mark.parametrize("name", ["grid_2x2", "remapped_8"])
def test_areas_sum_to_the_domain_area(name):
    m = build_mesh2d(*MESHES[name]())
    assert m.regn_area_array.sum() == pytest.approx(1.0)
    # boundary normals point out of the unit square
    for f in m.bnd_face_list:
        mid, nrm = m.coords_F(f), m.get_nor(f)
        assert np.dot(nrm, mid - 0.5) > 0.0
        assert m.face_regn(f, 1) == UNSET


def test_change_bbox():
    m = build_mesh2d(*remapped_quads(6), fR=list(range(36)), name="q6")
    m.set_fV(3, 11)
    new = m.change_bbox(-1.0, 2.0, 3.0, 3.0)
    assert new.bbox() == pytest.approx((-1.0, 2.0, 3.0, 3.0))
    assert new.regn_area_array == pytest.approx(4.0 * m.regn_area_array)
    expected = np.column_stack((-1.0 + 4.0 * m.regn_coords_array[:, 0],
                                2.0 + m.regn_coords_array[:, 1]))
    assert new.regn_coords_array == pytest.approx(expected)
    assert new.h_sqr() == pytest.approx(2.0 * m.h_sqr())
    assert new.get_fV(3) == 11 and new.get_fR(7) == 7
    assert new.get_mesh_name() == "q6"
    assert np.array_equal(new.face_vrtx_array, m.face_vrtx_array)
    assert m.bbox() == pytest.approx((0.0, 0.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        m.change_bbox(0.0, 0.0, 0.0, 1.0)


def test_bbox_accessors():
    m = build_mesh2d(*l_shaped_cell())
    assert (m.xmin(), m.ymin(), m.xmax(), m.ymax()) == (0.0, 0.0, 2.0, 2.0)
    assert m.min_coords(1) == 0.0 and m.max_coords(0) == 2.0
    assert m.eval_bbox("xmax") == 2.0 and m.eval_bbox("none") == 0.0
    assert m.eval_bbox() == m.bbox()


def test_geometry_is_read_only():
    m = build_mesh2d(*unit_square())
    for a in (m.regn_area_array, m.face_nor_array, m.regn_coords_array):
        with pytest.raises(ValueError):
            a[0] = 0.0


def test_zero_length_face_is_rejected():
    coords = [(0, 0), (1, 0), (1, 0), (1, 1), (0, 1)]
    with pytest.raises(MeshError, match="zero length"):
        build_mesh2d(coords, [[0, 1, 2, 3, 4]])
