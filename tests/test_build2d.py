import numpy as np
import pytest
from meshes2d import (
    grid_2x2_full,
    hanging_node,
    l_shaped_cell,
    two_triangles,
    unit_square,
)

from meshmanager import (
    UNSET,
    MeshError,
    build_mesh2d,
    build_mesh2d_full,
    check_mesh2d,
    euler_characteristic,
)

FIXTURES = {
    "unit_square": (unit_square, (4, 4, 1, 4)),
    "two_triangles": (two_triangles, (4, 5, 2, 4)),
    "l_shaped_cell": (l_shaped_cell, (6, 6, 1, 6)),
    "hanging_node": (hanging_node, (8, 10, 3, 7)),
}


@pytest.mark.parametrize("name", FIXTURES)
def test_counts_euler_and_consistency(name):
    make, (nv, nf, nr, nbf) = FIXTURES[name]
    mesh = build_mesh2d(*make())
    assert (mesh.n_vertex(), mesh.n_face(), mesh.n_region()) == (nv, nf,
                                                                  nr)
    assert mesh.n_bnd_face() == nbf
    assert euler_characteristic(mesh) == 1
    assert check_mesh2d(mesh) == []


@pytest.mark.parametrize("name", ["unit_square", "two_triangles",
                                  "hanging_node"])
def test_face_normal_points_from_left_to_right(name):
    # convex regions only: the vertex average lies inside each region
    make, _ = FIXTURES[name]
    mesh = build_mesh2d(*make())
    x = mesh.coords
    for f in range(mesh.n_face()):
        a, b = mesh.get_face_vrtx(f)
        left, right = mesh.get_face_regn(f)
        tangent = x[b] - x[a]
        normal = np.array([tangent[1], -tangent[0]])
        mid = 0.5 * (x[a] + x[b])
        c_left = x[mesh.get_regn_vrtx(left)].mean(axis=0)
        assert np.dot(normal, mid - c_left) > 0.0
        if right != UNSET:
            c_right = x[mesh.get_regn_vrtx(right)].mean(axis=0)
            assert np.dot(normal, c_right - mid) > 0.0


def test_relations_of_the_two_triangles():
    mesh = build_mesh2d(*two_triangles())
    diagonal = [f for f in range(mesh.n_face())
                if not mesh.is_bnd_face(f)]
    assert len(diagonal) == 1
    f = diagonal[0]
    assert sorted(mesh.get_face_vrtx(f).tolist()) == [0, 2]
    assert sorted(mesh.get_face_regn(f).tolist()) == [0, 1]
    assert mesh.get_vrtx_regn(0).tolist() == [0, 1]
    assert mesh.get_vrtx_regn(1).tolist() == [0]
    assert mesh.n_vrtx_face(0) == 3
    # region 0 runs through the diagonal (2 -> 0) in its own direction
    # only if it is the left region
    j = mesh.get_regn_face(0).tolist().index(f)
    assert mesh.ok_regn_face(0, j) == (mesh.face_regn(f, 0) == 0)
    k = mesh.get_regn_face(1).tolist().index(f)
    assert mesh.ok_regn_face(1, k) != mesh.ok_regn_face(0, j)


def test_hanging_node():
    mesh = build_mesh2d(*hanging_node())
    assert mesh.n_regn_vrtx(0) == 5
    assert mesh.get_vrtx_regn(2).tolist() == [0, 1, 2]
    assert mesh.n_vrtx_face(2) == 3
    assert not mesh.is_bnd_vrtx(2)
    assert mesh.is_bnd_vrtx(1)
    assert all(mesh.is_bnd_regn(r) for r in range(3))


def test_l_shaped_cell_is_all_boundary():
    mesh = build_mesh2d(*l_shaped_cell())
    assert mesh.n_bnd_vrtx() == 6
    assert all(mesh.ok_regn_face(0, j) for j in range(6))


def test_regn_face_alignment():
    mesh = build_mesh2d(*hanging_node())
    for r in range(mesh.n_region()):
        vs = mesh.get_regn_vrtx(r)
        for j in range(mesh.n_regn_face(r)):
            f = mesh.regn_face(r, j)
            pair = {int(vs[j]), int(vs[(j + 1) % vs.size])}
            assert set(mesh.get_face_vrtx(f).tolist()) == pair


def test_full_description_is_adopted():
    data = grid_2x2_full()
    mesh = build_mesh2d_full(**data)
    assert check_mesh2d(mesh) == []
    assert euler_characteristic(mesh) == 1
    assert np.array_equal(mesh.face_vrtx_array, data["face_vrtx"])
    expected_regn = np.where(data["face_regn"] < 0, UNSET,
                             data["face_regn"])
    assert np.array_equal(mesh.face_regn_array, expected_regn)
    assert mesh.regn_face_csr.to_lists() == data["regn_face"]
    assert mesh.n_bnd_face() == 8
    assert mesh.get_vrtx_regn(4).tolist() == [0, 1, 2, 3]
    assert mesh.n_vrtx_face(4) == 4


def test_the_two_paths_agree():
    data = grid_2x2_full()
    mesh_a = build_mesh2d(data["coords"], data["regn_vrtx"])
    mesh_b = build_mesh2d_full(
        mesh_a.coords, mesh_a.regn_vrtx_csr, mesh_a.face_vrtx_array,
        mesh_a.face_regn_array, mesh_a.regn_face_csr)
    assert np.array_equal(mesh_a.face_vrtx_array, mesh_b.face_vrtx_array)
    assert np.array_equal(mesh_a.face_regn_array, mesh_b.face_regn_array)
    assert mesh_a.vrtx_face_csr == mesh_b.vrtx_face_csr


def test_datasets_are_read_only():
    mesh = build_mesh2d(*unit_square())
    with pytest.raises(ValueError):
        mesh.coords[0, 0] = 1.0
    with pytest.raises(ValueError):
        mesh.face_regn_array[0, 1] = 0


@pytest.mark.parametrize("regions, message", [
    ([[0, 3, 2, 1]], "counterclockwise"),
    ([[0, 1, 1, 2, 3]], "repeated"),
    ([[0, 1]], "fewer than 3"),
    ([[0, 1, 2]], "not used"),
])
def test_invalid_regions(regions, message):
    coords, _ = unit_square()
    with pytest.raises(MeshError, match=message):
        build_mesh2d(coords, regions)


def test_edge_in_three_regions():
    coords = [(0, 0), (1, 0), (0.5, 1), (0.5, -1), (0.5, 0.5)]
    regions = [[0, 1, 2], [1, 0, 3], [0, 1, 4]]
    with pytest.raises(MeshError):
        build_mesh2d(coords, regions)


def test_inconsistent_full_description():
    data = grid_2x2_full()
    bad = dict(data)
    fr = data["face_regn"].copy()
    fr[3] = fr[3][::-1]
    bad["face_regn"] = fr
    with pytest.raises(MeshError):
        build_mesh2d_full(**bad)
    bad = dict(data)
    rf = [row[:] for row in data["regn_face"]]
    rf[0][0], rf[0][1] = rf[0][1], rf[0][0]
    bad["regn_face"] = rf
    with pytest.raises(MeshError):
        build_mesh2d_full(**bad)
