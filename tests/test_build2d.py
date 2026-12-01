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
    build_mesh2d_from_faces,
    build_mesh2d_full,
    check_mesh2d,
    euler_characteristic,
    flag_BOUNDARY,
    flag_INTERNAL,
)


def grid_2x2():
    data = grid_2x2_full()
    return data["coords"], data["regn_vrtx"]


# name: (fixture, (n_vertex, n_face, n_region, n_bface, n_bvertex))
FIXTURES = {
    "unit_square": (unit_square, (4, 4, 1, 4, 4)),
    "two_triangles": (two_triangles, (4, 5, 2, 4, 4)),
    "l_shaped_cell": (l_shaped_cell, (6, 6, 1, 6, 6)),
    "hanging_node": (hanging_node, (8, 10, 3, 7, 7)),
    "grid_2x2": (grid_2x2, (9, 12, 4, 8, 8)),
}
CONVEX = ["unit_square", "two_triangles", "hanging_node", "grid_2x2"]


def all_meshes(name):
    """The same mesh built by the three builders."""
    make, _ = FIXTURES[name]
    a = build_mesh2d(*make())
    b = build_mesh2d_from_faces(a.coords, a.face_vrtx_array,
                                a.face_regn_array)
    c = build_mesh2d_full(a.coords, a.regn_vrtx_csr, a.regn_face_csr,
                          a.face_vrtx_array, a.face_regn_array)
    return a, b, c


@pytest.mark.parametrize("name", FIXTURES)
def test_counts_euler_and_consistency(name):
    _, (nv, nf, nr, nbf, nbv) = FIXTURES[name]
    for mesh in all_meshes(name):
        assert (mesh.n_vertex(), mesh.n_face(), mesh.n_region()) == (
            nv, nf, nr)
        assert (mesh.n_bface(), mesh.n_bvertex()) == (nbf, nbv)
        assert euler_characteristic(mesh) == 1
        assert check_mesh2d(mesh) == []


@pytest.mark.parametrize("name", FIXTURES)
def test_three_builders_agree(name):
    a, b, c = all_meshes(name)
    for m in (b, c):
        assert np.array_equal(m.face_vrtx_array, a.face_vrtx_array)
        assert np.array_equal(m.face_regn_array, a.face_regn_array)
        assert m.vrtx_face_csr == a.vrtx_face_csr
        for r in range(a.n_region()):
            # same cyclic list of faces; the builder from faces starts
            # from the face of smallest index
            fa, fm = a.get_regn_face(r).tolist(), m.get_regn_face(r).tolist()
            k = fa.index(fm[0])
            assert fa[k:] + fa[:k] == fm
            assert fm[0] == min(fm) or m is c


@pytest.mark.parametrize("name", FIXTURES)
def test_face_numbering_and_orientation(name):
    mesh = build_mesh2d(*FIXTURES[name][0]())
    keys = np.sort(mesh.face_vrtx_array, axis=1)
    assert np.array_equal(keys, keys[np.lexsort((keys[:, 1], keys[:, 0]))])
    fr = mesh.face_regn_array
    inner = fr[:, 1] != UNSET
    assert np.all(fr[inner, 0] < fr[inner, 1])


@pytest.mark.parametrize("name", CONVEX)
def test_face_normal_points_from_left_to_right(name):
    # convex regions only: the vertex average lies inside each region
    mesh = build_mesh2d(*FIXTURES[name][0]())
    x = mesh.coords
    for f in range(mesh.n_face()):
        a, b = mesh.get_face_vrtx(f)
        t = x[b] - x[a]
        normal = np.array([t[1], -t[0]])
        mid = 0.5 * (x[a] + x[b])
        left = mesh.face_regn(f, 0)
        assert np.dot(normal, mid - x[mesh.get_regn_vrtx(left)].mean(0)) > 0
        right = mesh.face_regn(f, 1)
        if right != UNSET:
            c = x[mesh.get_regn_vrtx(right)].mean(0)
            assert np.dot(normal, c - mid) > 0


@pytest.mark.parametrize("name", FIXTURES)
def test_synchronized_lists(name):
    for mesh in all_meshes(name):
        fv = mesh.face_vrtx_array
        for r in range(mesh.n_region()):
            fs = mesh.get_regn_face(r)
            vs = mesh.get_regn_vrtx(r)
            rr = mesh.get_regn_regn(r)
            n = fs.size
            assert vs.size == rr.size == n == mesh.n_regn_face(r)
            for j in range(n):
                f = fs[j]
                # vertex j starts face j, as seen by region r
                start = fv[f, 0] if mesh.ok_regn_face(r, j) else fv[f, 1]
                assert vs[j] == start
                assert {int(vs[j]), int(vs[(j + 1) % n])} == set(
                    fv[f].tolist())
                # neighbour j is across face j
                other = [g for g in mesh.get_face_regn(f) if g != r]
                assert rr[j] == (other[0] if other else UNSET)
                assert mesh.get_local_regn_face(r, f) == j
        for v in range(mesh.n_vertex()):
            fs = mesh.get_vrtx_face(v)
            vv = mesh.get_vrtx_vrtx(v)
            assert fs.size == vv.size == mesh.n_vrtx_vrtx(v)
            for j, f in enumerate(fs):
                assert mesh.vrtx_vrtx(v, j) == vv[j]
                assert {int(v), int(vv[j])} == set(fv[f].tolist())
                assert mesh.ok_vrtx_face(v, j) == (fv[f, 0] == v)


def test_reproduces_the_mesh_file_layout():
    """The builder from regions reproduces the face numbering, the face
    directions and the region-face lists of the 2 x 2 grid written as
    in the files of the Mesh-Quads-Remapped family."""
    data = grid_2x2_full()
    mesh = build_mesh2d(data["coords"], data["regn_vrtx"])
    assert np.array_equal(mesh.face_vrtx_array, data["face_vrtx"])
    expected = np.where(data["face_regn"] < 0, UNSET, data["face_regn"])
    assert np.array_equal(mesh.face_regn_array, expected)
    assert mesh.regn_face_csr.to_lists() == data["regn_face"]
    full = build_mesh2d_full(**data)
    assert np.array_equal(full.face_regn_array, expected)


def test_relations_of_the_two_triangles():
    mesh = build_mesh2d(*two_triangles())
    (f,) = [f for f in range(mesh.n_face()) if mesh.is_internal_face(f)]
    assert mesh.get_face_vrtx(f).tolist() == [2, 0]
    assert mesh.get_face_regn(f).tolist() == [0, 1]
    assert mesh.get_regn_regn(0).tolist() == [UNSET, UNSET, 1]
    assert mesh.get_regn_regn(1).tolist() == [0, UNSET, UNSET]
    b = mesh.bnd_face_list[0]
    assert mesh.get_face_regn(b).size == 1
    assert mesh.n_face_regn(b) == 2 and mesh.n_face_vrtx(b) == 2
    assert mesh.get_vrtx_regn(0).tolist() == [0, 1]
    # faces in lexicographic order: (0,1) (0,2) (0,3) (1,2) (2,3)
    assert f == 1
    assert sorted(mesh.get_face_face(f).tolist()) == [0, 2, 3, 4]


def test_hanging_node():
    mesh = build_mesh2d(*hanging_node())
    assert mesh.n_regn_face(0) == 5
    assert mesh.get_vrtx_regn(2).tolist() == [0, 1, 2]
    assert mesh.n_vrtx_face(2) == 3
    assert mesh.is_internal_vrtx(2)
    assert mesh.is_boundary_vrtx(1)
    assert mesh.n_bregion() == 3
    assert [mesh.get_bnd_regn(i) for i in range(3)] == [0, 1, 2]


def test_boundary_lists_are_sorted():
    mesh = build_mesh2d(*grid_2x2())
    for lst in (mesh.bnd_face_list, mesh.bnd_vrtx_list, mesh.bnd_regn_list):
        assert np.all(np.diff(lst) > 0)
    assert mesh.is_internal_vrtx(4) and mesh.n_bvertex() == 8
    assert mesh.get_bnd_face(0) == mesh.bnd_face_list[0]


def test_external_flags():
    coords, regions = grid_2x2()
    mesh = build_mesh2d(coords, regions, fR=[1, 1, 2, 2])
    assert mesh.get_fR(2) == 2
    assert mesh.get_fV(0) == UNSET and mesh.get_fF(0) == UNSET
    mesh.set_fV(4, 7)
    assert mesh.get_fV(4) == 7
    mesh.set_position_flags()
    assert mesh.get_fV(4) == flag_INTERNAL
    assert mesh.get_fV(0) == flag_BOUNDARY
    assert mesh.get_fF(mesh.bnd_face_list[0]) == flag_BOUNDARY
    assert mesh.get_fR(0) == flag_BOUNDARY
    mesh.reset_internal_flags()
    assert np.all(mesh.fR == UNSET)
    m2 = build_mesh2d_from_faces(mesh.coords, mesh.face_vrtx_array,
                                 mesh.face_regn_array, fF=np.arange(12))
    assert m2.get_fF(5) == 5 and m2.get_fR(0) == UNSET
    with pytest.raises(ValueError):
        build_mesh2d(coords, regions, fR=[1, 2])


def test_mesh_name():
    mesh = build_mesh2d(*unit_square(), name="square")
    assert mesh.get_mesh_name() == "square"
    mesh.set_mesh_name("renamed")
    assert "renamed" in repr(mesh)


def test_datasets_are_read_only():
    mesh = build_mesh2d(*unit_square())
    with pytest.raises(ValueError):
        mesh.coords[0, 0] = 1.0
    with pytest.raises(ValueError):
        mesh.face_regn_array[0, 1] = 0
    with pytest.raises(ValueError):
        mesh.get_regn_face(0)[0] = 2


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


def test_from_faces_reverses_faces_with_larger_region_on_the_left():
    mesh = build_mesh2d(*grid_2x2())
    fv = mesh.face_vrtx_array.copy()
    fr = mesh.face_regn_array.copy()
    inner = np.flatnonzero(fr[:, 1] != UNSET)
    fv[inner] = fv[inner, ::-1]
    fr[inner] = fr[inner, ::-1]
    again = build_mesh2d_from_faces(mesh.coords, fv, fr)
    assert np.array_equal(again.face_vrtx_array, mesh.face_vrtx_array)
    assert np.array_equal(again.face_regn_array, mesh.face_regn_array)
    assert check_mesh2d(again) == []


def test_from_faces_rejects_broken_input():
    mesh = build_mesh2d(*grid_2x2())
    fv = mesh.face_vrtx_array.copy()
    fr = mesh.face_regn_array.copy()
    b = mesh.bnd_face_list[0]
    bad_fv = fv.copy()
    bad_fv[b] = bad_fv[b, ::-1]  # boundary face with the wrong direction
    with pytest.raises(MeshError, match="closed curve"):
        build_mesh2d_from_faces(mesh.coords, bad_fv, fr)
    with pytest.raises(MeshError):
        build_mesh2d_from_faces(mesh.coords, fv[1:], fr[1:])


def test_full_rejects_inconsistent_input():
    data = grid_2x2_full()
    bad = dict(data)
    fr = data["face_regn"].copy()
    fr[3] = fr[3][::-1]  # larger region on the left
    bad["face_regn"] = fr
    with pytest.raises(MeshError, match="larger index"):
        build_mesh2d_full(**bad)
    bad = dict(data)
    rf = [row[:] for row in data["regn_face"]]
    rf[0][0], rf[0][1] = rf[0][1], rf[0][0]
    bad["regn_face"] = rf
    with pytest.raises(MeshError):
        build_mesh2d_full(**bad)
