from pathlib import Path

import numpy as np
import pytest
from meshes2d import hanging_node, l_shaped_cell, remapped_quads, unit_square

from meshmanager import (
    UNSET,
    MeshError,
    build_mesh2d,
    check_mesh2d,
    euler_characteristic,
)
from meshmanager.io import read_mesh_general, write_mesh_general

DATA = Path(__file__).parent / "data"


def same_mesh(a, b):
    return (np.array_equal(a.coords, b.coords)
            and np.array_equal(a.face_vrtx_array, b.face_vrtx_array)
            and np.array_equal(a.face_regn_array, b.face_regn_array)
            and a.regn_vrtx_csr == b.regn_vrtx_csr
            and np.array_equal(a.fV, b.fV) and np.array_equal(a.fR, b.fR))


@pytest.mark.parametrize("arg", ["mesh1_0", "mesh1_0.node", "mesh1_0.ele"])
def test_reference_mesh(arg):
    m = read_mesh_general(DATA / arg)
    assert m.get_mesh_name() == "mesh1_0"
    assert (m.n_vertex(), m.n_face(), m.n_region()) == (12, 25, 14)
    assert check_mesh2d(m) == []
    assert euler_characteristic(m) == 1
    assert np.all(m.regn_area_array > 0.0)        # counterclockwise
    assert m.regn_area_array.sum() == pytest.approx(1.0)
    assert m.coords_R(0).tolist() == pytest.approx([0.8 / 3, 0.1])
    assert np.all(m.fV == UNSET) and np.all(m.fR == UNSET)
    assert m.n_bface() == 8


def test_explicit_offset_must_match_the_ids():
    with pytest.raises(MeshError, match="vertex id 1, expected 0"):
        read_mesh_general(DATA / "mesh1_0", offset=0)


MESHES = {"unit_square": unit_square, "l_shaped_cell": l_shaped_cell,
          "hanging_node": hanging_node,
          "remapped_6": lambda: remapped_quads(6, w=0.0713)}


@pytest.mark.parametrize("markers", [False, True])
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("name", MESHES)
def test_round_trip(tmp_path, name, offset, markers):
    m = build_mesh2d(*MESHES[name](), name=name)
    if markers:
        m.set_fV(0, 7)
        m.set_fR(m.n_region() - 1, -3)
    write_mesh_general(m, tmp_path / name, offset=offset)
    back = read_mesh_general(tmp_path / name)
    assert same_mesh(m, back)
    assert back.get_mesh_name() == name


def test_fixed_and_free_size(tmp_path):
    write_mesh_general(build_mesh2d(*remapped_quads(2)), tmp_path / "q")
    write_mesh_general(build_mesh2d(*hanging_node()), tmp_path / "h")
    assert (tmp_path / "q.ele").read_text().splitlines()[3] == "4  4  0"
    lines = (tmp_path / "h.ele").read_text().splitlines()
    assert lines[3] == "3  0  0"
    assert lines[4].split()[:2] == ["1", "5"]   # id, then size


def test_markers_and_attributes_are_read(tmp_path):
    (tmp_path / "t.node").write_text(
        "% comment\n3 2 1 1\n0 0 0 9.5 4\n1 1 0 9.5 5\n2 0 1 9.5 6\n")
    (tmp_path / "t.ele").write_text("; comment\n1 3 1\n0 0 1 2 8\n")
    m = read_mesh_general(tmp_path / "t")
    assert m.fV.tolist() == [4, 5, 6] and m.fR.tolist() == [8]
    assert m.get_regn_measure(0) == 0.5


NODE = "4 2 0 0\n1 0 0\n2 1 0\n3 1 1\n4 0 1\n"
ELE = "1 0 0\n1 4 1 2 3 4\n"

BROKEN = [
    (NODE.replace("4 2 0 0", "4 3 0 0"), ELE, "line 1: ndim must be 2"),
    (NODE.replace("4 2 0 0", "4 2 0"), ELE, "header must be 'nV ndim"),
    (NODE.replace("2 1 0", "2 1 0 7"), ELE, "line 3: expected 3 values"),
    (NODE.replace("3 1 1", "5 1 1"), ELE, "line 4: vertex id 5, expect"),
    (NODE.replace("3 1 1", "3 1 a"), ELE, "coordinates must be numbers"),
    (NODE.replace("4 0 1\n", ""), ELE, "unexpected end of file"),
    (NODE + "5 2 2\n", ELE, "line 6: unexpected data"),
    (NODE, ELE.replace("1 0 0", "1 0"), "header must be 'nR nodelem"),
    (NODE, ELE.replace("1 4 1 2 3 4", "1 4 1 2 3"), "expected 6 values"),
    (NODE, ELE.replace("1 4 1 2 3 4", "2 4 1 2 3 4"), "region id 2"),
    (NODE, ELE.replace("1 4 1 2 3 4", "1 4 1 2 3 5"), "vertex index 5"),
    (NODE, ELE.replace("1 4 1 2 3 4", "1 2 1 2"), "at least 3 vertices"),
    (NODE, ELE.replace("1 4 1 2 3 4", "1 4 1 2 3 x"), "must be integers"),
    (NODE, ELE.replace("1 0 0", "1 2 0"), "invalid header values"),
    (NODE, "1 4 0\n1 1 4 3 2\n", "clockwise|negative|orient"),
]


@pytest.mark.parametrize(("node", "ele", "message"), BROKEN)
def test_broken_files(tmp_path, node, ele, message):
    (tmp_path / "b.node").write_text(node)
    (tmp_path / "b.ele").write_text(ele)
    with pytest.raises(MeshError, match=message):
        read_mesh_general(tmp_path / "b")


def test_missing_file(tmp_path):
    (tmp_path / "x.node").write_text(NODE)
    with pytest.raises(FileNotFoundError):
        read_mesh_general(tmp_path / "x")
