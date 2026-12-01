import gzip
import io
from pathlib import Path

import numpy as np
import pytest
from meshes2d import hanging_node, l_shaped_cell, remapped_quads, unit_square

from meshmanager import UNSET, MeshError, build_mesh2d, check_mesh2d
from meshmanager.io import (
    parse_mesh_durham,
    read_mesh_durham,
    write_mesh_durham,
)

DATA = Path(__file__).parent / "data"
FILES = {"quads-remapped-5x5.mesh": (36, 60, 25),
         "quads-remapped-80x80.mesh.gz": (6561, 12960, 6400)}


def original_text(fname):
    if fname.endswith(".gz"):
        with gzip.open(DATA / fname, "rt") as f:
            return f.read()
    return (DATA / fname).read_text()


def original_header(text):
    return [s[2:] for s in text.splitlines()[:6]]


def same_mesh(a, b):
    return (np.array_equal(a.coords, b.coords)
            and np.array_equal(a.face_vrtx_array, b.face_vrtx_array)
            and np.array_equal(a.face_regn_array, b.face_regn_array)
            and a.regn_face_csr == b.regn_face_csr
            and a.regn_vrtx_csr == b.regn_vrtx_csr)


@pytest.mark.parametrize("fname", FILES)
def test_reference_files_in_all_modes(fname):
    meshes = [read_mesh_durham(DATA / fname, mode=m)
              for m in ("auto", "regions", "faces", "full")]
    m = meshes[0]
    assert (m.n_vertex(), m.n_face(), m.n_region()) == FILES[fname]
    assert m.get_mesh_name() == fname.removesuffix(".gz")[:-5]
    assert check_mesh2d(m) == []
    assert m.regn_area_array.sum() == pytest.approx(1.0)
    for other in meshes[1:]:
        assert same_mesh(m, other)


@pytest.mark.parametrize("fname", FILES)
def test_face_numbering_is_the_one_of_the_file(fname):
    data = parse_mesh_durham(DATA / fname)
    m = read_mesh_durham(DATA / fname, mode="full")
    assert data["offset"] == 1 and data["version"] == "1.00"
    assert np.array_equal(m.face_vrtx_array, data["face_vrtx"])
    assert np.array_equal(m.face_regn_array, data["face_regn"])
    assert np.all(data["face_regn"][:, 0] >= 0)
    assert np.count_nonzero(data["face_regn"][:, 1] == UNSET) \
        == m.n_bface()


@pytest.mark.parametrize("fname", FILES)
def test_writer_reproduces_the_reference_files(fname):
    text = original_text(fname)
    m = read_mesh_durham(DATA / fname)
    out = io.StringIO()
    write_mesh_durham(m, out, precision=14, header=original_header(text))
    assert out.getvalue() == text


ROUND_TRIP = {"unit_square": unit_square, "l_shaped_cell": l_shaped_cell,
              "hanging_node": hanging_node,
              "remapped_7": lambda: remapped_quads(7, w=0.0731)}


@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("name", ROUND_TRIP)
def test_round_trip(name, offset):
    m = build_mesh2d(*ROUND_TRIP[name](), name=name)
    out = io.StringIO()
    write_mesh_durham(m, out, offset=offset)
    out.seek(0)
    back = read_mesh_durham(out, name=name)
    assert same_mesh(m, back)          # coordinates bit for bit
    assert back.get_mesh_name() == name
    assert back.get_fR(0) == UNSET


def test_round_trip_through_files(tmp_path):
    m = build_mesh2d(*remapped_quads(5), name="q5")
    for fname in ("q5.mesh", "q5.mesh.gz"):
        write_mesh_durham(m, tmp_path / fname)
        back = read_mesh_durham(tmp_path / fname)
        assert same_mesh(m, back)
        assert back.get_mesh_name() == "q5"
    assert gzip.open(tmp_path / "q5.mesh.gz", "rt").read() \
        == (tmp_path / "q5.mesh").read_text()


def test_default_header():
    m = build_mesh2d(*unit_square(), name="square")
    out = io.StringIO()
    write_mesh_durham(m, out, offset=0)
    lines = out.getvalue().splitlines()
    assert lines[0] == "# mesh in Durham's format"
    assert lines[1].startswith("# written by meshmanager ")
    assert lines[2] == "# mesh name: square"
    assert "OFFSET 0" in lines
    assert sum(s.endswith("\t-1") for s in lines) == 4


SQUARE = """\
MESH 1.00
POINTS 4
  0 0
  1 0
  1 1
  0 1
CELLS_POINTS 1
  4  0 1 2 3
"""


def test_missing_offset_means_zero():
    m = read_mesh_durham(io.StringIO(SQUARE))
    assert parse_mesh_durham(io.StringIO(SQUARE))["offset"] == 0
    assert m.n_face() == 4 and m.get_regn_measure(0) == 1.0
    assert m.get_mesh_name() == "mesh-2D"


def broken(old, new):
    return SQUARE.replace(old, new, 1)


EDGES = """\
OFFSET 1
POINTS 3
  0 0
  1 0
  0 1
EDGES 3
  1 2 1 0
  2 3 1 0
  3 1 1 0
"""

BROKEN = [
    (broken("MESH 1.00", "MESH 1.00\nFOO 3"), "line 2: unknown keyword"),
    (broken("CELLS_POINTS 1", "CELLS_POINTS 2"), "unexpected end of file"),
    (broken("  1 0\n", "  1 0 7\n"), "line 4: expected 2 coordinates"),
    (broken("  1 1\n", "  1 a\n"), "line 5: coordinates must be numbers"),
    (broken("POINTS 4", "POINTS four"), "count of POINTS must be"),
    (broken("  4  0 1 2 3", "  4  0 1 2 4"), "line 8: vertex index 4"),
    (broken("  4  0 1 2 3", "  4  0 1 2"), "count n followed by exactly"),
    (broken("  4  0 1 2 3", "  4  0 1 2 x"), "an index must be"),
    (SQUARE + "MESH 2\n", "keyword MESH appears twice"),
    (SQUARE + "OFFSET 1\n", "OFFSET must precede the sections"),
    ("MESH 1.00\n", "section POINTS is missing"),
    (SQUARE + "CELLS_EDGES 2\n  1 1\n  1 2\n", "different counts"),
    (EDGES.replace("  2 3 1 0", "  2 3 0 1"), "line 8: the edge has no cell"),
    (EDGES.replace("  2 3 1 0", "  2 4 1 0"), "line 8: vertex index 4"),
    (EDGES.replace("  2 3 1 0", "  2 3 1"), "expected 4 integers"),
]


@pytest.mark.parametrize(("text", "message"), BROKEN)
def test_broken_files(text, message):
    with pytest.raises(MeshError, match=message):
        read_mesh_durham(io.StringIO(text))


def test_error_message_gives_the_file_name(tmp_path):
    p = tmp_path / "bad.mesh"
    p.write_text(broken("  1 0\n", "  1 0 7\n"))
    with pytest.raises(MeshError, match=r"bad\.mesh, line 4"):
        read_mesh_durham(p)


def test_modes():
    m = read_mesh_durham(io.StringIO(EDGES), mode="faces")
    assert m.n_region() == 1 and m.get_regn_measure(0) == 0.5
    with pytest.raises(MeshError, match="needs section CELLS_POINTS"):
        read_mesh_durham(io.StringIO(EDGES), mode="regions")
    with pytest.raises(MeshError, match="needs section EDGES"):
        read_mesh_durham(io.StringIO(SQUARE), mode="faces")
    with pytest.raises(MeshError, match="mode 'full' needs"):
        read_mesh_durham(io.StringIO(SQUARE), mode="full")
    with pytest.raises(ValueError, match="mode must be one of"):
        read_mesh_durham(io.StringIO(SQUARE), mode="all")


def test_inconsistent_full_description_is_rejected():
    text = (DATA / "quads-remapped-5x5.mesh").read_text()
    bad = text.replace("  4\t1\t4\t12\t2\t", "  4\t1\t4\t2\t12\t", 1)
    with pytest.raises(MeshError):
        read_mesh_durham(io.StringIO(bad))
    # the region-based builder ignores CELLS_EDGES and EDGES
    m = read_mesh_durham(io.StringIO(bad), mode="regions")
    assert check_mesh2d(m) == []
