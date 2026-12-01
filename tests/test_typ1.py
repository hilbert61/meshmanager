from pathlib import Path

import numpy as np
import pytest
from meshes2d import hanging_node, remapped_quads, two_triangles, unit_square

from meshmanager import MeshError, build_mesh2d, check_mesh2d
from meshmanager.io import (
    parse_mesh_typ1,
    read_mesh_general,
    read_mesh_typ1,
    write_mesh_typ1,
)

DATA = Path(__file__).parent / "data"
MESH1_1 = DATA / "mesh1_1.typ1.txt"


def same_mesh(a, b):
    return (np.array_equal(a.coords, b.coords)
            and np.array_equal(a.face_vrtx_array, b.face_vrtx_array)
            and np.array_equal(a.face_regn_array, b.face_regn_array)
            and a.regn_vrtx_csr == b.regn_vrtx_csr)


def sections(text):
    """Split a typ1 text into its sections (title -> list of lines)."""
    out, title = {}, None
    for line in text.splitlines():
        if line.strip() and not line.split()[0].lstrip("-").isdigit() \
                and not line.strip()[0].isdigit():
            title = line.strip()
            out[title] = []
        else:
            out[title].append(line)
    return out


def test_reference_mesh():
    m = read_mesh_typ1(MESH1_1)
    assert m.get_mesh_name() == "mesh1_1"
    assert (m.n_vertex(), m.n_face(), m.n_region()) == (37, 92, 56)
    assert check_mesh2d(m) == []
    assert m.regn_area_array.sum() == pytest.approx(1.0)
    assert m.n_bface() == 16


def test_same_mesh_as_the_general_format_version():
    assert same_mesh(read_mesh_typ1(MESH1_1),
                     read_mesh_general(DATA / "mesh1_1"))


def test_writer_reproduces_the_reference_file(tmp_path):
    out = tmp_path / "w.typ1.txt"
    write_mesh_typ1(read_mesh_typ1(MESH1_1), out, float_format="%16.10f")
    new, old = sections(out.read_text()), sections(MESH1_1.read_text())
    assert new.keys() == old.keys()
    bnd = "edges of the boundary"
    for title in new:
        if title == bnd:
            pairs = [{int(t) for t in s.split()} for s in old[title][1:]]
            assert sorted(map(sorted, pairs)) == \
                [list(map(int, s.split())) for s in new[title][1:]]
        else:
            assert new[title] == old[title]


MESHES = {"unit_square": unit_square, "two_triangles": two_triangles,
          "remapped_5": lambda: remapped_quads(5, w=0.0619)}


@pytest.mark.parametrize("name", MESHES)
def test_round_trip(tmp_path, name):
    m = build_mesh2d(*MESHES[name](), name=name)
    write_mesh_typ1(m, tmp_path / f"{name}.typ1.txt")
    back = read_mesh_typ1(tmp_path / f"{name}.typ1.txt")
    assert same_mesh(m, back)
    assert back.get_mesh_name() == name


def test_triangles_are_numbered_first(tmp_path):
    coords = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]
    m = build_mesh2d(coords, [[0, 1, 4, 3], [1, 2, 5], [1, 5, 4]])
    write_mesh_typ1(m, tmp_path / "mix.typ1.txt")
    back = read_mesh_typ1(tmp_path / "mix.typ1.txt")
    assert back.regn_vrtx_csr.to_lists() == [[1, 2, 5], [1, 5, 4],
                                             [0, 1, 4, 3]]
    assert check_mesh2d(back) == []


def test_only_triangles_and_quadrangles(tmp_path):
    m = build_mesh2d(*hanging_node())       # has a pentagon
    with pytest.raises(ValueError, match="only triangles and quadr"):
        write_mesh_typ1(m, tmp_path / "x.typ1.txt")


def test_parse():
    d = parse_mesh_typ1(MESH1_1)
    assert d["vertices"].shape == (37, 2)
    assert d["triangles"].shape == (56, 3)
    assert d["quadrangles"].shape == (0, 4)
    assert d["all edges"][0].tolist() == [1, 2, 1, 37]
    assert d["all edges lines"][0] == 120


TEXT = MESH1_1.read_text()

BROKEN = [
    (TEXT.replace(" vertices", " points", 1), "line 1: expected a section"),
    (TEXT.replace("          37\n", "          38\n", 1),
     "line 40: expected 2 values"),
    (TEXT.replace("    0.2500000000    0.5000000000\n",
                  "    0.2500000000    abc\n", 1), "invalid value"),
    (TEXT.replace("       1       2       9\n", "       1       2      99\n",
                  1), "line 42: vertex index out of range"),
    (TEXT.replace("       1       2       9\n", "       1       9       2\n",
                  1), "negative|clockwise|orient"),
    (TEXT.split(" quadrangles")[0], "section 'quadrangles' is missing"),
    (TEXT.replace("       1       8\n", "       1       2\n", 1),
     "line 102: \\(1, 2\\) is not a boundary edge"),
    (TEXT.replace("       1       2       1      37\n",
                  "       1       2       1      36\n", 1),
     "line 120: the cells of edge \\(1, 2\\)"),
    (TEXT.replace("       1       2       1      37\n",
                  "       1       7       1      37\n", 1),
     "line 120: \\(1, 7\\) is not an edge"),
    (TEXT + " all edges\n           0\n", "appears twice"),
    (TEXT.rsplit("\n", 4)[0], "unexpected end of file while reading"),
]


@pytest.mark.parametrize(("text", "message"), BROKEN)
def test_broken_files(tmp_path, text, message):
    p = tmp_path / "b.typ1.txt"
    p.write_text(text)
    with pytest.raises(MeshError, match=message):
        read_mesh_typ1(p)


def test_edge_sections_are_optional(tmp_path):
    p = tmp_path / "short.typ1.txt"
    p.write_text(TEXT.split(" edges of the boundary")[0])
    assert same_mesh(read_mesh_typ1(p), read_mesh_typ1(MESH1_1))
