import base64
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from meshmanager.generators import quad_mesh, voronoi_mesh
from meshmanager.vtk import write_vtk, write_vtu


def mesh_and_data():
    m = voronoi_mesh(25, seed=5, lloyd=1)
    for v in range(m.n_vertex()):
        m.set_fV(v, 10 + v)
    for r in range(m.n_region()):
        m.set_fR(r, 20 + r)
    cd = {"area": m.regn_area_array, "centroid": m.regn_coords_array}
    pd = {"id": np.arange(m.n_vertex()),
          "xyz": np.hstack((m.coords, np.ones((m.n_vertex(), 1))))}
    return m, cd, pd


def read_legacy(path):
    tok = open(path).read().split("\n")
    assert tok[0] == "# vtk DataFile Version 3.0"
    assert tok[2:4] == ["ASCII", "DATASET UNSTRUCTURED_GRID"]
    words = " ".join(tok[4:]).split()
    out = {"cell": {}, "point": {}}
    i, section = 0, None
    while i < len(words):
        w = words[i]
        if w == "POINTS":
            n = int(words[i + 1])
            out["points"] = np.array(words[i + 3:i + 3 + 3 * n],
                                     float).reshape(n, 3)
            i += 3 + 3 * n
        elif w == "CELLS":
            n, size = int(words[i + 1]), int(words[i + 2])
            flat = [int(x) for x in words[i + 3:i + 3 + size]]
            cells, k = [], 0
            for _ in range(n):
                cells.append(flat[k + 1:k + 1 + flat[k]])
                k += flat[k] + 1
            out["cells"] = cells
            i += 3 + size
        elif w == "CELL_TYPES":
            n = int(words[i + 1])
            out["types"] = [int(x) for x in words[i + 2:i + 2 + n]]
            i += 2 + n
        elif w in ("CELL_DATA", "POINT_DATA"):
            section = "cell" if w == "CELL_DATA" else "point"
            count = int(words[i + 1])
            i += 2
        elif w == "SCALARS":
            name, typ = words[i + 1], words[i + 2]
            assert words[i + 4:i + 6] == ["LOOKUP_TABLE", "default"]
            v = np.array(words[i + 6:i + 6 + count], float)
            out[section][name] = (typ, v)
            i += 6 + count
        elif w == "VECTORS":
            name, typ = words[i + 1], words[i + 2]
            v = np.array(words[i + 3:i + 3 + 3 * count],
                         float).reshape(count, 3)
            out[section][name] = (typ, v)
            i += 3 + 3 * count
        else:
            raise AssertionError(f"unexpected token {w}")
    return out


def read_xml(path):
    root = ET.parse(path).getroot()
    assert root.get("type") == "UnstructuredGrid"
    assert root.get("byte_order") == "LittleEndian"
    piece = root.find("UnstructuredGrid/Piece")
    dt = {"Float64": "<f8", "Int64": "<i8", "UInt8": "u1"}

    def arr(e):
        nc = int(e.get("NumberOfComponents"))
        if e.get("format") == "ascii":
            a = np.array(e.text.split(), dtype=dt[e.get("type")])
        else:
            raw = base64.b64decode(e.text)
            nbytes = int(np.frombuffer(raw[:8], "<u8")[0])
            assert nbytes == len(raw) - 8
            a = np.frombuffer(raw[8:], dtype=dt[e.get("type")])
        return (e.get("type"), a.reshape(-1, nc) if nc > 1 else a)

    out = {"npts": int(piece.get("NumberOfPoints")),
           "ncells": int(piece.get("NumberOfCells"))}
    for tag in ("Points", "Cells", "PointData", "CellData"):
        node = piece.find(tag)
        out[tag] = {} if node is None else \
            {e.get("Name"): arr(e) for e in node.findall("DataArray")}
    return out


def test_write_vtk(tmp_path):
    m, cd, pd = mesh_and_data()
    p = tmp_path / "m.vtk"
    write_vtk(m, p, cell_data=cd, point_data=pd, include_flags=True)
    f = read_legacy(p)
    assert np.array_equal(f["points"][:, :2], m.coords)
    assert np.all(f["points"][:, 2] == 0)
    assert f["cells"] == m.regn_vrtx_csr.to_lists()
    assert f["types"] == [7] * m.n_region()
    assert f["cell"]["area"][0] == "double"
    assert np.array_equal(f["cell"]["area"][1], m.regn_area_array)
    assert np.array_equal(f["cell"]["centroid"][1][:, :2],
                          m.regn_coords_array)
    assert np.all(f["cell"]["centroid"][1][:, 2] == 0)
    assert f["cell"]["fR"][0] == "int"
    assert np.array_equal(f["cell"]["fR"][1], m.fR)
    assert f["point"]["id"][0] == "int"
    assert np.array_equal(f["point"]["fV"][1], m.fV)
    assert np.array_equal(f["point"]["xyz"][1][:, 2], np.ones(m.n_vertex()))
    assert open(p).read().split("\n")[1] == m.get_mesh_name()


def test_write_vtk_without_data(tmp_path):
    m = quad_mesh(2)
    write_vtk(m, tmp_path / "q.vtk")
    text = (tmp_path / "q.vtk").read_text()
    assert "CELLS 4 20" in text and "CELL_DATA" not in text


@pytest.mark.parametrize("encoding", ["ascii", "base64"])
def test_write_vtu(tmp_path, encoding):
    m, cd, pd = mesh_and_data()
    p = tmp_path / "m.vtu"
    write_vtu(m, p, cell_data=cd, point_data=pd, include_flags=True,
              encoding=encoding)
    f = read_xml(p)
    assert (f["npts"], f["ncells"]) == (m.n_vertex(), m.n_region())
    typ, pts = f["Points"]["Points"]
    assert typ == "Float64" and np.array_equal(pts[:, :2], m.coords)
    csr = m.regn_vrtx_csr
    assert np.array_equal(f["Cells"]["connectivity"][1], csr.idx)
    assert np.array_equal(f["Cells"]["offsets"][1], csr.ptr[1:])
    assert f["Cells"]["types"][0] == "UInt8"
    assert np.all(f["Cells"]["types"][1] == 7)
    assert np.array_equal(f["CellData"]["area"][1], m.regn_area_array)
    assert np.array_equal(f["CellData"]["centroid"][1][:, :2],
                          m.regn_coords_array)
    assert f["CellData"]["fR"][0] == "Int64"
    assert np.array_equal(f["CellData"]["fR"][1], m.fR)
    assert np.array_equal(f["PointData"]["id"][1], np.arange(m.n_vertex()))
    assert np.array_equal(f["PointData"]["fV"][1], m.fV)


def test_meshio_reads_the_files(tmp_path):
    meshio = pytest.importorskip("meshio")
    m, cd, pd = mesh_and_data()
    for name, kw in (("a.vtk", {}), ("a.vtu", {}),
                     ("b.vtu", {"encoding": "base64"})):
        p = tmp_path / name
        writer = write_vtk if name.endswith("vtk") else write_vtu
        writer(m, p, cell_data=cd, point_data=pd, **kw)
        r = meshio.read(p)
        assert np.array_equal(r.points[:, :2], m.coords)
        cells = sorted(tuple(c) for b in r.cells for c in b.data)
        assert cells == sorted(map(tuple, m.regn_vrtx_csr.to_lists()))
        assert np.array_equal(np.ravel(r.point_data["id"]),
                              np.arange(m.n_vertex()))
        # meshio 5 drops the cell data of polygon cells in legacy files
        if name.endswith("vtu"):
            area = np.concatenate([np.ravel(a) for a in r.cell_data["area"]])
            assert sorted(area) == pytest.approx(sorted(m.regn_area_array))


def test_errors(tmp_path):
    m = quad_mesh(2)
    p = tmp_path / "e.vtk"
    with pytest.raises(ValueError, match="shape"):
        write_vtk(m, p, cell_data={"a": np.ones(5)})
    with pytest.raises(ValueError, match="spaces"):
        write_vtk(m, p, cell_data={"a b": np.ones(4)})
    with pytest.raises(ValueError, match="numeric"):
        write_vtu(m, p, point_data={"s": np.array(["x"] * 9)})
    with pytest.raises(ValueError, match="reserved"):
        write_vtk(m, p, cell_data={"fR": np.ones(4)}, include_flags=True)
    with pytest.raises(ValueError, match="encoding"):
        write_vtu(m, p, encoding="zlib")
    with pytest.raises(ValueError, match="must not contain"):
        write_vtu(m, p, cell_data={"a<b": np.ones(4)})
