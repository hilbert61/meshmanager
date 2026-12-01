"""VTK output of two-dimensional meshes (pure Python).

Two formats are written, both as an unstructured grid of polygon cells
(VTK cell type 7) with ``z = 0``:

- ``write_vtk``: legacy ASCII format (``.vtk``);
- ``write_vtu``: XML format (``.vtu``), ASCII or base64-encoded binary.

Data attached to the cells or to the vertices are passed as
dictionaries of named arrays, with one value per item (scalars) or two
or three components per item (vectors; two components are padded with
a zero third component).
"""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from .mesh2d import Mesh2D

__all__ = ["write_vtk", "write_vtu"]

VTK_POLYGON = 7


def _fields(data, n: int, what: str) -> dict[str, np.ndarray]:
    """Check the data arrays and pad 2-component vectors to 3."""
    out = {}
    for name, val in (data or {}).items():
        if not name or any(c.isspace() for c in name):
            raise ValueError(f"invalid {what} data name {name!r}: "
                             "names must be non-empty, without spaces")
        a = np.asarray(val)
        if a.dtype == bool:
            a = a.astype(np.int64)
        if not (np.issubdtype(a.dtype, np.integer)
                or np.issubdtype(a.dtype, np.floating)):
            raise ValueError(f"{what} data {name!r} must be numeric")
        if a.ndim == 2 and a.shape[1] == 2:
            a = np.hstack((a, np.zeros((a.shape[0], 1), dtype=a.dtype)))
        if a.shape not in ((n,), (n, 3)):
            raise ValueError(
                f"{what} data {name!r} must have shape ({n},), ({n}, 2) "
                f"or ({n}, 3); got {a.shape}")
        out[name] = a
    return out


def _data(mesh: Mesh2D, cell_data, point_data, include_flags: bool):
    cd = _fields(cell_data, mesh.n_region(), "cell")
    pd = _fields(point_data, mesh.n_vertex(), "point")
    if include_flags:
        for d, key, val in ((cd, "fR", mesh.fR), (pd, "fV", mesh.fV)):
            if key in d:
                raise ValueError(f"data name {key!r} is reserved for "
                                 "the flags when include_flags=True")
            d[key] = np.asarray(val, dtype=np.int64)
    return cd, pd


def _points3(mesh: Mesh2D) -> np.ndarray:
    return np.hstack((mesh.coords, np.zeros((mesh.n_vertex(), 1))))


def _fmt(a: np.ndarray) -> str:
    if np.issubdtype(a.dtype, np.integer):
        return "%d"
    return "%.17g"


def write_vtk(mesh: Mesh2D, path, cell_data=None, point_data=None,
              include_flags: bool = False) -> None:
    """Write a mesh in the legacy ASCII VTK format.

    Parameters
    ----------
    mesh : Mesh2D
    path : str or Path
        Output file (extension ``.vtk`` recommended).
    cell_data, point_data : dict of str to array_like, optional
        Named arrays with one value (or 2 or 3 components) per region,
        respectively per vertex. Integer arrays are written as ``int``,
        the others as ``double``. Names must not contain spaces.
    include_flags : bool, optional
        Also write the flags ``fR`` (cell data) and ``fV`` (point
        data).
    """
    cd, pd = _data(mesh, cell_data, point_data, include_flags)
    csr = mesh.regn_vrtx_csr
    lines = ["# vtk DataFile Version 3.0",
             (mesh.get_mesh_name() or "mesh")[:255].replace("\n", " "),
             "ASCII", "DATASET UNSTRUCTURED_GRID",
             f"POINTS {mesh.n_vertex()} double"]
    lines += [" ".join(f"{x:.17g}" for x in p) for p in _points3(mesh)]
    nr = mesh.n_region()
    lines.append(f"CELLS {nr} {nr + len(csr.idx)}")
    for r in range(nr):
        row = csr.row(r)
        lines.append(" ".join(str(int(k)) for k in (len(row), *row)))
    lines.append(f"CELL_TYPES {nr}")
    lines += [str(VTK_POLYGON)] * nr
    for head, n, d in (("CELL_DATA", nr, cd),
                       ("POINT_DATA", mesh.n_vertex(), pd)):
        if not d:
            continue
        lines.append(f"{head} {n}")
        for name, a in d.items():
            typ = "int" if np.issubdtype(a.dtype, np.integer) else "double"
            if a.ndim == 1:
                lines += [f"SCALARS {name} {typ} 1",
                          "LOOKUP_TABLE default"]
                lines += [_fmt(a) % x for x in a]
            else:
                lines.append(f"VECTORS {name} {typ}")
                lines += [" ".join(_fmt(a) % x for x in row)
                          for row in a]
    Path(path).write_text("\n".join(lines) + "\n")


_VTU_TYPE = {np.dtype(np.float64): "Float64", np.dtype(np.int64): "Int64",
             np.dtype(np.uint8): "UInt8"}


def _array(name: str, a: np.ndarray, encoding: str, indent: str) -> str:
    if np.issubdtype(a.dtype, np.integer) and a.dtype != np.uint8:
        a = a.astype(np.int64)
    elif np.issubdtype(a.dtype, np.floating):
        a = a.astype(np.float64)
    ncomp = 1 if a.ndim == 1 else a.shape[1]
    head = (f'{indent}<DataArray type="{_VTU_TYPE[a.dtype]}" '
            f'Name="{name}" NumberOfComponents="{ncomp}" ')
    if encoding == "ascii":
        body = " ".join(_fmt(a) % x for x in a.ravel())
        return f'{head}format="ascii">{body}</DataArray>'
    raw = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    data = raw.tobytes()
    blob = np.array([len(data)], dtype="<u8").tobytes() + data
    body = base64.b64encode(blob).decode("ascii")
    return f'{head}format="binary">{body}</DataArray>'


def write_vtu(mesh: Mesh2D, path, cell_data=None, point_data=None,
              include_flags: bool = False,
              encoding: str = "ascii") -> None:
    """Write a mesh in the XML VTK format for unstructured grids.

    Parameters
    ----------
    mesh : Mesh2D
    path : str or Path
        Output file (extension ``.vtu`` recommended).
    cell_data, point_data : dict of str to array_like, optional
        As in ``write_vtk``. Integer arrays are written as ``Int64``,
        the others as ``Float64``.
    include_flags : bool, optional
        Also write the flags ``fR`` and ``fV``.
    encoding : {"ascii", "base64"}
        ``"base64"`` writes the arrays as inline binary data (format
        ``binary``, little-endian, ``UInt64`` header, no compression).
    """
    if encoding not in ("ascii", "base64"):
        raise ValueError("encoding must be 'ascii' or 'base64'")
    if any(c in '<>&"' for c in
           "".join([*(cell_data or {}), *(point_data or {})])):
        raise ValueError("data names must not contain <, >, & or \"")
    cd, pd = _data(mesh, cell_data, point_data, include_flags)
    csr = mesh.regn_vrtx_csr
    nr = mesh.n_region()
    i6 = " " * 8
    out = ['<?xml version="1.0"?>',
           '<VTKFile type="UnstructuredGrid" version="1.0" '
           'byte_order="LittleEndian" header_type="UInt64">',
           "  <UnstructuredGrid>",
           f'    <Piece NumberOfPoints="{mesh.n_vertex()}" '
           f'NumberOfCells="{nr}">']
    for tag, d in (("PointData", pd), ("CellData", cd)):
        if d:
            out.append(f"      <{tag}>")
            out += [_array(k, a, encoding, i6) for k, a in d.items()]
            out.append(f"      </{tag}>")
    out += ["      <Points>",
            _array("Points", _points3(mesh), encoding, i6),
            "      </Points>",
            "      <Cells>",
            _array("connectivity", csr.idx.astype(np.int64), encoding,
                   i6),
            _array("offsets", csr.ptr[1:].astype(np.int64), encoding, i6),
            _array("types", np.full(nr, VTK_POLYGON, dtype=np.uint8),
                   encoding, i6),
            "      </Cells>",
            "    </Piece>",
            "  </UnstructuredGrid>",
            "</VTKFile>"]
    Path(path).write_text("\n".join(out) + "\n")
