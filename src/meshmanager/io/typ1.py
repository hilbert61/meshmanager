"""Reader and writer of the FVCA5 ``typ1`` format.

The format was introduced for the meshes of the FVCA5 benchmark on
anisotropic diffusion problems (2008). It describes meshes made of
triangles and quadrangles. A file has five sections, each made of a
title line, a count line and the items::

     vertices                 x  y
     triangles                v_1  v_2  v_3
     quadrangles              v_1  v_2  v_3  v_4
     edges of the boundary    v_1  v_2
     all edges                v_1  v_2  c_1  c_2

Indices start from 1. The cells are numbered with the triangles first
and the quadrangles next. In the list of all edges ``v_1 < v_2``; the
cell ``c_1`` lies to the left of the edge directed from ``v_1`` to
``v_2`` and ``c_2`` to the right, except on the boundary, where
``c_1`` is the only cell and ``c_2 = 0``.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from ..build2d import MeshError, build_mesh2d
from ..constants import UNSET
from ..mesh2d import Mesh2D

_TITLES = {"vertices": 2, "triangles": 3, "quadrangles": 4,
           "edges of the boundary": 2, "all edges": 4}


def _stem(path) -> str:
    name = Path(path).name
    for ext in (".typ1.txt", ".typ1"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def parse_mesh_typ1(path) -> dict:
    """Read a ``typ1`` file into its sections, without building.

    Parameters
    ----------
    path : str or os.PathLike
        File name.

    Returns
    -------
    dict
        One entry per section found, keyed by its title, as an array
        of shape (count, width) of the values of the file (indices
        start from 1), together with the line numbers of the items
        under the key ``"<title> lines"``.

    Raises
    ------
    MeshError
        On a syntax error (with file name and line number) or a missing
        mandatory section (vertices, triangles, quadrangles).
    """
    src = str(path)
    lines = [(k + 1, s.split()) for k, s in
             enumerate(Path(path).read_text().splitlines()) if s.strip()]
    data: dict = {}
    pos = 0
    while pos < len(lines):
        lineno, tok = lines[pos]
        title = " ".join(tok).lower()
        if title not in _TITLES:
            raise MeshError(f"{src}, line {lineno}: expected a section "
                            f"title, found {' '.join(tok)!r}")
        if title in data:
            raise MeshError(f"{src}, line {lineno}: section {title!r} "
                            f"appears twice")
        if pos + 1 >= len(lines):
            raise MeshError(f"{src}: unexpected end of file after "
                            f"{title!r}")
        cl, ctok = lines[pos + 1]
        if len(ctok) != 1 or not ctok[0].isdigit():
            raise MeshError(f"{src}, line {cl}: expected the number of "
                            f"items of {title!r}")
        n, width = int(ctok[0]), _TITLES[title]
        if pos + 2 + n > len(lines):
            raise MeshError(f"{src}: unexpected end of file while reading "
                            f"{title!r}")
        rows, linenos = [], []
        for lineno, tok in lines[pos + 2: pos + 2 + n]:
            if len(tok) != width:
                raise MeshError(f"{src}, line {lineno}: expected {width} "
                                f"values, found {len(tok)}")
            try:
                rows.append([float(t) if width == 2 and title == "vertices"
                             else int(t) for t in tok])
            except ValueError:
                raise MeshError(f"{src}, line {lineno}: invalid value in "
                                f"{title!r}") from None
            linenos.append(lineno)
        dtype = float if title == "vertices" else np.int64
        data[title] = np.array(rows, dtype=dtype).reshape(n, width)
        data[title + " lines"] = linenos
        pos += 2 + n
    for title in ("vertices", "triangles", "quadrangles"):
        if title not in data:
            raise MeshError(f"{src}: section {title!r} is missing")
    return data


def _check_range(src, arr, linenos, lo, hi, what):
    bad = np.nonzero((arr < lo) | (arr > hi))[0]
    if bad.size:
        k = bad[0]
        raise MeshError(f"{src}, line {linenos[k]}: {what} index out of "
                        f"range")


def read_mesh_typ1(path, name: str | None = None) -> Mesh2D:
    """Read a ``typ1`` file and build the mesh.

    The mesh is built from the triangles and the quadrangles (in this
    order, which is the cell numbering of the format); the faces are
    numbered by the builder. The two edge sections, when present, are
    checked against the mesh: the boundary edges must be the boundary
    faces, and the list of all edges must contain every face once with
    its two cells, in either order.

    Parameters
    ----------
    path : str or os.PathLike
        File name.
    name : str, optional
        Mesh name; by default the file name without ``.typ1.txt``.

    Returns
    -------
    Mesh2D
        The mesh; its external flags are ``UNSET``.

    Raises
    ------
    MeshError
        On a syntax or range error, an invalid mesh (e.g. a clockwise
        cell), or edge sections that disagree with the cells.
    """
    src = str(path)
    d = parse_mesh_typ1(path)
    coords = d["vertices"]
    nv = coords.shape[0]
    cells = []
    for title in ("triangles", "quadrangles"):
        _check_range(src, d[title], d[title + " lines"], 1, nv, "vertex")
        cells += (d[title] - 1).tolist()
    mesh = build_mesh2d(coords, cells,
                        name=_stem(path) if name is None else name)
    fv = np.sort(mesh.face_vrtx_array, axis=1)
    index = {(int(a), int(b)): f for f, (a, b) in enumerate(fv)}

    if "edges of the boundary" in d:
        t = "edges of the boundary"
        rows, linenos = d[t], d[t + " lines"]
        seen = set()
        for (a, b), ln in zip(rows, linenos, strict=True):
            f = index.get((min(a, b) - 1, max(a, b) - 1))
            if f is None or not mesh.is_boundary_face(f) or f in seen:
                raise MeshError(f"{src}, line {ln}: ({a}, {b}) is not a "
                                f"boundary edge of the mesh, or repeated")
            seen.add(f)
        if len(seen) != mesh.n_bface():
            raise MeshError(f"{src}: {len(seen)} boundary edges listed, "
                            f"the mesh has {mesh.n_bface()}")
    if "all edges" in d:
        rows, linenos = d["all edges"], d["all edges lines"]
        nr = mesh.n_region()
        seen = set()
        for (a, b, c1, c2), ln in zip(rows, linenos, strict=True):
            f = index.get((min(a, b) - 1, max(a, b) - 1))
            if f is None or f in seen:
                raise MeshError(f"{src}, line {ln}: ({a}, {b}) is not an "
                                f"edge of the mesh, or repeated")
            seen.add(f)
            cs = {c - 1 if 1 <= c <= nr else UNSET for c in (c1, c2)
                  if c != 0}
            regs = {int(r) for r in mesh.face_regn_array[f] if r != UNSET}
            if cs != regs:
                raise MeshError(f"{src}, line {ln}: the cells of edge "
                                f"({a}, {b}) do not match the mesh")
        if len(seen) != mesh.n_face():
            raise MeshError(f"{src}: {len(seen)} edges listed, the mesh "
                            f"has {mesh.n_face()}")
    return mesh


def write_mesh_typ1(mesh: Mesh2D, path,
                    float_format: str = "%24.16e") -> None:
    """Write a mesh of triangles and quadrangles in the ``typ1`` format.

    Parameters
    ----------
    mesh : Mesh2D
        The mesh; every region must have 3 or 4 vertices.
    path : str or os.PathLike
        File name.
    float_format : str, optional
        Format of one coordinate. The default writes 17 significant
        digits, so that reading the file back recovers the coordinates
        exactly; ``"%16.10f"`` reproduces the layout of the FVCA5 files.

    Raises
    ------
    ValueError
        If a region has neither 3 nor 4 vertices.

    Notes
    -----
    The cells are written with the triangles first, so the cell numbers
    of the file follow the region numbers only if the mesh lists its
    triangles before its quadrangles. The edges are sorted by their
    vertex pairs; on interior edges the first cell is the one on the
    left of the edge directed from the smaller to the larger vertex.
    """
    csr = mesh.regn_vrtx_csr
    sizes = csr.lengths()
    if np.any((sizes != 3) & (sizes != 4)):
        raise ValueError("the typ1 format stores only triangles and "
                         "quadrangles")
    order = np.concatenate((np.nonzero(sizes == 3)[0],
                            np.nonzero(sizes == 4)[0]))
    cell = np.empty(mesh.n_region(), dtype=np.int64)
    cell[order] = np.arange(1, mesh.n_region() + 1)

    out = io.StringIO()
    w = out.write
    w(f" vertices\n{mesh.n_vertex():12d}\n")
    fmt = float_format + float_format + "\n"
    for x, y in mesh.coords:
        w(fmt % (x, y))
    for title, k in ((" triangles ", 3), (" quadrangles ", 4)):
        rows = [r for r in order if sizes[r] == k]
        w(f"{title}\n{len(rows):12d}\n")
        for r in rows:
            w("".join(f"{v + 1:8d}" for v in csr.row(r)) + "\n")

    fv, fr = mesh.face_vrtx_array, mesh.face_regn_array
    edges = []
    for f in range(mesh.n_face()):
        (v0, v1), (r0, r1) = fv[f], fr[f]
        if r1 == UNSET:
            c1, c2 = cell[r0], 0
        else:
            c1, c2 = (cell[r0], cell[r1]) if v0 < v1 \
                else (cell[r1], cell[r0])
        edges.append((min(v0, v1) + 1, max(v0, v1) + 1, c1, c2))
    edges.sort()
    bnd = [(a, b) for a, b, _, c2 in edges if c2 == 0]
    w(f" edges of the boundary \n{len(bnd):12d}\n")
    for a, b in bnd:
        w(f"{a:8d}{b:8d}\n")
    w(f" all edges\n{len(edges):12d}\n")
    for e in edges:
        w("".join(f"{v:8d}" for v in e) + "\n")
    Path(path).write_text(out.getvalue())


__all__ = ["parse_mesh_typ1", "read_mesh_typ1", "write_mesh_typ1"]
