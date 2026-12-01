"""Reader and writer of the General format (``.node`` and ``.ele``).

The General format generalizes the output of the TRIANGLE mesh
generator to polygonal regions. A mesh is stored in two files with a
common base name.

The ``.node`` file starts with the header ``nV ndim nattr nbmrk``
(``ndim`` must be 2), followed by one line per vertex::

    id  x  y  [nattr attributes]  [marker, if nbmrk = 1]

The ``.ele`` file starts with the header ``nR nodelem nbmrk``. If
``nodelem > 0`` every region has ``nodelem`` vertices (fixed size)
and each line is ``id v_1 ... v_nodelem [marker]``. If ``nodelem = 0``
the size is free and each line is ``id n v_1 ... v_n [marker]``.

Ids are consecutive and start from the offset of the file, which is
the first vertex id unless given explicitly. Vertex markers become
the flags ``fV`` and region markers the flags ``fR``; attributes are
ignored. Lines whose first non-blank character is one of ``# ! % ; $``
are comments.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from ..build2d import MeshError, build_mesh2d
from ..constants import UNSET
from ..mesh2d import Mesh2D

_COMMENT = tuple("#!%;$")


def _base(basename) -> str:
    s = str(basename)
    for ext in (".node", ".ele"):
        if s.endswith(ext):
            return s[: -len(ext)]
    return s


def _lines(path: str):
    text = Path(path).read_text()
    return [(k + 1, s.split()) for k, s in enumerate(text.splitlines())
            if s.strip() and not s.lstrip().startswith(_COMMENT)]


def _ints(path, lineno, tokens, what):
    try:
        return [int(t) for t in tokens]
    except ValueError:
        raise MeshError(f"{path}, line {lineno}: {what} must be "
                        f"integers") from None


def _take(path, items, k, what):
    if k >= len(items):
        raise MeshError(f"{path}: unexpected end of file while reading "
                        f"{what}")
    return items[k]


def _check_extra(path, items, k):
    if k < len(items):
        raise MeshError(f"{path}, line {items[k][0]}: unexpected data "
                        f"after the last item")


def _read_node(path, offset):
    items = _lines(path)
    lineno, tok = _take(path, items, 0, "the header")
    if len(tok) != 4:
        raise MeshError(f"{path}, line {lineno}: the header must be "
                        f"'nV ndim nattr nbmrk'")
    nv, ndim, nattr, nbmrk = _ints(path, lineno, tok, "the header")
    if ndim != 2:
        raise MeshError(f"{path}, line {lineno}: ndim must be 2, "
                        f"found {ndim}")
    if nv < 1 or nattr < 0 or nbmrk not in (0, 1):
        raise MeshError(f"{path}, line {lineno}: invalid header values")
    coords = np.empty((nv, 2))
    flag_v = np.full(nv, UNSET, dtype=np.int64)
    width = 3 + nattr + nbmrk
    for i in range(nv):
        lineno, tok = _take(path, items, i + 1, "the vertices")
        if len(tok) != width:
            raise MeshError(f"{path}, line {lineno}: expected {width} "
                            f"values, found {len(tok)}")
        (vid,) = _ints(path, lineno, tok[:1], "the vertex id")
        if i == 0 and offset is None:
            offset = vid
        if vid != offset + i:
            raise MeshError(f"{path}, line {lineno}: vertex id {vid}, "
                            f"expected {offset + i}")
        try:
            coords[i] = float(tok[1]), float(tok[2])
        except ValueError:
            raise MeshError(f"{path}, line {lineno}: coordinates must "
                            f"be numbers") from None
        if nbmrk:
            (flag_v[i],) = _ints(path, lineno, tok[-1:], "the marker")
    _check_extra(path, items, nv + 1)
    return coords, flag_v, offset, bool(nbmrk)


def _read_ele(path, offset, nv):
    items = _lines(path)
    lineno, tok = _take(path, items, 0, "the header")
    if len(tok) != 3:
        raise MeshError(f"{path}, line {lineno}: the header must be "
                        f"'nR nodelem nbmrk'")
    nr, nodelem, nbmrk = _ints(path, lineno, tok, "the header")
    if nr < 1 or nbmrk not in (0, 1) or nodelem in (1, 2) or nodelem < 0:
        raise MeshError(f"{path}, line {lineno}: invalid header values")
    regions, flag_r = [], np.full(nr, UNSET, dtype=np.int64)
    for i in range(nr):
        lineno, tok = _take(path, items, i + 1, "the regions")
        vals = _ints(path, lineno, tok, "region data")
        if nodelem > 0:
            n, first = nodelem, 1
        else:
            if len(vals) < 2:
                raise MeshError(f"{path}, line {lineno}: expected "
                                f"'id n v_1 ... v_n'")
            n, first = vals[1], 2
            if n < 3:
                raise MeshError(f"{path}, line {lineno}: a region needs "
                                f"at least 3 vertices")
        if len(vals) != first + n + nbmrk:
            raise MeshError(f"{path}, line {lineno}: expected "
                            f"{first + n + nbmrk} values, "
                            f"found {len(vals)}")
        if vals[0] != offset + i:
            raise MeshError(f"{path}, line {lineno}: region id "
                            f"{vals[0]}, expected {offset + i}")
        vs = [v - offset for v in vals[first:first + n]]
        for v in vs:
            if not 0 <= v < nv:
                raise MeshError(f"{path}, line {lineno}: vertex index "
                                f"{v + offset} out of range")
        regions.append(vs)
        if nbmrk:
            flag_r[i] = vals[-1]
    _check_extra(path, items, nr + 1)
    return regions, flag_r, bool(nbmrk)


def read_mesh_general(basename, offset: int | None = None,
                      name: str | None = None) -> Mesh2D:
    """Read a mesh in the General format and build it.

    Parameters
    ----------
    basename : str or os.PathLike
        Common name of the two files, with or without the extension
        ``.node`` or ``.ele``.
    offset : int, optional
        First index in the files; by default the id of the first
        vertex.
    name : str, optional
        Mesh name; by default the base name without directories.

    Returns
    -------
    Mesh2D
        The mesh, built from the region-vertex lists. The vertex and
        region markers, if present, are the flags ``fV`` and ``fR``;
        otherwise the flags are ``UNSET``.

    Raises
    ------
    MeshError
        On a syntax or range error (with file name and line number) or
        an invalid mesh.
    """
    base = _base(basename)
    coords, flag_v, offset, _ = _read_node(base + ".node", offset)
    regions, flag_r, _ = _read_ele(base + ".ele", offset, coords.shape[0])
    if name is None:
        name = Path(base).name
    return build_mesh2d(coords, regions, fV=flag_v, fR=flag_r,
                        name=name)


def write_mesh_general(mesh: Mesh2D, basename, offset: int = 1,
                       precision: int = 16, header=None) -> None:
    """Write a mesh in the General format.

    Parameters
    ----------
    mesh : Mesh2D
        The mesh.
    basename : str or os.PathLike
        Common name of the two files; the extensions ``.node`` and
        ``.ele`` are added (an extension already present is replaced).
    offset : int, optional
        First index in the files (default 1).
    precision : int, optional
        Digits after the decimal point of the coordinates; the default
        16 gives an exact round trip.
    header : list of str, optional
        Comment lines written at the top of both files, each prefixed
        by ``"# "``. By default: the format, the package version and
        the mesh name.

    Notes
    -----
    Vertex markers are written if some flag ``fV`` is set, region
    markers if some flag ``fR`` is set. The ``.ele`` file uses the
    fixed size when all regions have the same number of vertices and
    the free size otherwise.
    """
    from .. import __version__

    base = _base(basename)
    if header is None:
        header = ["General format (.node/.ele)",
                  f"written by meshmanager {__version__}",
                  f"mesh name: {mesh.get_mesh_name()}"]
    top = "".join(f"# {line}\n" for line in header)

    flag_v, flag_r = mesh.fV, mesh.fR
    mv, mr = int(np.any(flag_v != UNSET)), int(np.any(flag_r != UNSET))
    out = io.StringIO()
    out.write(top + f"{mesh.n_vertex()}  2  0  {mv}\n")
    fmt = f"  %d  %.{precision}e  %.{precision}e"
    for i, (x, y) in enumerate(mesh.coords):
        out.write(fmt % (i + offset, x, y)
                  + (f"  {flag_v[i]}" if mv else "") + "\n")
    Path(base + ".node").write_text(out.getvalue())

    csr = mesh.regn_vrtx_csr
    sizes = csr.lengths()
    fixed = int(sizes[0]) if np.all(sizes == sizes[0]) else 0
    out = io.StringIO()
    out.write(top + f"{mesh.n_region()}  {fixed}  {mr}\n")
    for r in range(mesh.n_region()):
        vs = csr.row(r) + offset
        line = f"  {r + offset}"
        if not fixed:
            line += f"  {len(vs)}"
        line += "".join(f"  {v}" for v in vs)
        out.write(line + (f"  {flag_r[r]}" if mr else "") + "\n")
    Path(base + ".ele").write_text(out.getvalue())


__all__ = ["read_mesh_general", "write_mesh_general"]
