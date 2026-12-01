"""Reader and writer of the Durham ``.mesh`` format.

The format (established in Durham, UK, in 2014) stores the complete
description of a two-dimensional mesh. A file consists of comment lines
starting with ``#``, two scalar keywords and four sections::

    MESH 1.00
    OFFSET 1
    POINTS nV          then nV lines:  x  y
    CELLS_POINTS nR    then nR lines:  n  v_1 ... v_n
    CELLS_EDGES nR     then nR lines:  n  e_1 ... e_n
    EDGES nF           then nF lines:  v_1  v_2  c_1  c_2

All indices in the file start from ``OFFSET`` (0 if the keyword is
missing). In ``EDGES``, the cell ``c_1`` lies to the left of the edge
directed from ``v_1`` to ``v_2`` and ``c_2`` to the right; the value
``OFFSET - 1`` means that there is no cell (boundary edge). Edge ``j``
of a cell joins its vertices ``j`` and ``j + 1``.
"""

from __future__ import annotations

import gzip
import io
import os
from pathlib import Path

import numpy as np

from ..build2d import (
    MeshError,
    build_mesh2d,
    build_mesh2d_from_faces,
    build_mesh2d_full,
)
from ..constants import UNSET
from ..mesh2d import Mesh2D

_SECTIONS = ("POINTS", "CELLS_POINTS", "CELLS_EDGES", "EDGES")
_MODES = ("auto", "regions", "faces", "full")


class _Lines:
    """Iterator over the meaningful lines of a file, with line numbers."""

    def __init__(self, text: str, source: str):
        self.source = source
        self._items = [
            (k + 1, s.split())
            for k, s in enumerate(text.splitlines())
            if s.strip() and not s.lstrip().startswith("#")
        ]
        self._pos = 0

    def next(self, what: str):
        if self._pos >= len(self._items):
            raise MeshError(f"{self.source}: unexpected end of file while "
                            f"reading {what}")
        item = self._items[self._pos]
        self._pos += 1
        return item

    def done(self) -> bool:
        return self._pos >= len(self._items)

    def error(self, lineno: int, msg: str) -> MeshError:
        return MeshError(f"{self.source}, line {lineno}: {msg}")


def _to_int(lines, lineno, token, what):
    try:
        return int(token)
    except ValueError:
        raise lines.error(lineno, f"{what} must be an integer, "
                                  f"found {token!r}") from None


def _read_count(lines, lineno, tokens, key):
    if len(tokens) != 2:
        raise lines.error(lineno, f"{key} must be followed by one count")
    n = _to_int(lines, lineno, tokens[1], f"the count of {key}")
    if n < 0:
        raise lines.error(lineno, f"negative count in {key}")
    return n


def _read_points(lines, n):
    xy = np.empty((n, 2))
    for i in range(n):
        lineno, tok = lines.next("POINTS")
        if len(tok) != 2:
            raise lines.error(lineno, f"expected 2 coordinates, "
                                      f"found {len(tok)} values")
        try:
            xy[i] = float(tok[0]), float(tok[1])
        except ValueError:
            raise lines.error(lineno, "coordinates must be numbers") from None
    return xy


def _read_lists(lines, n, key):
    out, linenos = [], []
    for _ in range(n):
        lineno, tok = lines.next(key)
        vals = [_to_int(lines, lineno, t, "an index") for t in tok]
        if not vals or vals[0] < 1 or len(vals) != vals[0] + 1:
            raise lines.error(lineno, "a line must contain a count n "
                                      "followed by exactly n indices")
        out.append(vals[1:])
        linenos.append(lineno)
    return out, linenos


def _read_edges(lines, n):
    rows, linenos = [], []
    for _ in range(n):
        lineno, tok = lines.next("EDGES")
        if len(tok) != 4:
            raise lines.error(lineno, f"expected 4 integers, "
                                      f"found {len(tok)} values")
        rows.append([_to_int(lines, lineno, t, "an index") for t in tok])
        linenos.append(lineno)
    return np.array(rows, dtype=np.int64).reshape(n, 4), linenos


def _check_range(lines, linenos, lists, lo, hi, what):
    for lineno, vals in zip(linenos, lists, strict=True):
        for v in vals:
            if not lo <= v < hi:
                raise lines.error(lineno, f"{what} index {v} out of range")


def parse_mesh_durham(source) -> dict:
    """Read a ``.mesh`` file into zero-based arrays, without building.

    Parameters
    ----------
    source : str, os.PathLike or text stream
        File name or open text stream; a name ending in ``.gz`` is
        read as a gzip-compressed file.

    Returns
    -------
    dict
        Keys ``offset`` (as read), ``version`` (str or None), and those
        of the sections found: ``coords`` (array, shape (nV, 2)),
        ``regn_vrtx`` and ``regn_face`` (lists of lists), ``face_vrtx``
        and ``face_regn`` (arrays, shape (nF, 2); ``UNSET`` for no
        region). All indices start from 0.

    Raises
    ------
    MeshError
        On any syntax or range error; the message gives the file name
        and the line number.
    """
    if isinstance(source, (str, os.PathLike)):
        name = str(source)
        if name.endswith(".gz"):
            with gzip.open(source, "rt") as f:
                text = f.read()
        else:
            text = Path(source).read_text()
    else:
        name = getattr(source, "name", "<stream>")
        text = source.read()
    lines = _Lines(text, name)
    data: dict = {"offset": 0, "version": None}
    raw: dict = {}
    seen: set = set()
    while not lines.done():
        lineno, tok = lines.next("a keyword")
        key = tok[0]
        if key in seen:
            raise lines.error(lineno, f"keyword {key} appears twice")
        if key == "MESH":
            if len(tok) != 2:
                raise lines.error(lineno, "MESH must be followed by a "
                                          "version number")
            data["version"] = tok[1]
        elif key == "OFFSET":
            if raw:
                raise lines.error(lineno, "OFFSET must precede the "
                                          "sections")
            if len(tok) != 2:
                raise lines.error(lineno, "OFFSET must be followed by "
                                          "one integer")
            data["offset"] = _to_int(lines, lineno, tok[1], "OFFSET")
        elif key == "POINTS":
            raw[key] = _read_points(lines, _read_count(lines, lineno, tok,
                                                       key))
        elif key in ("CELLS_POINTS", "CELLS_EDGES"):
            raw[key] = _read_lists(lines, _read_count(lines, lineno, tok,
                                                      key), key)
        elif key == "EDGES":
            raw[key] = _read_edges(lines, _read_count(lines, lineno, tok,
                                                      key))
        else:
            raise lines.error(lineno, f"unknown keyword {key!r}")
        seen.add(key)

    off = data["offset"]
    if "POINTS" not in raw:
        raise MeshError(f"{name}: section POINTS is missing")
    nv = raw["POINTS"].shape[0]
    data["coords"] = raw["POINTS"]
    ne = raw["EDGES"][0].shape[0] if "EDGES" in raw else None
    nr = None
    for key in ("CELLS_POINTS", "CELLS_EDGES"):
        if key in raw:
            if nr is not None and len(raw[key][0]) != nr:
                raise MeshError(f"{name}: CELLS_POINTS and CELLS_EDGES "
                                f"have different counts")
            nr = len(raw[key][0])
    if "CELLS_POINTS" in raw:
        lists, linenos = raw["CELLS_POINTS"]
        _check_range(lines, linenos, lists, off, off + nv, "vertex")
        data["regn_vrtx"] = [[v - off for v in r] for r in lists]
    if "CELLS_EDGES" in raw:
        lists, linenos = raw["CELLS_EDGES"]
        if ne is not None:
            _check_range(lines, linenos, lists, off, off + ne, "edge")
        data["regn_face"] = [[e - off for e in r] for r in lists]
    if "EDGES" in raw:
        edges, linenos = raw["EDGES"]
        none = off - 1
        for k, (v1, v2, c1, c2) in enumerate(edges):
            ln = linenos[k]
            for v in (v1, v2):
                if not off <= v < off + nv:
                    raise lines.error(ln, f"vertex index {v} out of range")
            if c1 == none:
                raise lines.error(ln, "the edge has no cell on its left "
                                      "(first cell missing); the edge must "
                                      "be directed with its cell on the "
                                      "left")
            for c in (c1, c2):
                if c != none and nr is not None and \
                        not off <= c < off + nr:
                    raise lines.error(ln, f"cell index {c} out of range")
        fr = edges[:, 2:] - off
        fr[edges[:, 2:] == none] = UNSET
        data["face_vrtx"] = edges[:, :2] - off
        data["face_regn"] = fr
    return data


def read_mesh_durham(source, mode: str = "auto",
                     name: str | None = None) -> Mesh2D:
    """Read a ``.mesh`` file and build the mesh.

    Parameters
    ----------
    source : str, os.PathLike or text stream
        File name or open text stream.
    mode : {"auto", "regions", "faces", "full"}, optional
        Builder to use. ``"regions"`` uses POINTS and CELLS_POINTS
        (:func:`~meshmanager.build_mesh2d`); ``"faces"`` uses POINTS and
        EDGES (:func:`~meshmanager.build_mesh2d_from_faces`);
        ``"full"`` uses all four sections and keeps the edge numbering
        of the file (:func:`~meshmanager.build_mesh2d_full`).
        ``"auto"`` (default) chooses ``"full"`` if the four sections are
        present and ``"regions"`` otherwise.
    name : str, optional
        Mesh name; by default the file name without extension.

    Returns
    -------
    Mesh2D
        The mesh; its external flags are ``UNSET``.

    Raises
    ------
    MeshError
        On a syntax or range error, a missing section, or inconsistent
        data.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    data = parse_mesh_durham(source)
    if name is None:
        src = getattr(source, "name", source)
        if isinstance(src, (str, os.PathLike)):
            name = Path(str(src).removesuffix(".gz")).stem
        else:
            name = "mesh-2D"
    full = all(k in data for k in ("regn_vrtx", "regn_face", "face_vrtx"))
    if mode == "auto":
        mode = "full" if full else "regions"
    need = {"regions": ("regn_vrtx", "CELLS_POINTS"),
            "faces": ("face_vrtx", "EDGES")}
    if mode in need and need[mode][0] not in data:
        raise MeshError(f"mode {mode!r} needs section {need[mode][1]}")
    if mode == "full" and not full:
        raise MeshError("mode 'full' needs sections CELLS_POINTS, "
                        "CELLS_EDGES and EDGES")
    c = data["coords"]
    if mode == "regions":
        return build_mesh2d(c, data["regn_vrtx"], name=name)
    if mode == "faces":
        return build_mesh2d_from_faces(c, data["face_vrtx"],
                                       data["face_regn"], name=name)
    return build_mesh2d_full(c, data["regn_vrtx"], data["regn_face"],
                             data["face_vrtx"], data["face_regn"],
                             name=name)


def write_mesh_durham(mesh: Mesh2D, target, offset: int = 1,
                      precision: int = 16, header=None) -> None:
    """Write a mesh in the ``.mesh`` format.

    Parameters
    ----------
    mesh : Mesh2D
        The mesh.
    target : str, os.PathLike or text stream
        File name or open text stream; a name ending in ``.gz`` is
        written gzip-compressed.
    offset : int, optional
        First index in the file (default 1). A missing cell is written
        as ``offset - 1``.
    precision : int, optional
        Digits after the decimal point of the coordinates (format
        ``%.{precision}e``). The default 16 gives 17 significant digits,
        so that reading the file back recovers the coordinates exactly.
    header : list of str, optional
        Comment lines written at the top, each prefixed by ``"# "``. By
        default: the format, the package version and the mesh name.
    """
    from .. import __version__

    if header is None:
        header = ["mesh in Durham's format",
                  f"written by meshmanager {__version__}",
                  f"mesh name: {mesh.get_mesh_name()}"]
    out = io.StringIO()
    w = out.write
    for line in header:
        w(f"# {line}\n")
    w(f"MESH 1.00\n#\nOFFSET {offset}\n#\n")
    fmt = f"  %.{precision}e  %.{precision}e\n"
    w(f"POINTS {mesh.n_vertex()}\n")
    for x, y in mesh.coords:
        w(fmt % (x, y))
    for key, csr in (("CELLS_POINTS", mesh.regn_vrtx_csr),
                     ("CELLS_EDGES", mesh.regn_face_csr)):
        w(f"#\n{key} {mesh.n_region()}\n")
        for r in range(mesh.n_region()):
            row = csr.row(r) + offset
            w(f"  {len(row)}\t" + "".join(f"{v}\t" for v in row) + "\n")
    w(f"#\nEDGES {mesh.n_face()}\n")
    fr = mesh.face_regn_array + offset
    fr[mesh.face_regn_array == UNSET] = offset - 1
    for (a, b), (c1, c2) in zip(mesh.face_vrtx_array + offset, fr,
                                strict=True):
        w(f"  {a}\t{b}\t{c1}\t{c2}\n")
    w("#\n")
    if isinstance(target, (str, os.PathLike)):
        if str(target).endswith(".gz"):
            with gzip.open(target, "wt") as f:
                f.write(out.getvalue())
        else:
            Path(target).write_text(out.getvalue())
    else:
        target.write(out.getvalue())
