Mesh files
==========

Module ``meshmanager.io``; one submodule per format.

Durham ``.mesh`` format
-----------------------

File layout (comment lines start with ``#``; blank lines ignored)::

    MESH 1.00
    OFFSET 1
    POINTS nV          nV lines:  x  y
    CELLS_POINTS nR    nR lines:  n  v_1 ... v_n
    CELLS_EDGES nR     nR lines:  n  e_1 ... e_n
    EDGES nF           nF lines:  v_1  v_2  c_1  c_2

- Indices in the file start from ``OFFSET``; shifted to 0 on reading.
- ``OFFSET`` missing: 0. ``OFFSET`` must precede the sections.
- ``EDGES``: ``c_1`` left of ``v_1 -> v_2``, ``c_2`` right;
  ``OFFSET - 1`` = no cell (``UNSET`` in memory).
- Edge ``j`` of a cell joins its vertices ``j`` and ``j + 1``.
- Each keyword at most once; unknown keywords are errors.
- No flags in the format: ``fV``, ``fF``, ``fR`` are ``UNSET`` after
  reading.

Functions
---------

- ``read_mesh_durham(source, mode="auto", name=None)`` -> ``Mesh2D``.

  - ``source``: path (``.gz`` allowed) or text stream.
  - ``mode="full"``: all four sections, face numbering of the file,
    consistency check (``build_mesh2d_full``).
  - ``mode="regions"``: POINTS + CELLS_POINTS (``build_mesh2d``).
  - ``mode="faces"``: POINTS + EDGES (``build_mesh2d_from_faces``).
  - ``mode="auto"``: ``"full"`` if the four sections are present,
    else ``"regions"``.
  - ``name``: default is the file name without extension
    (``"mesh-2D"`` for a stream).

- ``parse_mesh_durham(source)`` -> ``dict`` of zero-based data
  without building: ``offset``, ``version``, ``coords``,
  ``regn_vrtx``, ``regn_face``, ``face_vrtx``, ``face_regn`` (only the
  keys of the sections found).

- ``write_mesh_durham(mesh, target, offset=1, precision=16,
  header=None)``.

  - ``target``: path (``.gz`` writes compressed) or text stream.
  - ``precision``: digits after the decimal point (``%.{p}e``); 16
    gives an exact round trip, 14 reproduces the reference files.
  - ``header``: list of comment lines (``"# "`` is prepended);
    default: format, package version, mesh name.

Errors
------

``MeshError`` with ``<file>, line <n>: <reason>`` for: unknown or
repeated keyword, ``OFFSET`` after a section, wrong count or number of
values, non-numeric value, index out of range, edge without a left
cell, missing ``POINTS``, different counts of ``CELLS_POINTS`` and
``CELLS_EDGES``, a section required by ``mode`` missing, inconsistent
full description. ``ValueError`` for an unknown ``mode``.

Differences from MeshManager 2.0
--------------------------------

- An edge with no left cell is rejected (the C++ reader reverses it).
- Missing ``OFFSET`` means 0 (C++ default: 1).
- The mesh name is the file name (C++: ``"Mesh"``).
- Errors raise ``MeshError`` with the line number (C++: ``assert``).

General format (``.node`` / ``.ele``)
-------------------------------------

Module ``meshmanager.io.general``. Two files with a common base name.

``.node``::

    nV  2  nattr  nbmrk
    id  x  y  [nattr attributes]  [marker if nbmrk = 1]

``.ele`` (fixed size, ``nodelem > 0``)::

    nR  nodelem  nbmrk
    id  v_1 ... v_nodelem  [marker]

``.ele`` (free size, ``nodelem = 0``)::

    nR  0  nbmrk
    id  n  v_1 ... v_n  [marker]

- Comment lines: first non-blank character in ``# ! % ; $``.
- Ids consecutive from the offset; offset = first vertex id unless
  given.
- An id is required on every line (also without markers).
- Vertex markers -> ``fV``; region markers -> ``fR``; attributes are
  ignored. Without markers, flags are ``UNSET``.
- Region vertices in counterclockwise order; the mesh is built with
  ``build_mesh2d`` (faces numbered by the builder).

Functions:

- ``read_mesh_general(basename, offset=None, name=None)`` ->
  ``Mesh2D``. ``basename`` with or without ``.node``/``.ele``;
  default name: base name without directories.
- ``write_mesh_general(mesh, basename, offset=1, precision=16,
  header=None)``. Markers written only if some flag is set; fixed
  size if all regions have the same number of vertices, free size
  otherwise; ``precision`` 16 gives an exact round trip.

Errors (``MeshError`` with file name and line number): header with
wrong number of values or invalid values, ``ndim`` not 2, wrong number
of values on a line, id not consecutive, non-numeric value, vertex
index out of range, region with fewer than 3 vertices, extra data
after the last item, unexpected end of file, invalid mesh (e.g. a
clockwise region). A missing file raises ``FileNotFoundError``.

Differences from MeshManager 2.0 (``mesh2D_reader_GeneralFormat``):

- Vertex lines without markers are ``id x y`` (C++: ``x y z``).
- Free-size region lines without markers start with the id (C++: no
  id).
- The offset is deduced from the first vertex id (C++: constructor
  argument).
- Markers are kept as flags; errors raise ``MeshError`` (C++:
  ``assert``).

FVCA5 ``typ1`` format
---------------------

Module ``meshmanager.io.typ1``. One file (usually ``*.typ1.txt``)::

     vertices                 nV lines:  x  y
     triangles                nT lines:  v_1  v_2  v_3
     quadrangles              nQ lines:  v_1  v_2  v_3  v_4
     edges of the boundary    nB lines:  v_1  v_2
     all edges                nF lines:  v_1  v_2  c_1  c_2

- Each title line is followed by a line with the count.
- Indices start from 1; cells: triangles ``1..nT``, then quadrangles.
- ``c_2 = 0`` on boundary edges.
- Mandatory sections: vertices, triangles, quadrangles; the edge
  sections are optional.
- Flags are not stored (``UNSET`` after reading).

Functions:

- ``read_mesh_typ1(path, name=None)`` -> ``Mesh2D``; built with
  ``build_mesh2d`` from triangles + quadrangles; edge sections checked
  as sets of unordered pairs (boundary edges = boundary faces; all
  edges = all faces with their two cells, in any order). Default name:
  file name without ``.typ1.txt``.
- ``parse_mesh_typ1(path)`` -> ``dict``: one array per section found
  (values as in the file, 1-based) and ``"<title> lines"`` with the
  line numbers.
- ``write_mesh_typ1(mesh, path, float_format="%24.16e")``: only
  regions with 3 or 4 vertices (``ValueError`` otherwise); triangles
  written first; edges sorted by vertex pair, smaller vertex first,
  left cell first on interior edges; ``"%16.10f"`` gives the FVCA5
  layout.

Errors (``MeshError``, with file name and line number): unknown or
repeated title, bad count, wrong number of values, invalid value,
vertex index out of range, missing mandatory section, unexpected end
of file, invalid mesh (e.g. a clockwise cell), an edge that is not an
edge (or not a boundary edge) of the mesh or is repeated, cells that do
not match, wrong number of listed edges.

API
---

.. automodule:: meshmanager.io.durham
   :members:

.. automodule:: meshmanager.io.general
   :members:

.. automodule:: meshmanager.io.typ1
   :members:
