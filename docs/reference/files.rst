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

API
---

.. automodule:: meshmanager.io.durham
   :members:
