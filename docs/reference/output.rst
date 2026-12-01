Plotting and VTK output
=======================

Plotting: ``meshmanager.plot``
------------------------------

Needs matplotlib (``pip install meshmanager[plot]``); imported on first
call; ``ImportError`` with the install hint if missing. All functions
return the matplotlib ``Axes`` (``ax=None`` creates a new figure); save
with ``ax.figure.savefig("mesh.pdf")``.

``plot_mesh(mesh, ax=None, *, numbers=False, offset=0, bullets=False,
where="all", boundary=True, bbox=False, dual=None, title=None,
color="black", linewidth=0.8, fontsize=7.0)``

- ``numbers``, ``bullets``: ``True`` or any combination of ``"v"``
  (vertices, black), ``"f"`` (face midpoints, red), ``"r"`` (region
  centroids, blue).
- ``offset``: added to printed numbers (1 = files with ``OFFSET 1``).
- ``where``: ``"all"``, ``"boundary"`` or ``"interior"`` items for
  numbers and bullets.
- ``boundary``: boundary faces with double line width.
- ``bbox``: dotted bounding box.
- ``dual``: ``"center"`` (``draw_center_dual_mesh``) or ``"median"``
  (``draw_median_dual_mesh``), dashed grey.
- ``title``: default mesh name; ``False`` for none.
- Collections are labelled ``"faces"``, ``"boundary"``, ``"dual"``,
  ``"bbox"``; bullets are lines labelled ``"bullets-v"`` etc.

``plot_cell_data(mesh, values, ax=None, *, cmap="viridis", vmin=None,
vmax=None, colorbar=True, edges=True, title=None, label="")``

- ``values``: shape ``(n_region,)``; ``PolyCollection`` labelled
  ``"cells"``; colour bar labelled ``label``.

``plot_vertex_data(mesh, values, ax=None, *, cmap="viridis", vmin=None,
vmax=None, colorbar=True, faces=True, markersize=12.0, title=None,
label="")``

- ``values``: shape ``(n_vertex,)``; scatter labelled ``"vertices"``;
  faces in light grey below.

Not ported from ``mesh2D_psout.hh``: the PostScript driver (use
``savefig``) and the graphs ``draw_ET_graph``, ``draw_EE_graph``,
``draw_TT_graph``.

VTK output: ``meshmanager.vtk``
-------------------------------

``write_vtk(mesh, path, cell_data=None, point_data=None,
include_flags=False)``: legacy ASCII, ``# vtk DataFile Version 3.0``,
``DATASET UNSTRUCTURED_GRID``.

``write_vtu(mesh, path, cell_data=None, point_data=None,
include_flags=False, encoding="ascii")``: XML ``UnstructuredGrid``,
version 1.0, ``LittleEndian``, ``header_type="UInt64"``.

- Cells: VTK_POLYGON (type 7); points ``(x, y, 0)``; floats written
  with 17 significant digits (exact round trip).
- ``cell_data`` / ``point_data``: ``dict`` of name -> array of shape
  ``(n,)`` (scalar), ``(n, 2)`` (padded to 3) or ``(n, 3)`` (vector);
  booleans written as integers.
- Types: integers -> ``int`` (legacy) / ``Int64`` (XML); others ->
  ``double`` / ``Float64``.
- ``include_flags``: adds ``fR`` (cell data) and ``fV`` (point data).
- ``encoding="base64"``: inline binary (``format="binary"``), one
  base64 block per array: 8-byte length header followed by the data;
  no compression.
- XML arrays: ``connectivity`` and ``offsets`` (``Int64``), ``types``
  (``UInt8``).
- ``ValueError``: wrong shape; non-numeric data; empty name or name
  with spaces; name with ``<``, ``>``, ``&`` or ``"`` (XML); ``fR``/``fV``
  used together with ``include_flags``; unknown ``encoding``.
- Note: meshio 5 reads the legacy files but drops the cell data of
  polygon cells; ParaView and the XML files are not affected.

.. automodule:: meshmanager.plot
   :members:

.. automodule:: meshmanager.vtk
   :members:
