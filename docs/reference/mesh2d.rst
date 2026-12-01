Two-dimensional meshes
======================

Constants
---------

- ``UNSET = -9999999``: missing item (right region of a boundary face,
  neighbour across a boundary face); default value of the flags.
- ``flag_INTERNAL = 0``, ``flag_BOUNDARY = -1``: position flags, used
  only by ``set_position_flags``.

Conventions
-----------

- All indices start from 0.
- Face ``iF`` is directed from ``face_vrtx(iF, 0)`` to
  ``face_vrtx(iF, 1)``.
- ``face_regn(iF, 0)`` lies to the left of the face, ``face_regn(iF, 1)``
  to the right; on an interior face ``face_regn(iF, 0) <
  face_regn(iF, 1)``; on a boundary face ``face_regn(iF, 1) == UNSET``.
- The unit normal ``(t_y, -t_x)`` of a face with unit tangent ``t``
  points from region 0 to region 1.
- Each region runs through its faces counterclockwise.

Synchronized lists
------------------

- Region ``iR``, position ``j``:

  - ``get_regn_face(iR)[j]``: face ``j``;
  - ``get_regn_vrtx(iR)[j]``: the vertex at which face ``j`` starts
    (face ``j`` joins vertices ``j`` and ``j + 1``);
  - ``get_regn_regn(iR)[j]``: the region across face ``j``, or
    ``UNSET``;
  - ``ok_regn_face(iR, j)``: ``True`` if ``iR`` is the left region of
    face ``j`` (the face points out of the region).

- Vertex ``iV``, position ``j``:

  - ``get_vrtx_face(iV)[j]``: a face ending at ``iV`` (faces in
    increasing order);
  - ``get_vrtx_vrtx(iV)[j]``: the other end point of that face;
  - ``ok_vrtx_face(iV, j)``: ``True`` if that face starts at ``iV``.

- ``get_vrtx_regn(iV)``: regions around ``iV``, in increasing order (no
  partner list).
- ``get_face_regn(iF)``: left region, then right region if it exists.
- ``get_face_face(iF)``: faces sharing a vertex with ``iF``; first those
  of ``face_vrtx(iF, 0)``, then those of ``face_vrtx(iF, 1)``.

Builders
--------

- ``build_mesh2d(coords, regn_vrtx, fV=None, fR=None, name=...)``:

  - from the region-vertex lists (counterclockwise);
  - faces numbered in lexicographic order of the sorted vertex pairs;
  - face direction taken from the region of smaller index;
  - ``fF`` set to ``UNSET``.

- ``build_mesh2d_from_faces(coords, face_vrtx, face_regn, fV=None,
  fF=None, name=...)``:

  - interior faces with the larger region on the left are reversed;
  - region-face lists start from the face of smallest index and follow
    the region counterclockwise;
  - ``fR`` set to ``UNSET``.

- ``build_mesh2d_full(coords, regn_vrtx, regn_face, face_vrtx,
  face_regn, fV=None, fF=None, name=...)``:

  - the input is kept after a consistency check;
  - an interior face with the larger region on the left is an error;
  - ``fR`` set to ``UNSET``.

- In ``face_regn``, any negative value is read as ``UNSET``.
- All builders raise ``MeshError`` on invalid input: fewer than three
  vertices or faces in a region, repeated vertex, clockwise region,
  unused vertex, a face shared by more than two regions, a shared face
  run through twice in the same direction, faces of a region not
  forming a single closed curve, inconsistent face data.

Accessors of ``Mesh2D``
-----------------------

- Cardinalities: ``n_region()``, ``n_face()``, ``n_vertex()``,
  ``n_bregion()``, ``n_bface()``, ``n_bvertex()``.
- Boundary lists (sorted): ``get_bnd_regn(ilR)``, ``get_bnd_face(ilF)``,
  ``get_bnd_vrtx(ilV)``; whole lists ``bnd_regn_list``,
  ``bnd_face_list``, ``bnd_vrtx_list``.
- Topology (global, local): ``regn_face``, ``regn_vrtx``,
  ``face_vrtx``, ``face_regn``, ``vrtx_face``, ``vrtx_vrtx``.
- Sizes of the lists: ``n_regn_face``, ``n_regn_vrtx``,
  ``n_face_vrtx`` (2), ``n_face_regn`` (2), ``n_vrtx_face``,
  ``n_vrtx_vrtx``.
- Lists: ``get_regn_regn``, ``get_regn_face``, ``get_regn_vrtx``,
  ``get_face_regn``, ``get_face_face``, ``get_face_vrtx``,
  ``get_vrtx_regn``, ``get_vrtx_face``, ``get_vrtx_vrtx``; they return
  NumPy integer arrays.
- ``get_local_regn_face(iR, iF)``: local position of ``iF`` in ``iR``,
  or ``-1``.
- Position: ``is_boundary_vrtx``, ``is_boundary_face``,
  ``is_boundary_regn``, ``is_internal_vrtx``, ``is_internal_face``,
  ``is_internal_regn``.
- Coordinates: ``coords_V(iV)``, ``coords_V(iV, s)``.
- Mesh name: ``set_mesh_name``, ``get_mesh_name``.
- Flags (writable): ``set_fV``, ``set_fF``, ``set_fR``, ``get_fV``,
  ``get_fF``, ``get_fR``, ``reset_internal_flags(flag_R, flag_F,
  flag_V)``, ``set_position_flags()``; arrays ``fV``, ``fF``, ``fR``.
- Whole datasets (read-only): ``coords``, ``face_vrtx_array``,
  ``face_regn_array``, ``regn_face_csr``, ``regn_vrtx_csr``,
  ``vrtx_face_csr``, ``vrtx_regn_csr``.

Geometry
--------

Computed at construction; all arrays read-only.

- Faces: ``get_face_measure(iF)`` (length), ``coords_F(iF, k=None)``
  (midpoint), ``get_tng(iF, k=None)`` (unit tangent, from vertex 0 to
  vertex 1), ``get_nor(iF, k=None)`` (unit normal ``(t_y, -t_x)``,
  from ``face_regn(iF, 0)`` to ``face_regn(iF, 1)``; outward on the
  boundary).
- Outward normal of face ``j`` of region ``iR``: ``get_nor(iF)`` if
  ``ok_regn_face(iR, j)``, else ``-get_nor(iF)``.
- Regions: ``get_regn_measure(iR)`` (area), ``coords_R(iR, k=None)``
  (centroid), ``vrtx_avg_R(iR, k=None)`` (vertex average),
  ``h_regn(iR)`` (diameter = largest vertex-vertex distance),
  ``h_regn_face(iR)`` (longest face).
- Area and centroid: signed sub-triangles (vertex average, face
  endpoints); exact for any simple polygon, nonconvex included.
- Mesh sizes: ``h_max()`` (largest diameter), ``h_min()`` (shortest
  face), ``h_sqr()`` (largest sqrt of area), ``h_avg()`` (mean sqrt of
  area); ``eval_mesh_size(s)`` with ``s`` in ``"hmax"``, ``"hmin"``,
  ``"hsqr"``, ``"havg"`` (0.0 otherwise).
- Bounding box: ``xmin()``, ``ymin()``, ``xmax()``, ``ymax()``,
  ``min_coords(k)``, ``max_coords(k)``, ``bbox()`` (tuple),
  ``eval_bbox(s)`` with ``s`` in ``"xmin"``, ..., ``"ymax"``
  (``bbox()`` if ``None``, 0.0 otherwise).
- ``change_bbox(xmin, ymin, xmax, ymax)``: new ``Mesh2D`` mapped
  affinely onto the new box; same topology, flags and name; the
  original is unchanged. ``ValueError`` on a degenerate box.
- Whole arrays: ``regn_area_array``, ``regn_coords_array``,
  ``regn_vavg_array``, ``regn_diam_array``, ``face_length_array``,
  ``face_mid_array``, ``face_tng_array``, ``face_nor_array``.
- Builders raise ``MeshError`` on faces of zero length.

Differences from MeshManager 2.0
--------------------------------

- ``get_*`` list methods return arrays instead of filling a vector.
- Topology and geometry are read-only; there is no
  ``set_vrtx_coords`` (a mesh with new coordinates is a new mesh).
- ``regn_vrtx(iR, j)`` and ``n_regn_vrtx(iR)`` are provided in
  addition.
- Inconsistent input raises ``MeshError`` instead of failing an
  assertion or looping.
- ``change_bbox`` returns a new mesh instead of modifying the mesh in
  place.

Checks
------

- ``check_mesh2d(mesh)``: list of inconsistencies (empty if none);
  checks the conventions, the synchronized lists, the transposed
  relations and the boundary lists.
- ``assert_valid(mesh)``: raises ``AssertionError`` if there are any.
- ``euler_characteristic(mesh)``: ``V - F + R`` (1 on a simply
  connected domain).

API
---

.. automodule:: meshmanager.mesh2d
   :members:

.. automodule:: meshmanager.build2d
   :members:

.. automodule:: meshmanager.geometry
   :members:

.. automodule:: meshmanager.check
   :members:

.. automodule:: meshmanager.csr
   :members:

.. automodule:: meshmanager.constants
   :members:
