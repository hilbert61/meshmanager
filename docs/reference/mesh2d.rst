Two-dimensional meshes
======================

Conventions
-----------

- All indices start from 0.
- ``UNSET`` (value ``-1``) marks a missing neighbour.
- The vertices of a region are listed counterclockwise.
- Face ``j`` of a region joins its local vertices ``j`` and ``j + 1``
  (cyclically).
- Face ``f`` is directed from ``face_vrtx(f, 0)`` to ``face_vrtx(f, 1)``.
- ``face_regn(f, 0)`` lies to the left of the face, ``face_regn(f, 1)``
  to the right; on the boundary ``face_regn(f, 1) == UNSET``.
- The unit normal ``(t_y, -t_x)`` of a face with tangent ``t`` points
  from region 0 to region 1.
- ``ok_regn_face(r, j)`` is ``True`` when region ``r`` is the left
  region of its face ``j``.

Building a mesh
---------------

- ``build_mesh2d(coords, regn_vrtx)``: faces numbered by the builder.
- ``build_mesh2d_full(coords, regn_vrtx, face_vrtx, face_regn,
  regn_face)``: the given face numbering is kept after a consistency
  check; negative entries of ``face_regn`` are read as ``UNSET``.
- Both raise ``MeshError`` on invalid input: fewer than three vertices,
  repeated vertex, clockwise region, unused vertex, an edge in more
  than two regions, a shared edge run through in the same direction,
  inconsistent face data.

Accessors of ``Mesh2D``
-----------------------

- Sizes: ``n_vertex()``, ``n_face()``, ``n_region()``.
- Vertices: ``coords_V(iV)``, ``coords_V(iV, s)``.
- Regions: ``n_regn_vrtx``, ``regn_vrtx``, ``get_regn_vrtx``,
  ``n_regn_face``, ``regn_face``, ``get_regn_face``, ``ok_regn_face``.
- Faces: ``face_vrtx``, ``get_face_vrtx``, ``face_regn``,
  ``get_face_regn``.
- Transposed relations: ``n_vrtx_face``, ``get_vrtx_face``,
  ``n_vrtx_regn``, ``get_vrtx_regn``.
- Boundary: ``is_bnd_face``, ``is_bnd_vrtx``, ``is_bnd_regn``,
  ``n_bnd_face``, ``get_bnd_face``, ``n_bnd_vrtx``, ``get_bnd_vrtx``.
- Whole datasets (read-only): ``coords``, ``face_vrtx_array``,
  ``face_regn_array``, ``regn_vrtx_csr``, ``regn_face_csr``,
  ``vrtx_face_csr``, ``vrtx_regn_csr``.
- ``get_...`` methods return read-only NumPy integer arrays.

Checks
------

- ``check_mesh2d(mesh)`` returns a list of inconsistencies (empty if
  none).
- ``assert_valid(mesh)`` raises ``AssertionError`` if there are any.
- ``euler_characteristic(mesh)`` returns ``V - F + R`` (1 on a simply
  connected domain).

API
---

.. automodule:: meshmanager.mesh2d
   :members:

.. automodule:: meshmanager.build2d
   :members:

.. automodule:: meshmanager.check
   :members:

.. automodule:: meshmanager.csr
   :members:

.. automodule:: meshmanager.constants
   :members:
