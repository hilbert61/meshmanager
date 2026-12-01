Dual meshes
===========

Module ``meshmanager.dual`` (port of ``mesh2D_dualize.hh``).

dual_mesh
---------

``dual_mesh(mesh, variant="plain", centers="centroid") -> Mesh2D``

- ``variant``:

  - ``"plain"``: one dual cell per primal vertex; dual cell ``v`` is
    the cell of primal vertex ``v`` (``build_dual_mesh``).
  - ``"boundary_quads"``: the hexagonal dual cell of a boundary vertex
    with 4 incident faces is split into two quadrilaterals
    ``[V, m_first, c0, c1]`` and ``[V, c1, c2, m_last]``; the cells of
    the interior vertices come first, then those of the boundary
    vertices in ``bnd_vrtx_list`` order
    (``build_dual_mesh_with_boundary_quads``).
  - ``"no_boundary_hanging"``: a boundary vertex whose two boundary
    faces are aligned (``|1 - n0.n1| < 1e-8``) is not a dual vertex
    (``build_dual_mesh_no_boundary_hanging_nodes``).

- ``centers``: ``"centroid"`` (default) or ``"circumcenter"``
  (triangles only; coincident centres merged with relative tolerance
  ``1e-12``, unused vertices dropped).
- Dual vertex numbering: cell centres (primal cell order), midpoints
  of the boundary faces (``bnd_face_list`` order), boundary vertices
  (``bnd_vrtx_list`` order, only those used).
- Dual cell of an interior vertex: centres of the cells around it,
  counterclockwise.
- Dual cell of a boundary vertex:
  ``[V] + [mid(first face)] + centres + [mid(last face)]``, where the
  first face leaves ``V`` and the last face enters it.
- Name ``Dual-of-<name>``; flags ``UNSET``.
- Counts: ``n_region = n_vertex`` of the primal mesh (plus one per
  split boundary vertex for ``boundary_quads``);
  ``n_vertex = n_region + n_bface + n_bvertex`` of the primal mesh
  (fewer for ``no_boundary_hanging``, and for merged circumcentres).
- Errors: ``ValueError`` for an unknown ``variant`` or ``centers``,
  or for ``"circumcenter"`` on a mesh that is not a triangulation;
  ``MeshError`` if the cells around a vertex cannot be ordered; the
  builder rejects folded cells (nonconvex primal cells).

clean_up_boundary_nodes
-----------------------

``clean_up_boundary_nodes(mesh) -> Mesh2D``

- Removes each boundary vertex with exactly 2 incident faces whose
  normals coincide (sum of component differences ``< 1e-12``); the two
  faces are joined.
- Keeps ``fV`` (of the kept vertices), ``fR`` and the mesh name.
- Returns a new mesh; the input is unchanged.

Differences from MeshManager 2.0
--------------------------------

- The circumcentre option is new.
- The cells around a vertex are ordered with the synchronized
  region-region lists instead of a search.

.. automodule:: meshmanager.dual
   :members:
