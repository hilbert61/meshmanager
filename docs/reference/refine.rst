Mesh refinement
===============

Module ``meshmanager.refine`` (port of ``mesh2D_refiner.hh``).

Common rules
------------

- The input mesh is never modified; each function returns a new
  mesh and ``parent`` (int array, parent region of each new region).
- ``marked``: boolean array with one entry per region, or a sequence
  of region indices.
- Flags: input vertices keep ``fV``; a face midpoint takes ``fF`` of
  its face; a centroid takes ``fR`` of its region; new regions take
  ``fR`` of their parent.
- Name: ``Split-of-<name>`` (``split_triangles``),
  ``Refined-of-<name>`` (the others).
- Marked regions must be star-shaped with respect to their centroid
  (``ValueError`` naming the region otherwise).

split_triangles
---------------

``split_triangles(mesh) -> (mesh, parent)``
(``build_split_triangular_mesh``)

- Triangles only (``ValueError`` otherwise).
- Vertices: input vertices, then the midpoint of face ``f`` as vertex
  ``n_vertex + f``.
- Children of region ``r``: ``4r`` to ``4r+3``:
  ``[v0, m0, m2]``, ``[v1, m1, m0]``, ``[v2, m2, m1]``,
  ``[m0, m1, m2]``, with ``mk`` the midpoint of face ``k`` of ``r``.

refine_by_quads
---------------

``refine_by_quads(mesh, marked) -> (mesh, parent)``
(``build_locally_refined_mesh_by_quads``)

- Marked region with ``n`` vertices -> ``n`` quadrilaterals
  ``[v_k, m_k, c, m_{k-1}]``.
- Vertices: input vertices, midpoints of the faces of marked regions
  (face order), centroids of marked regions (region order).
- Regions: in parent order, children replacing their parent.
- Unmarked neighbours receive the midpoints as hanging nodes.

refine_by_triangles
-------------------

``refine_by_triangles(mesh, marked) -> (mesh, parent)``
(``build_locally_refined_mesh_by_triangles``)

- Marked region with ``n`` vertices -> ``n`` triangles
  ``[v_k, v_{k+1}, c]``.
- Vertices: input vertices, then centroids (region order).
- Regions: in parent order; unmarked regions unchanged.

refine_polygonal
----------------

``refine_polygonal(mesh, marked, regn_level=None, vrtx_level=None)
-> (mesh, regn_level, vrtx_level, parent)``
(``build_locally_refined_polygonal_mesh``)

- Levels: explicit int arrays (default 0); the returned arrays are the
  input of the next call. User flags are not used for levels.
- Midpoint level: ``1 + max(level of the two regions of the face)``
  (one region on the boundary). Centroid level: ``L + 1``.
- A marked region of level ``L`` is cut from its centroid to its
  vertices (midpoints included) of level ``L + 1``; sub-regions have
  level ``L + 1``. Hanging nodes of level ``L + 1`` are reused.
- Vertices: input vertices, centroids of marked regions, midpoints of
  the faces of marked regions.
- Regions: sub-regions of the marked regions first, then the unmarked
  regions (MeshManager 2.0 order).
- ``ValueError`` if the level arrays have the wrong size, or if a
  marked region has fewer than two vertices of level ``L + 1``
  (inconsistent levels; the C++ builds a degenerate cell).

Differences from MeshManager 2.0
--------------------------------

- Refinement levels in explicit arrays instead of ``fR``/``fV``.
- ``parent`` arrays are returned.
- Star-shapedness and level consistency are checked.
- New meshes are returned; the C++ resets and rebuilds its input.

.. automodule:: meshmanager.refine
   :members:
