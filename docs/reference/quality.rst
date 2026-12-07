Mesh quality
============

Module ``meshmanager.quality``. Indicator of Sorgente, Biasotti,
Manzini and Spagnuolo, equation (30) of the survey in Computer
Graphics Forum 42(2), 2023 (doi 10.1111/cgf.14779).

Scores of a polygon E
---------------------

- ``rho1 = A_K / A_E``: kernel area over element area; 1 if convex,
  0 if not star-shaped.
- ``rho2 = min(sqrt(A_E), h_min) / h_E``: ``h_min`` shortest edge,
  ``h_E`` diameter (largest vertex distance).
- ``rho3 = 3 / n_E``: ``n_E`` number of edges, hanging nodes
  included.
- ``rho4``: minimum over the straight sides of
  ``min |e| / max |e|`` over the edges of the side.
- ``rho = sqrt((rho1*rho2 + rho1*rho3 + rho1*rho4) / 3)``.
- Reference values: equilateral triangle ``rho = 0.9413``, square
  ``0.9050``, regular hexagon ``0.8165``. ``rho = 1`` is never
  reached.

mesh_quality
------------

``mesh_quality(mesh, tol=1e-10) -> MeshQuality``

- Evaluates ``polygon_quality`` on every region, with the region
  vertices of ``mesh`` (hanging nodes included).

MeshQuality
-----------

Frozen dataclass.

- ``rho1``, ``rho2``, ``rho3``, ``rho4``, ``rho``: read-only float
  arrays, one entry per region.
- ``mean``: mesh indicator, mean of ``rho``.
- ``min``: smallest ``rho``.
- ``worst``: index of the region with the smallest ``rho``.

polygon_quality
---------------

``polygon_quality(points, tol=1e-10) -> (rho1, rho2, rho3, rho4, rho)``

- ``points``: ``(n, 2)`` array, ``n >= 3``, counterclockwise.
- ``ValueError`` if the shape is wrong or the signed area is not
  positive.
- Convex polygons (all cross products ``>= -tol``, relative) skip the
  kernel computation.

kernel_polygon
--------------

``kernel_polygon(points, tol=1e-10) -> ndarray (m, 2)``

- Bounding box clipped by the left half-plane of each edge
  (Sutherland--Hodgman); convex result, counterclockwise.
- A point is kept if its signed distance from the edge line is
  ``>= -tol * h_E``.
- Empty ``(0, 2)`` array if the kernel is empty or has area
  ``<= (tol * h_E)**2``.

straight_sides
--------------

``straight_sides(points, tol=1e-10) -> list[list[int]]``

- Edge ``k`` joins vertex ``k`` to vertex ``k+1``.
- Vertex ``k`` is not a corner if ``|sin| <= tol`` between its two
  edges and their dot product is positive.
- Each side lists its edges in order; the first side starts at the
  first corner.
- ``ValueError`` if the polygon has no corner.

Tolerance
---------

- One relative tolerance for the kernel clipping and the
  collinearity test; default ``meshmanager.quality.DEFAULT_TOL``
  ``= 1e-10``.

Tests
-----

- ``tests/test_quality.py``: regular polygons (closed form), L-shape
  (``rho1 = 1/3``), cross (``rho1 = 1/5``), slotted square
  (``rho = 0``), hanging nodes at ``1/2``, ``1/3``, ``1/10``,
  degenerating rectangles and kernels, invariance, the four mesh
  families of Chapter 5 of the book, and a linear-programming check
  of empty kernels on the octagon meshes.
