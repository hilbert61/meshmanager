Mesh generators
===============

Package ``meshmanager.generators`` (port of ``mesh2D_builtin.hh``).
All generators return a ``Mesh2D`` built with ``build_mesh2d``.
Grid vertex ``(i, j)`` has index ``i + (nx+1)*j``.

Dispatcher
----------

``builtin_mesh(mesh_flag, nx, ny=None, wx=0., wy=0., seed=2)``;
``mesh_flag = fdc`` (family, variant, coordinate map):

- ``10c``: ``quad_mesh(nx, ny, cmap=c)``.
- ``2tc``: ``tria_mesh(nx, ny, topology=t, cmap=c)``.
- ``3xx``, ``5xx``, ``6xx``, ``8xx``: ``NotImplementedError`` (next
  step). Any other flag: ``ValueError``.

Coordinate maps
---------------

``map_grid(nx, ny, cmap=0, wx=0., wy=0., seed=2)`` -> array
``((nx+1)*(ny+1), 2)``. ``MAPS = (0, 1, 2, 3, 4, 5, 6, 8)``.
With ``s = i/nx``, ``t = j/ny``:

- 0: ``(s, t)``.
- 1: ``(s + wx b, t + wy b)``, ``b = sin(2 pi s) sin(2 pi t)``.
- 2: interior vertices ``+ (wx U(-dx/2, dx/2), wy U(-dy/2, dy/2))``,
  boundary fixed; NumPy generator with ``seed``.
- 3: ``(s + wx t, wy s + t)``.
- 4: Kershaw; ``x = s``; ``nx``, ``ny`` even; ``0 < wx <= 1/4``,
  ``0 < wy <= 1/2``; ``kx = int(wx nx)``; kinks at
  ``i = kx, 2kx, nx-2kx, nx-kx``; ``y`` piecewise linear between
  ``y_left(j)`` and ``y_right(j)``, where ``y_left`` goes from 0 to
  ``wy`` to 1 and ``y_right`` from 0 to ``1-wy`` to 1 (break at
  ``j = ny/2``).
- 5: ``(s + cos(a) wy t, sin(a) wy t)``, ``a = pi/2 - pi wx/180``;
  ``wy > 0``.
- 6: ``(s**wx, t**wy)``; ``wx, wy > 0``.
- 8: ``(s, t0 + (t1 - t0) s)``, ``t0 = wx + t (1-wx)``,
  ``t1 = t (1-wy)``.

Families
--------

- ``quad_mesh(nx, ny=None, cmap=0, wx=0., wy=0., seed=2)``: ``nx*ny``
  quads, regions with ``j`` outer, ``i`` inner; name
  ``Quad-<100+cmap>-<nx>x<ny>``.
- ``mquad_mesh(...)`` (same arguments, ``nx, ny >= 2``): corner cells
  split into 2 triangles (diagonal through the domain corner); quads
  first, then the 8 triangles; name ``Quad-<100+cmap>-...``.
- ``bilinear_quad_mesh(xvrt, yvrt, nx, ny=None)``: unit-square grid
  mapped bilinearly onto the quadrilateral ``(xvrt, yvrt)``; name
  ``Quad-100-<nx>x<ny>``.
- ``tria_mesh(nx, ny=None, topology=0, cmap=0, wx=0., wy=0.,
  seed=2)``: topology 0, diagonal ``(i,j+1)-(i+1,j)``; 1, diagonal
  ``(i,j)-(i+1,j+1)``; 2, criss-cross with centre vertex (average of
  the 4 mapped cell vertices, index ``nV + i + j*nx``); regions with
  ``i`` outer, ``j`` inner; name
  ``Tria-<200+10*topology+cmap>-<nx>x<ny>``.
- ``regular_polygon_mesh(n)``: one cell, vertices
  ``(cos 2 pi k/n, sin 2 pi k/n)``; name ``Regular Polygonal Mesh``.

Counts (``N = nx*ny``, ``Fq = nx(ny+1) + ny(nx+1)``):

- quad: ``V = (nx+1)(ny+1)``, ``F = Fq``, ``R = N``.
- mquad: ``F = Fq + 4``, ``R = N + 4``.
- tria 0/1: ``F = Fq + N``, ``R = 2N``; tria 2: ``V += N``,
  ``F = Fq + 4N``, ``R = 4N``.

Differences from MeshManager 2.0
--------------------------------

- Maps 7 and 9 are not provided.
- Map 3 is ``(s + wx t, wy s + t)`` for every use (the C++
  double-argument version returns ``wy t + s`` for the second
  component).
- The random map uses a seeded NumPy generator (C++: ``random()``
  after ``srandom(2)``): same statistics, different vertices.

API
---

.. automodule:: meshmanager.generators
   :members:

.. automodule:: meshmanager.generators.cmap
   :members:

.. automodule:: meshmanager.generators.structured
   :members:
