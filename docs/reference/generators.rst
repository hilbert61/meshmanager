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
- ``30c``: ``lshape_cells_mesh(nx, ny, cmap=c)``.
- ``5xx``: ``rotated_tria_mesh(nx, ny)``.
- ``60c``: ``double_quad_mesh(nx, cmap=c)``.
- ``8vo``: ``nonconvex_octo_mesh(nx, ny, variant=v, omap=o)``.
- Any other flag: ``ValueError``.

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

Special cells
-------------

- ``lshape_cells_mesh(nx, ny=None, cmap=0, wx=0., wy=0., seed=2)``:
  ``nx x ny`` blocks, 2 L-shaped 7-vertex cells per block, vertices on
  a ``3nx x 2ny`` mapped grid; ``V = 5 nx ny + 3 nx + ny + 1``,
  ``R = 2 nx ny``; name ``LShape-<cmap>-<nx>x<ny>``.
- ``rotated_tria_mesh(nd, ny=None)``: ``nd`` strips with a middle row
  of vertices; ``V = (nd+1)^2 + nd(nd+2)``, ``R = nd(4nd+2)``;
  ``ny`` only in the name ``Rotated-Mesh-500-<nd>x<ny>``.
- ``double_quad_mesh(nx, cmap=0, wx=0., wy=0., seed=2)``: lower half
  ``2nx x nx`` cells (map on a ``2nx`` grid), upper half
  ``4nx x 2nx`` cells (map on a ``4nx`` grid, shifted up by 1/2, top
  row straight); ``2nx`` pentagons on ``y = 1/2``;
  ``V = (2nx+1)(5nx+1)``, ``R = 10 nx^2``; name
  ``DoubleQuad-<600+cmap>-<nx>x<nx>``.
- ``nonconvex_octo_mesh(nx, ny=None, variant=0, omap=0, wx=0., wy=0.,
  seed=2)``: octagons (corners + side midpoints); interior midpoints
  moved by the octagon map with ``a = wx/2``, ``b = wy/2`` (0 none;
  1 shift ``(+-a dx/2, +-b dy/2)``; 2 random ``(a U(-dx/2, dx/2),
  b U(-dy/2, dy/2))``; 3 shift across the side only);
  sign flipped before each row of midpoints (variant 0 never, 1 x
  sign, 2 y sign); interior corners moved by coordinate map ``omap``;
  name ``Non-Convex Octo-<800+10*variant+omap>-<nx>x<ny>``.
- ``nonconvex_nonrandom_octo_mesh(...)``: same, corners fixed, octagon
  map with ``wx``, ``wy``.
- ``hole_quad_mesh(nx, ny=None, cmap=0, wx=0., wy=0., seed=2,
  hole=None)``: hole = central ``2x2`` cells (default, C++) or central
  square of side ``hole`` (must be whole cells); vertices numbered
  with ``i`` outer; ``fV``: 1 outer boundary, 2 hole boundary, 0
  otherwise; ``V - F + R = 0``; name ``Hole-Quad-<100+cmap>-...``.
- ``two_skewed_quads_mesh(nx, ny=None, wx=0.5, wy=0.25, nlev=0,
  mesh_flag=0)``: unit square + square translated by
  ``(1+wx, -wy)``, joined by ``2^nlev x ny`` skewed cells; area
  ``2 + wx``; name ``Two Skewed Quads-<100+mesh_flag>-<nx>x<ny>
  [<wx>,<wy>]``.

Composite domains
-----------------

- ``lshaped_domain_mesh(base, cmap=0, wx=0., wy=0., nx=None, ny=None,
  seed=2)``: base (unit square) + mirror across ``x = 0`` + point
  reflection through the origin; cells per base cell in this order;
  flags copied; remap with ``map_points`` of all vertices except those
  on ``|x| = 1``, ``|y| = 1``, ``y = 0`` with ``x >= 0``, ``x = 0``;
  name ``L-Shaped-domain-<base>``.
- ``four_quads_domain_mesh(...)``: base + left + bottom + origin
  copies; fixed lines: boundary and both axes; name
  ``FourQuads-domain-<base>``.
- ``map_points(x, y, cmap, wx, wy, nx=None, ny=None, rng=None)``:
  point-wise maps 0, 1, 2, 3, 5, 6, 8 (no Kershaw); the random map
  needs ``nx``, ``ny``, ``rng``.

Voronoi meshes
--------------

- ``voronoi_mesh(n_seeds=None, seed=2, lloyd=0, points=None,
  return_seeds=False)`` -> ``Mesh2D`` or ``(Mesh2D, seeds)``.

  - Random seeds ``U(0,1)^2`` with NumPy generator ``seed``, or given
    ``points`` (strictly inside the square, distinct).
  - SciPy ``Voronoi`` of the seeds and of their 4 mirror images across
    the sides; cell ``k`` belongs to seed ``k``; convex cells,
    counterclockwise (sorted by angle around the seed).
  - Vertices within ``1e-10`` of a side are snapped onto it; vertices
    closer than ``1e-10`` are merged.
  - ``lloyd = k``: ``k`` iterations "seeds <- cell centroids".
  - Name ``Voronoi-<n>-L<lloyd>``.

- ``centroidal_energy(mesh, seeds)``: sum over the cells of the
  integral of ``|x - seed|^2`` (exact); non-increasing under Lloyd
  iterations.

Distorted families
------------------

Module ``meshmanager.generators.distortion``; not in MeshManager 2.0.
One distortion parameter per family; both meshes are conforming.

- ``small_edge_mesh(nx, eps, ny=None, direction="both")``:

  - one extra vertex on every grid edge, at fraction ``eps`` from its
    lower (vertical edges) or left (horizontal edges) end, shared by
    the two neighbouring cells;
  - ``direction``: ``"both"`` (octagons), ``"x"`` (horizontal edges
    only) or ``"y"`` (vertical edges only) (hexagons);
  - ``0 < eps < 1/2``; ``nx*ny`` cells; vertices
    ``(nx+1)(ny+1) + nx(ny+1) + (nx+1)ny`` for ``"both"``;
  - extra vertices numbered after the grid: horizontal-edge vertices
    row by row, then vertical-edge vertices row by row;
  - square cells (``nx = ny``): ``rho1 = 1``,
    ``rho2 = eps/sqrt(2)``, ``rho3 = 3/8``, ``rho4 = eps/(1-eps)``;
  - name ``SmallEdge-<nx>x<ny>-eps<eps>`` (suffix ``-x`` or ``-y``).

- ``collapsing_quad_mesh(nx, t, ny=None)``:

  - vertices on the odd horizontal lines shifted along x by
    ``+delta`` (odd ``i``) or ``-delta`` (even ``i``),
    ``delta = (1-t)h/2``, ``h = 1/nx``; boundary vertices fixed;
  - narrow cells (odd ``i``): parallel sides ``h`` and ``t*h``; wide
    cells (even ``i``): ``h`` and ``(2-t)*h``; boundary cells:
    ``h*(3-t)/2`` (first) and ``h*(1+t)/2`` (last);
  - short side at the top in even rows, at the bottom in odd rows;
  - ``nx``, ``ny`` even; ``0 < t <= 1``; ``t = 1`` gives
    ``quad_mesh(nx, ny)`` (same numbering);
  - narrow cells: ``rho1 = rho4 = 1``, ``rho2`` proportional to ``t``
    as ``t -> 0``;
  - name ``Collapsing-<nx>x<ny>-t<t>``.

- Elongated cells need no new generator: ``quad_mesh(nx, ny)`` has
  cells of aspect ratio ``ny/nx``.

Layered meshes
--------------

Module ``meshmanager.generators.layered``; not in MeshManager 2.0.
Horizontal layers ``y_j <= y <= y_{j+1}``; every cell lies in one
layer; region flag ``fR`` = layer index ``j`` (from 0, bottom first).

- ``layer_interfaces(layers, interfaces=None)`` -> array
  ``[0, y_1, ..., y_{L-1}, 1]``; equally spaced by default; given
  interfaces strictly increasing in ``(0, 1)``, ``layers - 1`` values.

- ``layered_quad_mesh(nx, layers=4, ny_per_layer=None, perturb=0.,
  seed=2, interfaces=None)``:

  - grid with ``nx`` columns and ``ny_per_layer`` rows per layer
    (default ``max(1, nx // layers)``); interfaces are grid lines;
  - ``0 <= perturb < 1/2``: random displacement ``U(-1, 1)`` times
    ``perturb`` times the local size (``1/nx`` along x, the smaller
    adjacent row height along y); interior nodes move in x and y,
    side nodes (``x = 0, 1``) only in y, nodes on an interface or on
    ``y = 0, 1`` only in x; corners and interface ends fixed;
  - same numbering as ``quad_mesh``; ``perturb = 0`` with equally
    spaced interfaces gives ``quad_mesh(nx, ny)``;
  - name ``LayeredQuad-<nx>x<ny>-L<layers>-p<perturb>``.

- ``layered_voronoi_mesh(n_per_layer, layers=4, seed=2, lloyd=0,
  interfaces=None)``:

  - in each layer ``n_per_layer`` seeds ``U(0,1) x U(y_j, y_{j+1})``,
    one NumPy generator for all layers, bottom layer first;
  - SciPy ``Voronoi`` of the seeds and of their 4 mirror images
    across the sides of the strip; vertices within ``1e-10`` of a
    side snapped onto it; ``lloyd`` iterations per layer;
  - coincident vertices (``1e-10``) merged across layers;
  - every cell edge on an interface receives, in order, the interface
    vertices of the other layer strictly inside it (hanging nodes,
    straight angles); the glued mesh is conforming;
  - cell ``k`` of layer ``j`` has index ``j*n_per_layer + k``; cells
    convex up to straight angles;
  - name ``LayeredVoronoi-<layers>x<n_per_layer>-L<lloyd>``.

- Tests (``tests/test_layered.py``): consistency check, Euler
  characteristic, total and per-layer area, cells inside their layer,
  each interface covered by faces shared by the two adjacent layers
  with total length 1, convexity, straight angles only on interfaces,
  reproducibility, non-uniform interfaces, argument errors.

Differences from MeshManager 2.0
--------------------------------

- Maps 7 and 9 are not provided.
- Map 3 is ``(s + wx t, wy s + t)`` for every use (the C++
  double-argument version returns ``wy t + s`` for the second
  component).
- The random map uses a seeded NumPy generator (C++: ``random()``
  after ``srandom(2)`` or ``srandom(10)``): same statistics, different
  vertices.
- ``hole_quad_mesh``: option ``hole`` (fixed size) added.
- ``two_skewed_quads_mesh``: cells counterclockwise and correct for
  ``nx != ny`` (C++: clockwise cells, two vertex numberings that agree
  only for ``nx = ny``, extra unused vertices for ``nlev > 0``).
- ``lshape_cells_mesh`` name uses the map number (``LShape-<cmap>``),
  as the C++ name uses the flag passed to the constructor.
- Voronoi meshes are computed directly with SciPy (MeshManager 2.0:
  dual of a Delaunay triangulation, see ``mesh2D_dualize.hh``).
- Composite domains return a new mesh (C++: modified in place and
  remapped with ``set_vrtx_coords``).

API
---

.. automodule:: meshmanager.generators
   :members:

.. automodule:: meshmanager.generators.cmap
   :members:

.. automodule:: meshmanager.generators.structured
   :members:

.. automodule:: meshmanager.generators.special
   :members:

.. automodule:: meshmanager.generators.voronoi
   :members:

.. automodule:: meshmanager.generators.distortion
   :members:
