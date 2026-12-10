Mesh generators
===============

The numerical experiments of the companion code use a small number of
mesh families, which MeshManager 2.0 builds directly, without any
input file. The Python generators reproduce these constructions with
the same vertex numbering, the same order of the regions and the same
mesh names, so that a mesh built by either code can be compared with
the other item by item. A single function selects a family through
the three-digit mesh flag of the C++ code: the hundreds digit gives the
family, the tens digit a variant of the family, and the units digit
the coordinate map applied to the vertices.

Most families start from a uniform grid of the unit square with
``nx`` cells along the horizontal direction and ``ny`` cells along the
vertical one, and move its vertices with a coordinate map. The
identity map gives the Cartesian grid. The sine map displaces every
vertex by a multiple of the product of two sines, which vanishes on
the boundary; it produces the smoothly distorted quadrilaterals of the
reference files, which the generator reproduces to round-off. The
random map moves every interior vertex by a random fraction of half the
grid size and keeps the boundary vertices fixed. The random numbers
come from a generator with an explicit seed, so that a mesh can always
be rebuilt; they differ from those of the C++ code, which therefore
produces meshes with the same statistics but not the same vertices. The
shear map and the parallelogram map are affine. The Kershaw map keeps
the abscissae and moves the ordinates along piecewise linear lines with
four kinks, which produces the strongly distorted quadrilaterals
introduced by Kershaw. The power map clusters the vertices near one or
two sides of the square, and the last map produces quadrilaterals with
sloped horizontal sides. Two maps of the C++ code, written for
specific experiments, have not been ported. The shear map of the C++
code has two versions that differ in the second component; the Python
code adopts the version used by the grid generators, which is an
affine map.

On the mapped grid, the quadrilateral family keeps the cells as they
are. A variant splits the four corner cells into two triangles each,
with the common edge ending at the corner of the domain, so that no
cell of the mesh has two edges on the boundary. The triangular family
splits every cell along one of its two diagonals, or into four
triangles that share a new vertex at the average of the four cell
vertices. Two further constructions complete this first group: the
bilinear image of a uniform grid onto an arbitrary quadrilateral, and
the mesh made of a single regular polygon, which is useful for
element-level tests.

The test suite checks every family on several sizes. Each mesh must
pass the consistency check, satisfy the Euler relation, have regions
of positive area whose areas sum to the area of the mapped square, and
have the numbers of vertices, faces and regions predicted by the
construction. The sine map is compared with the reference files of the
remapped-quadrilateral family, the Kershaw map with its definition as
a piecewise linear function, and the random map with the bound on the
displacement of the vertices.

Meshes with special cells
-------------------------

A second group of generators produces meshes whose cells are chosen to
stress a discretization. In the mesh of L-shaped cells, every block of
a uniform partition of the square is divided into two non-convex
hexagons, each with a re-entrant corner and a straight angle; the
vertices lie on a finer uniform grid that can be moved by any
coordinate map. In the mesh of non-convex octagons, every cell of a
uniform grid receives the midpoints of its sides as additional
vertices, and the interior midpoints are pushed across the sides, so
that the cells acquire re-entrant corners. The direction of the push
can be the same everywhere or alternate from one row of midpoints to
the next, and it can also be random; in the first of the two variants
of the C++ code the cell corners are moved as well. In the mesh of
rotated triangles, every horizontal strip of the square contains a row
of midpoints, so that the triangles point alternately up and down.

The double quadrilateral mesh couples a coarse lower half of the
square with an upper half twice as fine. The coarse cells along the
interface become pentagons, whose fifth vertex is a hanging node of
the coarse mesh in the sense of the finite element method; in the
virtual element setting such a cell is simply a polygon with a
straight angle. The mesh with a hole removes a central square from a
quadrilateral mesh. In the C++ code the hole is always made of the four
central cells, so that it shrinks as the mesh is refined; the Python
code adds the option of a hole of fixed size. The vertex flags mark the
outer boundary and the boundary of the hole, so that different
boundary conditions can be imposed on them. Since the domain is not
simply connected, the Euler relation reads V - F + R = 0. Finally, the
mesh of two skewed quadrilateral blocks joins two Cartesian blocks,
shifted vertically with respect to each other, by a strip of skewed
cells. In the C++ code the cells of this mesh are listed clockwise, and
the two blocks are built with two vertex numberings that coincide only
for square blocks; the Python port keeps the vertex numbering and lists
all cells counterclockwise, for any block size.

Composite domains
-----------------

Two constructions cover larger domains by reflecting a mesh of the
unit square. The L-shaped domain, the square of side two centred at
the origin minus its lower-right quadrant, is the union of the base
mesh, its mirror image across the vertical axis and its image under
the point reflection through the origin. The square of side two is
obtained in the same way with four copies. The vertices shared by two
copies are not duplicated, the orientation of the mirrored cells is
reversed so that every cell remains counterclockwise, and the flags of
the base mesh are carried over to each copy. A coordinate map can then
move the vertices that do not lie on the boundary or on the lines
along which the copies are glued, which gives distorted meshes of the
composite domain.

Voronoi meshes
--------------

Voronoi meshes are the standard example of general polygonal meshes,
and MeshManager 2.0 builds them as dual meshes of Delaunay
triangulations. The Python code computes them directly. Given a set of
seeds in the unit square, the Voronoi cell of a seed is the set of the
points of the square that are closer to it than to any other seed. The
diagram is computed with SciPy, which relies on the Qhull library. To
obtain the cells clipped to the square without any polygon clipping,
each seed is reflected across the four sides of the square, and the
diagram is computed for the seeds together with their mirror images. A
point outside the square is closer to the mirror image of a seed than
to the seed itself, so the cell of every original seed lies inside the
square, and its sides along the boundary are the bisectors between the
seed and its mirror images, which are the sides of the square. The
vertices computed by Qhull are then snapped to the boundary and merged
when they coincide up to round-off, which happens, for instance, when
four seeds lie on a circle, as for seeds placed on a regular grid. In
that case the cells are exact squares.

The seeds are either drawn at random, with an explicit seed of the
random generator, or given by the user. Random seeds produce cells of
very different sizes and, occasionally, very short edges. Lloyd
iterations make the mesh more regular: each iteration moves every
seed to the centroid of its cell and recomputes the diagram. The
energy of the mesh, the sum over the cells of the integral of the
squared distance from the seed, does not increase along the
iterations, and the limit is a centroidal Voronoi tessellation, in
which every seed is the centroid of its own cell. The test suite
checks that the cells are convex, that they cover the square exactly,
that every point of a cell is closer to its own seed than to the other
seeds, and that the energy decreases along the Lloyd iterations.

Two further families are not ports of MeshManager 2.0. They were
added to study how a polygonal discretization reacts when the cells
degenerate, and each depends on one distortion parameter that can be
driven towards a limit while the number of cells stays fixed. In the
first family, built by ``small_edge_mesh``, every edge of a uniform
grid of the unit square receives one extra vertex at a fraction
:math:`\varepsilon` of its length from one of its ends. The vertex is
shared by the two cells on either side of the edge, so the mesh is
conforming, and every cell is a square seen as an octagon with four
short edges of length :math:`\varepsilon h` and four long ones of
length :math:`(1-\varepsilon)h`. As :math:`\varepsilon` tends to zero
the shape of the cells does not change, while the ratio of their
shortest edge to their diameter tends to zero. This is the situation
of meshes with small edges studied by Brenner and Sung. A variant
places the extra vertices only on the horizontal or only on the
vertical edges, which gives hexagons with two short edges.

In the second family, built by ``collapsing_quad_mesh``, the vertices
of the grid on every second horizontal line are shifted sideways, in
alternate directions, by :math:`(1-t)h/2`, while the vertices on the
boundary of the square stay fixed. In each row, one cell in two
becomes a trapezoid whose parallel sides have lengths :math:`h` and
:math:`th`, and its neighbours widen to trapezoids with sides
:math:`h` and :math:`(2-t)h`. The parameter value :math:`t = 1`
gives the uniform square mesh, and as :math:`t` tends to zero the
narrow cells collapse towards triangles. These cells remain convex,
and their edges on each straight side are not subdivided, so the
kernel score and the edge-ratio score of the quality indicator stay
equal to one. Only the size score decreases, in proportion to
:math:`t`. Meshes with elongated cells, the third kind of distortion
considered in the companion book, need no new generator, because
``quad_mesh`` with different numbers of cells along the two axes
produces rectangles of any aspect ratio.

The tests check that both families pass the consistency check, cover
the square exactly and have the expected numbers of vertices and
cells. They also compare the edge lengths with their closed-form
values, check that ``collapsing_quad_mesh`` with :math:`t = 1`
reproduces the uniform mesh, and compare the scores of
``meshmanager.quality`` with the values predicted above.

Layered media need meshes whose cells follow the interfaces between
the layers, because the coefficients of the problem jump across them.
The module ``meshmanager.generators.layered`` builds two such families
on the unit square divided into horizontal layers. In both, every cell
lies in one layer, and its region flag records the index of that
layer, so that a solver can assign the coefficient of each cell
without geometric tests. The first family, ``layered_quad_mesh``, is a
grid of quadrilaterals in which the interfaces are grid lines. Its
interior nodes can be displaced at random by a fraction of the local
grid size. A node on an interface, or on the bottom or top side, moves
only along its horizontal line, and a node on a vertical side moves
only along that side, so that the interfaces stay straight and no cell
leaves its layer.

The second family, ``layered_voronoi_mesh``, is closer to the grids of
reservoir models, in which the cells of neighbouring layers are built
independently. Each layer receives its own random seeds, and its
Voronoi diagram is clipped to the strip of the layer by the mirror
construction of ``voronoi_mesh``, now applied to the four sides of the
strip. Lloyd iterations, if requested, act inside each layer. The two
meshes that meet at an interface then have different vertices on it.
To make the glued mesh conforming, every cell edge that lies on an
interface receives, in their order along the edge, the interface
vertices of the other layer that fall strictly inside it. These
vertices are hanging nodes: the cell keeps its convex shape, and its
straight side is split into several collinear edges. This is the
configuration of a corner-point grid along a fault, and the virtual
element method treats such a cell as a polygon with more vertices.

The tests check that both families pass the consistency check, satisfy
the Euler relation and cover the square, that every cell lies inside
the band of its layer and that each layer has the area of its band.
They also check that every interface is covered exactly by edges shared
by one cell of each adjacent layer, with total length one, that the
straight angles of the Voronoi cells occur only on the interfaces, and
that the unperturbed quadrilateral family coincides with the uniform
grid.

