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
