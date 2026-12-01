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
