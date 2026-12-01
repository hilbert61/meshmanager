Mesh refinement
===============

Refinement produces a finer mesh from a given one, either everywhere
or only in a set of marked cells. Uniform refinement is the basis of
convergence studies, and local refinement is the basis of adaptive
methods. The module ``meshmanager.refine`` ports the four refinement
routines of ``mesh2D_refiner.hh`` in MeshManager 2.0. Every routine
returns a new mesh and leaves the input mesh unchanged. Every routine
also returns an array ``parent``, which gives for each new cell the
index of the cell of the input mesh that contains it. This array is
what an adaptive solver needs to transfer data from the coarse mesh to
the fine one. The user flags are propagated as in MeshManager 2.0. The
vertices of the input mesh keep their flags, a new face midpoint takes
the flag of its face, a new centroid takes the flag of its cell, and
every new cell inherits the flag of its parent.

The function ``split_triangles`` applies to triangulations. It joins
the midpoints of the three edges of each triangle, and it replaces the
triangle by four triangles that are similar to it, each with one
quarter of its area. If the input is a Delaunay triangulation whose
angles are all acute, the split mesh is again a Delaunay
triangulation. The midpoint of face ``f`` becomes vertex
``n_vertex + f``, so that the numbering of the split mesh follows
directly from that of the input mesh.

The functions ``refine_by_quads`` and ``refine_by_triangles`` split
the marked cells of a general polygonal mesh around their centroids.
The first one joins the centroid of a marked cell to the midpoints of
its faces. A cell with ``n`` vertices is thus replaced by ``n``
quadrilaterals, and refining every cell of a Cartesian grid gives the
grid with half the mesh size. A face midpoint is also a vertex of the
unmarked neighbour across that face, where it becomes a hanging node.
The second function joins the centroid to the vertices of the cell
and creates ``n`` triangles. It adds no point on the faces, so the
unmarked cells do not change. Both constructions are valid when every
marked cell is star-shaped with respect to its centroid. This holds
for convex cells. For a nonconvex cell the condition is checked, and
a cell that fails it is rejected with an error that names it.

Repeated local refinement with ``refine_by_quads`` has a drawback.
Each refinement of a cell leaves a hanging node on its unmarked
neighbours, and a later refinement of a neighbour treats this hanging
node as an ordinary vertex. The neighbour is then split into one
sub-cell per vertex, hanging nodes included, and the number of
vertices per cell grows from one refinement to the next. The function
``refine_polygonal`` avoids this effect by recording a refinement
level for every cell and every vertex. In MeshManager 2.0 the levels
are stored in the user flags. Here they are kept in two explicit
arrays, which the function receives and returns, so that the user
flags remain free for other purposes. The levels of the input mesh
are zero by default. A face of a marked cell receives a midpoint
whose level is one plus the larger level of the two cells that share
the face. A marked cell of level ``L`` is cut along the segments that
join its centroid to its vertices of level ``L + 1``, and the
resulting sub-cells have level ``L + 1``. A hanging node left by an
earlier refinement of a neighbour of the same level has level
``L + 1``, so it becomes one of the cut points instead of producing a
sub-cell of its own. The midpoints of the two halves of the split face
have a higher level and remain ordinary vertices of the sub-cells.
For instance, a quadrilateral with one hanging node is split into
four sub-cells, while ``refine_by_quads`` would split it into five.
As in MeshManager 2.0, the sub-cells of the marked cells come first in
the refined mesh, followed by the unmarked cells.

The tests check, for each routine, that the refined mesh is valid,
that it satisfies the Euler relation, and that the areas of the
children of each cell add up to the area of the parent. They also
check the similarity of the split triangles to their parents, the
uniform refinement of Cartesian grids, the hanging nodes created by
local refinement, the reuse of hanging nodes by ``refine_polygonal``,
and a sequence of five refinements towards a corner of the domain.
