Dual meshes
===========

The dual of a polygonal mesh exchanges the role of cells and vertices.
Each vertex of the primal mesh becomes a cell of the dual mesh, and
each primal cell contributes one point, its centre, to the vertices of
the dual mesh. Dual meshes are useful in two ways. They provide
polygonal meshes with a controlled structure, since the dual of a
triangulation is a mesh of general polygons whose number of edges is
the number of triangles around each vertex. They also provide the
control volumes of vertex-centred finite volume schemes, which are
the natural companions of the lowest-order virtual element method.

The function ``dual_mesh`` in module ``meshmanager.dual`` ports the
three constructions of ``mesh2D_dualize.hh`` in MeshManager 2.0. The
dual cell of an interior vertex is the polygon that joins the centres
of the primal cells around that vertex. The cells are visited in
counterclockwise order. Since the faces of a region are synchronized
with its vertices, the region that follows a region in this order is
the neighbour across the face that ends at the vertex, and no search
is needed. The dual cell of a boundary vertex is closed by the
midpoints of the two boundary faces that meet at the vertex and by
the vertex itself. The walk around a boundary vertex therefore starts
at the cell on the left of the boundary face that leaves the vertex
and stops at the cell on the left of the boundary face that enters it.
The vertices of the dual mesh are numbered in a fixed order: the cell
centres first, in the order of the primal cells, then the midpoints of
the boundary faces, and finally the boundary vertices, both in the
order of the boundary lists of the primal mesh. As a consequence, the
dual cell number ``v`` of the plain construction is the dual cell of
the primal vertex ``v``.

The three variants differ only near the boundary. The plain variant
keeps every boundary vertex. The second variant, called
``boundary_quads``, splits the dual cell of a boundary vertex with
four incident faces, which is a hexagon, into two quadrilaterals along
the line that joins the vertex to the centre of the middle cell. In
this variant the dual cells of the interior vertices come first. The
third variant, called ``no_boundary_hanging``, drops the boundary
vertices whose two boundary faces are aligned. Such a vertex would be
a vertex of the dual cell with a straight angle, which some virtual
element formulations treat as an additional degree of freedom. After
the removal, only the corners of the domain remain as boundary
vertices of the dual mesh. The function ``clean_up_boundary_nodes``
performs the same removal on any mesh, keeps the vertex and region
flags, and joins the two faces that meet at each removed vertex.

The centre of a primal cell is its centroid by default. For a
triangulation the circumcentre is also available. If the primal mesh
is a Delaunay triangulation, the dual cells built on the circumcentres
are the Voronoi cells of the primal vertices, clipped to the domain.
Two right triangles that share their hypotenuse have the same
circumcentre, and the two coincident points are merged into one
vertex of the dual mesh. For instance, the circumcentre dual of a
Cartesian grid of triangles is the Cartesian grid of squares around
the vertices. If the primal cells are convex, the dual cells are valid
polygons. If they are not, a dual cell may fold over itself, and the
builder rejects it.

The tests check that every dual mesh is valid and conserves the area
of the domain, and that it satisfies the Euler relation. They also
check the number of cells and vertices against the counts above. The
dual of a Cartesian grid consists of squares around the interior
vertices, half squares around the boundary vertices and quarter
squares around the corners. Finally, the circumcentre dual of a
perturbed Delaunay triangulation is compared with the Voronoi diagram:
random points of each dual cell are closer to the corresponding
primal vertex than to any other vertex.
