The two-dimensional mesh
========================

A two-dimensional mesh is a partition of a polygonal domain into
polygons, which the package calls *regions*. The sides of the regions
are called *faces*, a name that the package uses in every dimension
for the entities of codimension one. A face is shared by two regions
in the interior of the domain and belongs to a single region on the
boundary. The mesh is conforming in the sense that two regions meet,
if at all, along whole faces or at vertices. A vertex that lies on a
side of a neighbouring polygon, a hanging node, is not an exception
to this rule: it is simply a vertex of that polygon, which therefore
has one more face. Polygons may be nonconvex and may have consecutive
faces on the same straight line.

The mesh is described by a small set of primary relations. The vertex
coordinates are stored in an array with one row per vertex. Each
region stores the list of its vertices, in counterclockwise order, and
the list of its faces, aligned with the vertices so that the face in
position j joins the vertices in positions j and j + 1, cyclically.
These two lists have a different length for each region, and they are
stored in offset-plus-index form: a single array concatenates the lists
of all the regions, and a second array records where the list of each
region begins. Each face stores its two vertices and its two regions,
which are pairs of fixed length and are stored in arrays with two
columns. All indices start from zero.

The order of the two vertices of a face defines its direction, and the
order of its two regions is tied to that direction. The first region
lies to the left of the face, when the face is run through from its
first vertex to its second vertex, and the second region lies to the
right. On a boundary face the second region is missing, and its place
is taken by a negative marker. As a consequence, the unit normal
obtained by rotating the face direction clockwise points from the
first region to the second region, and on the boundary it points out
of the domain. A region runs through each of its faces either in the
face direction, when it is the first region of the face, or in the
opposite direction. The same conventions are used by the files of the
mesh format that the package reads, so that no reordering is needed
when a mesh is read or written.

The relations that go in the opposite direction, from the vertices to
the faces and from the vertices to the regions, are computed from the
primary relations when the mesh is built. They are obtained by
transposing the stored relations, which in offset-plus-index form is a
sort of the concatenated index array. The boundary faces are the faces
without a second region, the boundary vertices are their end points,
and a region is a boundary region if one of its faces lies on the
boundary.

A mesh can be built in two ways. In the first way, the builder receives
only the vertex coordinates and the vertex list of each region. It
visits the regions in order and the sides of each region in order, and
it creates a face the first time that it meets a pair of vertices. The
second time that it meets the same pair, the pair must appear in the
opposite order, because two counterclockwise polygons that share a side
run through it in opposite directions; the second region is then
recorded on the right of the face. A third occurrence, or a second
occurrence in the same direction, means that the input does not
describe a conforming mesh, and the builder stops with an error. In the
second way, the builder receives the complete description of the mesh,
with the face list, the region pair of each face and the face list of
each region, as stored in a mesh file. The builder keeps the numbering
of the faces given in the input, after checking that every piece of
the description agrees with the others and with the conventions above.
This second way allows the results of the package to be compared, face
by face, with those of other codes that read the same files.

Once built, a mesh does not change. All its arrays are marked as
read-only, so that a computation cannot modify the mesh by accident.
A separate function recomputes every derived relation from the primary
data and compares it with the stored one; it is used by the test suite,
and it can be applied by users to any mesh. For a mesh of a simply
connected domain, the numbers of vertices V, faces F and regions R
satisfy the Euler relation V - F + R = 1, which provides a further
global check.
