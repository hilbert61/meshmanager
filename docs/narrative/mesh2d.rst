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
faces on the same straight line. The design and the names follow the
class ``mesh_2Dv`` of MeshManager 2.0, so that a computation can be
compared, item by item, with the results of that code.

The mesh is described by three primary relations. Each region stores
the list of its faces, which has a different length for each region and
is kept in offset-plus-index form: a single array concatenates the
lists of all the regions, and a second array records where the list of
each region begins. Each face stores its two vertices and its two
regions, which are pairs of fixed length and are kept in arrays with
two columns. All indices start from zero. The vertex coordinates
complete the description, and every other relation is derived from
these data when the mesh is built.

The order of the two vertices of a face defines its direction, and the
order of its two regions is tied to that direction. The first region
lies to the left of the face, when the face is run through from its
first vertex to its second vertex, and the second region lies to the
right. On an interior face the first region is always the one with the
smaller index. On a boundary face the second region is missing, and
its place is taken by a marker with a large negative value. As a
consequence, the unit normal obtained by rotating the face direction
clockwise points from the first region to the second region, and on the
boundary it points out of the domain.

The lists attached to the same item are synchronized, which is the
central property of the data structure. A region runs through its
faces counterclockwise, and its list of faces follows this order. Its
list of vertices is aligned with the list of faces: the vertex in
position j is the vertex at which the face in position j starts, so
that this face joins the vertices in positions j and j + 1. Its list of
neighbouring regions is aligned in the same way: the region in position
j is the region on the other side of the face in position j, or the
missing-region marker if that face lies on the boundary. Around a
vertex, the faces that end at the vertex are listed in increasing
order, and the list of neighbouring vertices gives, in the same
positions, the other end point of each of these faces. Only the list of
the regions around a vertex has no partner of the same length, because
a boundary vertex has one more face than regions; it is given in
increasing order. Algorithms can therefore walk around a region, or
around a vertex, by running through several lists with a single index.

A mesh can be built in three ways, which correspond to the three
builders of MeshManager 2.0 and produce the same mesh from equivalent
data. The first builder receives the vertex coordinates and the vertex
list of each region, in counterclockwise order. It collects all the
sides of all the regions, sorts them by the pair of their vertex
indices, and numbers the faces in this lexicographic order; each face
takes the direction in which it is run through by its region of smaller
index, which becomes its first region. A side that appears more than
twice, or twice in the same direction, means that the input does not
describe a conforming mesh, and the builder stops with an error. The
second builder receives only the vertices and the regions of each face.
It reverses every interior face whose first region has the larger
index, so that the convention above holds, and it reconstructs the
face list of each region by starting from the face of smallest index
and following the shared vertices around the region; a region whose
faces do not close up into a single curve is reported as an error. The
third builder receives the complete description, as stored in a file
of the mesh format, and keeps it unchanged after checking that every
piece agrees with the others and with the conventions. Applied to the
files of the remapped-quadrilateral family, the three builders return
the same mesh, with the same face numbering as the file.

Once built, the topology and the geometry of a mesh do not change, and
all the corresponding arrays are marked as read-only. Each vertex, face
and region carries in addition an integer flag, which the user can set
for any purpose, for instance to mark the regions that belong to
different subdomains. The flags play no role in the construction of the
mesh. They are copied from the input when the input provides them, and
otherwise they take the missing-item value, which means that no meaning
has been assigned. A dedicated method sets them, on request, to the
conventional values for internal and boundary items. A separate
function recomputes every derived relation from the primary data and
checks the conventions and the synchronization of the lists; it is used
by the test suite and can be applied to any mesh. For a mesh of a
simply connected domain, the numbers of vertices V, faces F and regions
R satisfy the Euler relation V - F + R = 1, which provides a further
global check.
