Plotting and VTK output
=======================

A mesh is easier to check when it can be seen. The package offers two
ways to look at a mesh. The module ``meshmanager.plot`` draws a
two-dimensional mesh with matplotlib, and the module ``meshmanager.vtk``
writes it in the file formats of the Visualization Toolkit, which are
read by ParaView and VisIt.

The plotting functions replace the PostScript driver of MeshManager
2.0 (``mesh2D_psout.hh``). That driver wrote its own PostScript
commands. Here matplotlib does the drawing, and the same figure can be
saved as PDF, EPS, PNG or SVG. matplotlib is an optional dependency,
installed with ``pip install meshmanager[plot]``. It is imported only
when a plotting function is called, so the rest of the package works
without it. The function ``plot_mesh`` draws the faces of the mesh as
one collection of segments and the boundary faces with a double line
width. On request it writes the numbers of the vertices, faces and
regions, with the colours of the C++ code: black for vertices, red for
faces and blue for regions. The numbers start from zero, as in the
internal representation, and an offset of one reproduces the numbering
of files written with ``OFFSET 1``. Bullets can mark the vertices, the
face midpoints and the region centroids, and both numbers and bullets
can be restricted to the boundary items or to the interior ones. Two
overlays of MeshManager 2.0 are kept. The centre dual joins the
centroids of adjacent regions, and joins a boundary region to the
midpoints of its boundary faces. The median dual joins each centroid to
the midpoints of the faces of its region. Two further functions are
new. The function ``plot_cell_data`` fills every region with a colour
given by one value per region, and ``plot_vertex_data`` colours the
vertices with one value per vertex. They are meant for quantities such
as refinement levels, errors per cell and, later, mesh quality
indicators.

The VTK writers are pure Python and need no VTK installation. Both
describe the mesh as an unstructured grid of polygon cells, VTK cell
type 7, with a zero third coordinate. The function ``write_vtk`` writes
the legacy ASCII format, which is simple and easy to inspect. The
function ``write_vtu`` writes the XML format, which is the format
recommended by VTK. Its arrays are written in ASCII by default, or as
base64-encoded binary data, which gives smaller files. Data attached
to the regions or to the vertices are passed as dictionaries of named
arrays. An array with one value per item is written as a scalar field,
and an array with two or three components per item as a vector field.
Two components are completed by a zero third component. Integer arrays
keep their type, so that flags and levels remain integers in the file.
The flags of the regions and of the vertices can be added with one
option.

The tests check the plots through the objects that matplotlib creates:
the number of segments, labels and colours, the effect of the offset
and of the restriction to boundary or interior items, and the files
written to disk. The VTK files are read back with a small parser of
the legacy format and with the XML parser of the Python standard
library, and they reproduce the coordinates, the cells and the data
exactly. They are also read with the library ``meshio``.
