Mesh quality
============

The accuracy of a polygonal discretization depends on the shape of
the cells, and the convergence theory of the virtual element method
rests on geometric assumptions such as star-shapedness with respect to
a ball and a lower bound on the ratio of the shortest edge to the
diameter. These assumptions are qualitative. They say which families
of meshes are admissible, but they do not say how good a given mesh
is. The module ``meshmanager.quality`` implements a quantitative
indicator that answers this second question. It is the indicator of
Sorgente, Biasotti, Manzini and Spagnuolo, in the form given in
equation (30) of their survey of mesh quality indicators (Computer
Graphics Forum 42(2), 2023).

The indicator combines four scores, each between zero and one, that
measure a polygon :math:`E` with area :math:`A_E` and diameter
:math:`h_E`. The first score is the ratio
:math:`\rho_1 = A_K/A_E`, where :math:`K` is the kernel of
:math:`E`, the set of points from which the whole polygon is visible.
It equals one for a convex polygon and zero for a polygon that is not
star-shaped. The second score is
:math:`\rho_2 = \min\{\sqrt{A_E}, h_{\min}\}/h_E`, where
:math:`h_{\min}` is the length of the shortest edge. It penalizes
elongated cells and cells with very short edges. The third score is
:math:`\rho_3 = 3/n_E`, where :math:`n_E` is the number of edges, so
that cells with many edges, hanging nodes included, receive a lower
score. The fourth score looks at the straight sides of the polygon. A
straight side is a maximal chain of collinear edges, and it contains
more than one edge only when hanging nodes lie on it. On each side
the ratio of the shortest edge to the longest edge is computed, and
:math:`\rho_4` is the smallest of these ratios. A hanging node at the
midpoint of a side therefore leaves :math:`\rho_4` equal to one,
while a hanging node at one third of a side gives :math:`\rho_4 =
1/2`.

The element indicator is

.. math::

   \rho = \sqrt{\frac{\rho_1\rho_2 + \rho_1\rho_3 + \rho_1\rho_4}{3}}.

The kernel score multiplies every other score, so a polygon that is
not star-shaped receives the value zero whatever its other features.
The indicator does not reach one, even on the best cells. An
equilateral triangle has :math:`\rho_2 = (\sqrt{3}/4)^{1/2}`, which
gives :math:`\rho \approx 0.94`, and a square gives
:math:`\rho \approx 0.91`. The indicator is invariant under
translations, rotations and uniform scalings. The mesh indicator is
the mean of the element indicators. The module also returns the
minimum and the index of the cell where it is attained, since a single
bad cell often limits the accuracy of the whole computation.

The kernel of a polygon whose vertices are listed counterclockwise is
the intersection of the half-planes to the left of its edges. The
module computes it by clipping the bounding box of the polygon with
each half-plane in turn, as in the Sutherland--Hodgman algorithm. The
intermediate polygons are convex, and so is the result. A convex cell
is recognized beforehand from the signs of the cross products at its
vertices, and its kernel score is set to one without clipping. The
straight sides are found from the vertices where the boundary turns.
A vertex whose two edges are collinear and point the same way is not a
corner, and the straight sides are the chains of edges between two
consecutive corners. A single relative tolerance governs both
decisions. It is the fraction of the diameter below which a point is
considered to lie on an edge line, and the bound on the sine of the
turning angle below which a vertex is not a corner. Its default value
is :math:`10^{-10}`.

The tests compare the scores with closed-form values on regular
polygons, on an L-shaped cell, on a cross-shaped cell and on cells with
hanging nodes at prescribed positions. They also follow sequences of
cells that degenerate, either because their aspect ratio grows or
because their kernel shrinks. The emptiness of the kernel is checked
independently with a linear program that computes the largest distance
of a point from the outside of every edge line. On the nonconvex
octagon meshes of the companion book, the two computations agree on
every cell.
