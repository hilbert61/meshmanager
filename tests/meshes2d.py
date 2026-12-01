"""Hand-built two-dimensional meshes used by the tests.

Each function returns the vertex coordinates and the region-vertex
lists (zero-based, counterclockwise).
"""

import numpy as np


def unit_square():
    coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    return np.array(coords), [[0, 1, 2, 3]]


def two_triangles():
    coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    return np.array(coords), [[0, 1, 2], [0, 2, 3]]


def l_shaped_cell():
    """A single nonconvex hexagon with a reflex vertex at (1, 1)."""
    coords = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0),
              (1.0, 2.0), (0.0, 2.0)]
    return np.array(coords), [[0, 1, 2, 3, 4, 5]]


def hanging_node():
    """A unit square next to two squares of side 1/2.

    Vertex 2, at (1, 1/2), is a hanging node: it is a vertex of the
    two small squares and lies on the right side of the large square,
    which is therefore a pentagon.
    """
    coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0),
              (0.0, 1.0), (1.5, 0.0), (1.5, 0.5), (1.5, 1.0)]
    regions = [[0, 1, 2, 3, 4], [1, 5, 6, 2], [2, 6, 7, 3]]
    return np.array(coords), regions


def grid_2x2_full():
    """A 2 x 2 grid with its complete description, as in a .mesh file.

    The data are written one-based, in the layout of the files of the
    Mesh-Quads-Remapped family (cell 0 means no neighbour), and shifted
    to zero-based before being returned, as a reader does when OFFSET
    is 1.
    """
    points = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0),
              (0.0, 0.5), (0.5, 0.5), (1.0, 0.5),
              (0.0, 1.0), (0.5, 1.0), (1.0, 1.0)]
    cells_points = [[1, 2, 5, 4], [2, 3, 6, 5], [4, 5, 8, 7],
                    [5, 6, 9, 8]]
    cells_edges = [[1, 4, 6, 2], [3, 5, 8, 4], [6, 9, 11, 7],
                   [8, 10, 12, 9]]
    edges = [(1, 2, 1, 0), (4, 1, 1, 0), (2, 3, 2, 0), (2, 5, 1, 2),
             (3, 6, 2, 0), (5, 4, 1, 3), (7, 4, 3, 0), (6, 5, 2, 4),
             (5, 8, 3, 4), (6, 9, 4, 0), (8, 7, 3, 0), (9, 8, 4, 0)]
    offset = 1
    edges = np.array(edges) - offset
    return dict(
        coords=np.array(points),
        regn_vrtx=[[v - offset for v in c] for c in cells_points],
        regn_face=[[e - offset for e in c] for c in cells_edges],
        face_vrtx=edges[:, :2],
        face_regn=edges[:, 2:],
    )


def regular_polygon(n, radius=1.0, center=(0.0, 0.0)):
    """A single regular polygon with n vertices."""
    t = 2.0 * np.pi * np.arange(n) / n
    coords = np.column_stack((center[0] + radius * np.cos(t),
                              center[1] + radius * np.sin(t)))
    return coords, [list(range(n))]


def remapped_quads(n, w=0.075):
    """An n x n mesh of the unit square, smoothly distorted.

    The map is the one of the Mesh-Quads-Remapped family:
    x = xi + w sin(2 pi xi) sin(2 pi eta), and the same for y.
    """
    t = np.linspace(0.0, 1.0, n + 1)
    xi, eta = np.meshgrid(t, t)
    bump = w * np.sin(2 * np.pi * xi) * np.sin(2 * np.pi * eta)
    coords = np.column_stack(((xi + bump).ravel(), (eta + bump).ravel()))
    regions = []
    for j in range(n):
        for i in range(n):
            v = j * (n + 1) + i
            regions.append([v, v + 1, v + n + 2, v + n + 1])
    return coords, regions
