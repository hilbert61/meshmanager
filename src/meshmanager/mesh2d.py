"""Two-dimensional polygonal meshes.

A :class:`Mesh2D` stores a conforming mesh of polygonal *regions*.
In two dimensions a *face* is an edge of a polygon. The primary data
are the vertex coordinates, the region-vertex and region-face lists
(variable length, in offset-plus-index form) and the face-vertex and
face-region pairs (fixed length). All indices start from zero.

Conventions
-----------
* The vertices of each region are listed counterclockwise, and the
  ``j``-th face of a region joins its ``j``-th and ``(j+1)``-th
  vertices (cyclically).
* Each face is oriented from ``face_vrtx(f, 0)`` to ``face_vrtx(f, 1)``.
  Region ``face_regn(f, 0)`` lies to the left of this direction and
  region ``face_regn(f, 1)`` to the right; on a boundary face the right
  region is :data:`~meshmanager.constants.UNSET`. The unit normal of a
  face therefore points from region 0 to region 1.

Meshes are built by the functions of :mod:`meshmanager.build2d` and are
read-only afterwards.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .constants import UNSET
from .csr import CSR

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


class Mesh2D:
    """Conforming mesh of polygons.

    Instances are created by :func:`meshmanager.build2d.build_mesh2d`
    or :func:`meshmanager.build2d.build_mesh2d_full`, which validate the
    input; the constructor itself assumes consistent data.

    Parameters
    ----------
    coords : ndarray of float, shape (n_vertex, 2)
        Vertex coordinates.
    regn_vrtx : CSR
        Vertices of each region, counterclockwise.
    regn_face : CSR
        Faces of each region, aligned with ``regn_vrtx``.
    face_vrtx : ndarray of int, shape (n_face, 2)
        The two vertices of each face, in the face direction.
    face_regn : ndarray of int, shape (n_face, 2)
        Left and right region of each face (right is ``UNSET`` on the
        boundary).
    """

    def __init__(self, coords: FloatArray, regn_vrtx: CSR, regn_face: CSR,
                 face_vrtx: IntArray, face_regn: IntArray) -> None:
        self._coords = _readonly(np.array(coords, dtype=np.float64))
        self._regn_vrtx = regn_vrtx
        self._regn_face = regn_face
        self._face_vrtx = _readonly(np.array(face_vrtx, dtype=np.int64))
        self._face_regn = _readonly(np.array(face_regn, dtype=np.int64))
        nv = self._coords.shape[0]
        # transposed relations
        self._vrtx_regn = regn_vrtx.transpose(nv)
        self._vrtx_face = CSR(
            np.arange(0, 2 * self.n_face() + 1, 2),
            self._face_vrtx.ravel()).transpose(nv)
        # boundary lists and flags
        bnd = self._face_regn[:, 1] == UNSET
        self._is_bnd_face = _readonly(bnd)
        self._bnd_face = _readonly(np.flatnonzero(bnd).astype(np.int64))
        is_bv = np.zeros(nv, dtype=bool)
        is_bv[self._face_vrtx[bnd].ravel()] = True
        self._is_bnd_vrtx = _readonly(is_bv)
        self._bnd_vrtx = _readonly(np.flatnonzero(is_bv).astype(np.int64))
        is_br = np.zeros(self.n_region(), dtype=bool)
        is_br[self._face_regn[bnd, 0]] = True
        self._is_bnd_regn = _readonly(is_br)

    # ------------------------------------------------------------------
    # sizes
    # ------------------------------------------------------------------
    def n_vertex(self) -> int:
        """Number of vertices."""
        return int(self._coords.shape[0])

    def n_face(self) -> int:
        """Number of faces (edges)."""
        return int(self._face_vrtx.shape[0])

    def n_region(self) -> int:
        """Number of regions (polygons)."""
        return self._regn_vrtx.n_rows

    # ------------------------------------------------------------------
    # vertices
    # ------------------------------------------------------------------
    def coords_V(self, iV: int, s: int | None = None):
        """Coordinates of vertex ``iV``, or its coordinate ``s``."""
        if s is None:
            return self._coords[iV]
        return float(self._coords[iV, s])

    # ------------------------------------------------------------------
    # region-vertex and region-face relations
    # ------------------------------------------------------------------
    def n_regn_vrtx(self, iR: int) -> int:
        """Number of vertices of region ``iR``."""
        return self._regn_vrtx.row_len(iR)

    def regn_vrtx(self, iR: int, j: int) -> int:
        """Vertex ``j`` (local index) of region ``iR``."""
        return self._regn_vrtx.entry(iR, j)

    def get_regn_vrtx(self, iR: int) -> IntArray:
        """Vertices of region ``iR``, counterclockwise."""
        return self._regn_vrtx.row(iR)

    def n_regn_face(self, iR: int) -> int:
        """Number of faces of region ``iR``."""
        return self._regn_face.row_len(iR)

    def regn_face(self, iR: int, j: int) -> int:
        """Face ``j`` (local index) of region ``iR``.

        It joins the local vertices ``j`` and ``j + 1`` (cyclically).
        """
        return self._regn_face.entry(iR, j)

    def get_regn_face(self, iR: int) -> IntArray:
        """Faces of region ``iR``, aligned with its vertices."""
        return self._regn_face.row(iR)

    def ok_regn_face(self, iR: int, j: int) -> bool:
        """Orientation of face ``j`` of region ``iR``.

        Return ``True`` if the region runs through the face in the face
        direction, that is, if the region is the left region of the
        face (so the face normal points outward from the region).
        """
        return bool(self._face_regn[self.regn_face(iR, j), 0] == iR)

    # ------------------------------------------------------------------
    # face relations
    # ------------------------------------------------------------------
    def face_vrtx(self, iF: int, k: int) -> int:
        """Vertex ``k`` (0 or 1) of face ``iF``."""
        return int(self._face_vrtx[iF, k])

    def get_face_vrtx(self, iF: int) -> IntArray:
        """The two vertices of face ``iF``, in the face direction."""
        return self._face_vrtx[iF]

    def face_regn(self, iF: int, k: int) -> int:
        """Region ``k`` (0 = left, 1 = right) of face ``iF``.

        The right region of a boundary face is ``UNSET``.
        """
        return int(self._face_regn[iF, k])

    def get_face_regn(self, iF: int) -> IntArray:
        """Left and right region of face ``iF``."""
        return self._face_regn[iF]

    # ------------------------------------------------------------------
    # transposed relations
    # ------------------------------------------------------------------
    def n_vrtx_face(self, iV: int) -> int:
        """Number of faces that share vertex ``iV``."""
        return self._vrtx_face.row_len(iV)

    def get_vrtx_face(self, iV: int) -> IntArray:
        """Faces that share vertex ``iV``, in increasing order."""
        return self._vrtx_face.row(iV)

    def n_vrtx_regn(self, iV: int) -> int:
        """Number of regions that share vertex ``iV``."""
        return self._vrtx_regn.row_len(iV)

    def get_vrtx_regn(self, iV: int) -> IntArray:
        """Regions that share vertex ``iV``, in increasing order."""
        return self._vrtx_regn.row(iV)

    # ------------------------------------------------------------------
    # boundary
    # ------------------------------------------------------------------
    def is_bnd_face(self, iF: int) -> bool:
        """``True`` if face ``iF`` lies on the boundary."""
        return bool(self._is_bnd_face[iF])

    def is_bnd_vrtx(self, iV: int) -> bool:
        """``True`` if vertex ``iV`` lies on the boundary."""
        return bool(self._is_bnd_vrtx[iV])

    def is_bnd_regn(self, iR: int) -> bool:
        """``True`` if region ``iR`` has at least one boundary face."""
        return bool(self._is_bnd_regn[iR])

    def n_bnd_face(self) -> int:
        """Number of boundary faces."""
        return int(self._bnd_face.size)

    def get_bnd_face(self) -> IntArray:
        """Boundary faces, in increasing order."""
        return self._bnd_face

    def n_bnd_vrtx(self) -> int:
        """Number of boundary vertices."""
        return int(self._bnd_vrtx.size)

    def get_bnd_vrtx(self) -> IntArray:
        """Boundary vertices, in increasing order."""
        return self._bnd_vrtx

    # ------------------------------------------------------------------
    # whole datasets (read-only), for vectorized use
    # ------------------------------------------------------------------
    @property
    def coords(self) -> FloatArray:
        """Vertex coordinates, shape (n_vertex, 2)."""
        return self._coords

    @property
    def face_vrtx_array(self) -> IntArray:
        """Face-vertex pairs, shape (n_face, 2)."""
        return self._face_vrtx

    @property
    def face_regn_array(self) -> IntArray:
        """Face-region pairs, shape (n_face, 2)."""
        return self._face_regn

    @property
    def regn_vrtx_csr(self) -> CSR:
        """Region-vertex relation."""
        return self._regn_vrtx

    @property
    def regn_face_csr(self) -> CSR:
        """Region-face relation."""
        return self._regn_face

    @property
    def vrtx_face_csr(self) -> CSR:
        """Vertex-face relation (transpose of face-vertex)."""
        return self._vrtx_face

    @property
    def vrtx_regn_csr(self) -> CSR:
        """Vertex-region relation (transpose of region-vertex)."""
        return self._vrtx_regn

    def __repr__(self) -> str:
        return (f"Mesh2D(n_vertex={self.n_vertex()}, "
                f"n_face={self.n_face()}, n_region={self.n_region()})")


__all__ = ["Mesh2D"]
