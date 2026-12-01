"""Two-dimensional polygonal meshes.

A :class:`Mesh2D` stores a conforming mesh of polygonal *regions*. In
two dimensions a *face* is an edge of a polygon. The design and the
names follow the class ``mesh_2Dv`` of MeshManager 2.0. All indices
start from zero.

Primary data
------------
* vertex coordinates;
* region-face lists (``RegnFace``), of variable length;
* face-vertex pairs (``FaceVrtx``) and face-region pairs (``FaceRegn``).

Every other relation is derived from these and computed once, when the
mesh is built.

Conventions
-----------
* Face ``iF`` is directed from ``face_vrtx(iF, 0)`` to
  ``face_vrtx(iF, 1)``. Region ``face_regn(iF, 0)`` lies to the left of
  this direction and region ``face_regn(iF, 1)`` to the right. On an
  interior face the left region has the smaller index; on a boundary
  face the right region is :data:`~meshmanager.constants.UNSET`. The
  unit normal of a face points from region 0 to region 1.
* Each region runs through its faces counterclockwise. Its face
  ``ilF`` joins its local vertices ``ilF`` and ``ilF + 1``
  (cyclically), and vertex ``ilF`` is the vertex at which face ``ilF``
  starts.

Synchronized lists
------------------
Lists of the same item and of the same length are aligned position by
position:

* ``get_regn_face(iR)[j]``, ``get_regn_regn(iR)[j]`` and
  ``get_regn_vrtx(iR)[j]`` are face ``j`` of region ``iR``, the region
  on the other side of that face (``UNSET`` on the boundary), and the
  vertex at which that face starts;
* ``get_vrtx_face(iV)[j]``, ``get_vrtx_vrtx(iV)[j]`` and
  ``ok_vrtx_face(iV, j)`` are a face that has ``iV`` as an end point,
  its other end point, and whether it starts at ``iV``.

Geometry
--------
The geometric quantities are computed once, when the mesh is built:
region areas, centroids, vertex averages and diameters; face lengths,
midpoints, unit tangents and unit normals; the bounding box and the
mesh sizes. Their definitions are those of MeshManager 2.0.

Meshes are built by the functions of :mod:`meshmanager.build2d`. The
topology and the geometry are read-only; the external flags and the
mesh name can be changed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .constants import UNSET, flag_BOUNDARY, flag_INTERNAL
from .csr import CSR
from .geometry import (
    face_geometry,
    region_diameters,
    region_geometry,
    region_max_face_length,
)

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _flags(values, n: int, what: str) -> IntArray:
    if values is None:
        return np.full(n, UNSET, dtype=np.int64)
    values = np.array(values, dtype=np.int64)
    if values.shape != (n,):
        raise ValueError(f"{what} must have length {n}")
    return values


class Mesh2D:
    """Conforming mesh of polygons.

    Instances are created by the builders of
    :mod:`meshmanager.build2d`, which validate the input; the
    constructor itself assumes consistent data.

    Parameters
    ----------
    coords : ndarray of float, shape (n_vertex, 2)
        Vertex coordinates.
    regn_face : CSR
        Faces of each region, counterclockwise.
    face_vrtx : ndarray of int, shape (n_face, 2)
        The two vertices of each face, in the face direction.
    face_regn : ndarray of int, shape (n_face, 2)
        Left and right region of each face.
    fV, fF, fR : array_like of int, optional
        External flags of vertices, faces and regions (default
        ``UNSET``).
    name : str, optional
        Mesh name (default ``"mesh-2D"``).
    """

    def __init__(self, coords, regn_face: CSR, face_vrtx, face_regn,
                 fV=None, fF=None, fR=None, name: str = "mesh-2D") -> None:
        self._coords = _readonly(np.array(coords, dtype=np.float64))
        self._regn_face = regn_face
        self._face_vrtx = _readonly(np.array(face_vrtx, dtype=np.int64))
        self._face_regn = _readonly(np.array(face_regn, dtype=np.int64))
        nv, nf, nr = (self._coords.shape[0], self._face_vrtx.shape[0],
                      regn_face.n_rows)
        # region-vertex lists, derived from the faces: vertex j of a
        # region is the vertex at which its face j starts
        regn_of = np.repeat(np.arange(nr, dtype=np.int64),
                            regn_face.lengths())
        faces = regn_face.idx
        forward = self._face_regn[faces, 0] == regn_of
        start = np.where(forward, self._face_vrtx[faces, 0],
                         self._face_vrtx[faces, 1])
        self._regn_vrtx = CSR(regn_face.ptr, start)
        # vertex-face lists: faces in increasing order
        self._vrtx_face = CSR(np.arange(0, 2 * nf + 1, 2),
                              self._face_vrtx.ravel()).transpose(nv)
        # vertex-region lists: regions in increasing order, no repetition
        self._vrtx_regn = self._regn_vrtx.transpose(nv)
        # boundary lists, sorted
        bnd = self._face_regn[:, 1] == UNSET
        self._bnd_face = _readonly(np.flatnonzero(bnd).astype(np.int64))
        self._bnd_vrtx = _readonly(
            np.unique(self._face_vrtx[bnd].ravel()).astype(np.int64))
        self._bnd_regn = _readonly(
            np.unique(self._face_regn[bnd, 0]).astype(np.int64))
        self._is_bnd_face = _readonly(bnd)
        self._is_bnd_vrtx = np.zeros(nv, dtype=bool)
        self._is_bnd_vrtx[self._bnd_vrtx] = True
        _readonly(self._is_bnd_vrtx)
        self._is_bnd_regn = np.zeros(nr, dtype=bool)
        self._is_bnd_regn[self._bnd_regn] = True
        _readonly(self._is_bnd_regn)
        # geometry
        (self._face_length, self._face_mid, self._face_tng,
         self._face_nor) = face_geometry(self._coords, self._face_vrtx)
        (self._regn_area, self._regn_coords,
         self._regn_vavg) = region_geometry(self._coords, self._regn_vrtx)
        self._regn_diam = region_diameters(self._coords, self._regn_vrtx)
        self._regn_hface = region_max_face_length(regn_face,
                                                  self._face_length)
        for a in (self._face_length, self._face_mid, self._face_tng,
                  self._face_nor, self._regn_area, self._regn_coords,
                  self._regn_vavg, self._regn_diam, self._regn_hface):
            _readonly(a)
        self._bb_min = self._coords.min(axis=0)
        self._bb_max = self._coords.max(axis=0)
        sq = np.sqrt(self._regn_area)
        self._hmax = float(self._regn_diam.max())
        self._hmin = float(self._face_length.min())
        self._hsqr = float(sq.max())
        self._havg = float(sq.mean())
        # external flags (writable)
        self._fV = _flags(fV, nv, "fV")
        self._fF = _flags(fF, nf, "fF")
        self._fR = _flags(fR, nr, "fR")
        self._name = str(name)

    # ------------------------------------------------------------------
    # cardinality of the sets of mesh items
    # ------------------------------------------------------------------
    def n_region(self) -> int:
        """Number of regions."""
        return self._regn_face.n_rows

    def n_face(self) -> int:
        """Number of faces."""
        return int(self._face_vrtx.shape[0])

    def n_vertex(self) -> int:
        """Number of vertices."""
        return int(self._coords.shape[0])

    def n_bregion(self) -> int:
        """Number of boundary regions."""
        return int(self._bnd_regn.size)

    def n_bface(self) -> int:
        """Number of boundary faces."""
        return int(self._bnd_face.size)

    def n_bvertex(self) -> int:
        """Number of boundary vertices."""
        return int(self._bnd_vrtx.size)

    def get_bnd_regn(self, ilR: int) -> int:
        """Boundary region ``ilR`` of the sorted list of boundary regions."""
        return int(self._bnd_regn[ilR])

    def get_bnd_face(self, ilF: int) -> int:
        """Boundary face ``ilF`` of the sorted list of boundary faces."""
        return int(self._bnd_face[ilF])

    def get_bnd_vrtx(self, ilV: int) -> int:
        """Boundary vertex ``ilV`` of the sorted list of boundary vertices."""
        return int(self._bnd_vrtx[ilV])

    # ------------------------------------------------------------------
    # topological methods (global index, local index)
    # ------------------------------------------------------------------
    def regn_face(self, iR: int, ilF: int) -> int:
        """Face ``ilF`` of region ``iR``."""
        return self._regn_face.entry(iR, ilF)

    def regn_vrtx(self, iR: int, ilV: int) -> int:
        """Vertex ``ilV`` of region ``iR`` (where face ``ilV`` starts)."""
        return self._regn_vrtx.entry(iR, ilV)

    def face_vrtx(self, iF: int, ilV: int) -> int:
        """Vertex ``ilV`` (0 or 1) of face ``iF``."""
        return int(self._face_vrtx[iF, ilV])

    def face_regn(self, iF: int, ilR: int) -> int:
        """Region ``ilR`` (0 = left, 1 = right or ``UNSET``) of ``iF``."""
        return int(self._face_regn[iF, ilR])

    def vrtx_face(self, iV: int, ilF: int) -> int:
        """Face ``ilF`` of vertex ``iV``."""
        return self._vrtx_face.entry(iV, ilF)

    def vrtx_vrtx(self, iV: int, ilF: int) -> int:
        """Other end point of face ``ilF`` of vertex ``iV``."""
        f = self.vrtx_face(iV, ilF)
        v0, v1 = self._face_vrtx[f]
        return int(v1 if v0 == iV else v0)

    def n_regn_face(self, iR: int) -> int:
        """Number of faces of region ``iR``."""
        return self._regn_face.row_len(iR)

    def n_regn_vrtx(self, iR: int) -> int:
        """Number of vertices of region ``iR``."""
        return self._regn_face.row_len(iR)

    def n_face_vrtx(self, iF: int) -> int:
        """Number of vertices of a face (always 2)."""
        self._face_vrtx[iF]  # range check
        return 2

    def n_face_regn(self, iF: int) -> int:
        """Size of the face-region pair (always 2, as in MeshManager)."""
        self._face_regn[iF]  # range check
        return 2

    def n_vrtx_face(self, iV: int) -> int:
        """Number of faces of vertex ``iV``."""
        return self._vrtx_face.row_len(iV)

    def n_vrtx_vrtx(self, iV: int) -> int:
        """Number of vertices connected to ``iV`` by a face."""
        return self._vrtx_face.row_len(iV)

    def ok_regn_face(self, iR: int, ilF: int) -> bool:
        """``True`` if face ``ilF`` of region ``iR`` points out of it.

        This happens when ``iR`` is the left region of the face, so that
        the region runs through the face in the face direction.
        """
        return bool(self._face_regn[self.regn_face(iR, ilF), 0] == iR)

    def ok_vrtx_face(self, iV: int, ilF: int) -> bool:
        """``True`` if face ``ilF`` of vertex ``iV`` starts at ``iV``."""
        return bool(self._face_vrtx[self.vrtx_face(iV, ilF), 0] == iV)

    # ------------------------------------------------------------------
    # lists of mesh items; lists of the same item are synchronized
    # ------------------------------------------------------------------
    def get_regn_regn(self, iR: int) -> IntArray:
        """Regions across the faces of ``iR`` (``UNSET`` on the boundary).

        Item ``j`` is the region on the other side of face ``j`` of
        ``iR``.
        """
        fr = self._face_regn[self._regn_face.row(iR)]
        return np.where(fr[:, 0] == iR, fr[:, 1], fr[:, 0])

    def get_regn_face(self, iR: int) -> IntArray:
        """Faces of region ``iR``, counterclockwise."""
        return self._regn_face.row(iR)

    def get_regn_vrtx(self, iR: int) -> IntArray:
        """Vertices of region ``iR``; vertex ``j`` starts face ``j``."""
        return self._regn_vrtx.row(iR)

    def get_face_regn(self, iF: int) -> IntArray:
        """Regions of face ``iF``: the left one, then the right one if any."""
        fr = self._face_regn[iF]
        return fr[:1] if fr[1] == UNSET else fr

    def get_face_face(self, iF: int) -> IntArray:
        """Faces that share a vertex with ``iF``.

        The faces of the first vertex come first, then those of the
        second vertex, each group in increasing order.
        """
        v0, v1 = self._face_vrtx[iF]
        out = np.concatenate((self._vrtx_face.row(v0),
                              self._vrtx_face.row(v1)))
        return out[out != iF]

    def get_face_vrtx(self, iF: int) -> IntArray:
        """The two vertices of face ``iF``, in the face direction."""
        return self._face_vrtx[iF]

    def get_vrtx_regn(self, iV: int) -> IntArray:
        """Regions of vertex ``iV``, in increasing order."""
        return self._vrtx_regn.row(iV)

    def get_vrtx_face(self, iV: int) -> IntArray:
        """Faces of vertex ``iV``, in increasing order."""
        return self._vrtx_face.row(iV)

    def get_vrtx_vrtx(self, iV: int) -> IntArray:
        """Other end points of the faces of ``iV``, synchronized with them."""
        fv = self._face_vrtx[self._vrtx_face.row(iV)]
        return np.where(fv[:, 0] == iV, fv[:, 1], fv[:, 0])

    def get_local_regn_face(self, iR: int, iF: int) -> int:
        """Local position of face ``iF`` in region ``iR``, or ``-1``."""
        hits = np.flatnonzero(self._regn_face.row(iR) == iF)
        return int(hits[0]) if hits.size else -1

    # ------------------------------------------------------------------
    # boundary items
    # ------------------------------------------------------------------
    def is_boundary_vrtx(self, iV: int) -> bool:
        """``True`` if vertex ``iV`` lies on the boundary."""
        return bool(self._is_bnd_vrtx[iV])

    def is_boundary_face(self, iF: int) -> bool:
        """``True`` if face ``iF`` lies on the boundary."""
        return bool(self._is_bnd_face[iF])

    def is_boundary_regn(self, iR: int) -> bool:
        """``True`` if region ``iR`` has a boundary face."""
        return bool(self._is_bnd_regn[iR])

    def is_internal_vrtx(self, iV: int) -> bool:
        """``True`` if vertex ``iV`` is not on the boundary."""
        return not self.is_boundary_vrtx(iV)

    def is_internal_face(self, iF: int) -> bool:
        """``True`` if face ``iF`` is not on the boundary."""
        return not self.is_boundary_face(iF)

    def is_internal_regn(self, iR: int) -> bool:
        """``True`` if region ``iR`` has no boundary face."""
        return not self.is_boundary_regn(iR)

    # ------------------------------------------------------------------
    # coordinates
    # ------------------------------------------------------------------
    def coords_V(self, iV: int, s: int | None = None):
        """Coordinates of vertex ``iV``, or its coordinate ``s``."""
        if s is None:
            return self._coords[iV]
        return float(self._coords[iV, s])

    def coords_F(self, iF: int, s: int | None = None):
        """Midpoint of face ``iF``, or its coordinate ``s``."""
        if s is None:
            return self._face_mid[iF]
        return float(self._face_mid[iF, s])

    def coords_R(self, iR: int, s: int | None = None):
        """Centroid of region ``iR``, or its coordinate ``s``.

        The centroid is the barycentre of the polygon, computed exactly
        from its area and first moments.
        """
        if s is None:
            return self._regn_coords[iR]
        return float(self._regn_coords[iR, s])

    def vrtx_avg_R(self, iR: int, s: int | None = None):
        """Average of the vertex coordinates of region ``iR``.

        This point is not in MeshManager 2.0; it is used by the
        lowest-order virtual element method of the book.
        """
        if s is None:
            return self._regn_vavg[iR]
        return float(self._regn_vavg[iR, s])

    # ------------------------------------------------------------------
    # geometric measures and directions
    # ------------------------------------------------------------------
    def get_regn_measure(self, iR: int) -> float:
        """Area of region ``iR``."""
        return float(self._regn_area[iR])

    def get_face_measure(self, iF: int) -> float:
        """Length of face ``iF``."""
        return float(self._face_length[iF])

    def get_tng(self, iF: int, s: int | None = None):
        """Unit tangent of face ``iF`` (from vertex 0 to vertex 1).

        With ``s``, return its component ``s`` only.
        """
        if s is None:
            return self._face_tng[iF]
        return float(self._face_tng[iF, s])

    def get_nor(self, iF: int, s: int | None = None):
        """Unit normal of face ``iF``, from region 0 to region 1.

        It is the unit tangent rotated clockwise, ``(t_y, -t_x)``; on the
        boundary it points out of the domain. With ``s``, return its
        component ``s`` only.
        """
        if s is None:
            return self._face_nor[iF]
        return float(self._face_nor[iF, s])

    # ------------------------------------------------------------------
    # bounding box
    # ------------------------------------------------------------------
    def eval_bbox(self, retstr: str | None = None):
        """Bounding box, or one of its bounds.

        Without argument, return ``(xmin, ymin, xmax, ymax)``. With
        ``retstr`` equal to ``"xmin"``, ``"ymin"``, ``"xmax"`` or
        ``"ymax"``, return that bound; any other string returns 0, as in
        MeshManager 2.0.
        """
        if retstr is None:
            return self.bbox()
        return {"xmin": self.xmin(), "ymin": self.ymin(),
                "xmax": self.xmax(), "ymax": self.ymax()}.get(retstr, 0.0)

    def min_coords(self, s: int) -> float:
        """Smallest vertex coordinate in direction ``s``."""
        return float(self._bb_min[s])

    def max_coords(self, s: int) -> float:
        """Largest vertex coordinate in direction ``s``."""
        return float(self._bb_max[s])

    def xmin(self) -> float:
        """Smallest x coordinate."""
        return float(self._bb_min[0])

    def ymin(self) -> float:
        """Smallest y coordinate."""
        return float(self._bb_min[1])

    def xmax(self) -> float:
        """Largest x coordinate."""
        return float(self._bb_max[0])

    def ymax(self) -> float:
        """Largest y coordinate."""
        return float(self._bb_max[1])

    def bbox(self) -> tuple[float, float, float, float]:
        """Bounding box ``(xmin, ymin, xmax, ymax)``."""
        return (self.xmin(), self.ymin(), self.xmax(), self.ymax())

    def change_bbox(self, new_xmin: float, new_ymin: float,
                    new_xmax: float, new_ymax: float) -> Mesh2D:
        """Return a copy of the mesh mapped onto a new bounding box.

        Each coordinate is mapped by the affine function that sends the
        old bounds onto the new ones. The topology, the flags and the
        name are copied; every geometric quantity of the new mesh is
        computed from its new coordinates. The mesh itself is not
        changed.
        """
        if not (new_xmax > new_xmin and new_ymax > new_ymin):
            raise ValueError("the new bounding box is empty")
        lo, hi = self._bb_min, self._bb_max
        new_lo = np.array([new_xmin, new_ymin], dtype=np.float64)
        new_hi = np.array([new_xmax, new_ymax], dtype=np.float64)
        x = self._coords
        coords = ((x - lo) * new_hi + (hi - x) * new_lo) / (hi - lo)
        return Mesh2D(coords, self._regn_face, self._face_vrtx,
                      self._face_regn, fV=self._fV.copy(),
                      fF=self._fF.copy(), fR=self._fR.copy(),
                      name=self._name)

    # ------------------------------------------------------------------
    # mesh sizes
    # ------------------------------------------------------------------
    def h_max(self) -> float:
        """Largest region diameter."""
        return self._hmax

    def h_min(self) -> float:
        """Smallest face length."""
        return self._hmin

    def h_sqr(self) -> float:
        """Largest square root of a region area."""
        return self._hsqr

    def h_avg(self) -> float:
        """Mean of the square roots of the region areas."""
        return self._havg

    def h_regn(self, iR: int) -> float:
        """Diameter of region ``iR`` (largest vertex-to-vertex distance)."""
        return float(self._regn_diam[iR])

    def h_regn_face(self, iR: int) -> float:
        """Length of the longest face of region ``iR``."""
        return float(self._regn_hface[iR])

    def eval_mesh_size(self, retstr: str = "") -> float:
        """Mesh size selected by ``retstr``.

        ``"hmin"``, ``"hmax"``, ``"hsqr"`` or ``"havg"``; any other
        string returns 0, as in MeshManager 2.0.
        """
        return {"hmin": self._hmin, "hmax": self._hmax,
                "hsqr": self._hsqr, "havg": self._havg}.get(retstr, 0.0)

    # ------------------------------------------------------------------
    # mesh name and external flags (writable)
    # ------------------------------------------------------------------
    def set_mesh_name(self, name: str) -> None:
        """Set the mesh name."""
        self._name = str(name)

    def get_mesh_name(self) -> str:
        """Mesh name."""
        return self._name

    def set_fV(self, iV: int, value: int) -> None:
        """Set the external flag of vertex ``iV``."""
        self._fV[iV] = value

    def set_fF(self, iF: int, value: int) -> None:
        """Set the external flag of face ``iF``."""
        self._fF[iF] = value

    def set_fR(self, iR: int, value: int) -> None:
        """Set the external flag of region ``iR``."""
        self._fR[iR] = value

    def get_fV(self, iV: int) -> int:
        """External flag of vertex ``iV``."""
        return int(self._fV[iV])

    def get_fF(self, iF: int) -> int:
        """External flag of face ``iF``."""
        return int(self._fF[iF])

    def get_fR(self, iR: int) -> int:
        """External flag of region ``iR``."""
        return int(self._fR[iR])

    def reset_internal_flags(self, flag_R: int = UNSET, flag_F: int = UNSET,
                             flag_V: int = UNSET) -> None:
        """Set all the external flags to the given values."""
        self._fR[:] = flag_R
        self._fF[:] = flag_F
        self._fV[:] = flag_V

    def set_position_flags(self) -> None:
        """Set every flag to ``flag_BOUNDARY`` or ``flag_INTERNAL``.

        The value depends on the position of the item; a region is a
        boundary region if one of its faces is on the boundary.
        """
        self._fV[:] = np.where(self._is_bnd_vrtx, flag_BOUNDARY,
                               flag_INTERNAL)
        self._fF[:] = np.where(self._is_bnd_face, flag_BOUNDARY,
                               flag_INTERNAL)
        self._fR[:] = np.where(self._is_bnd_regn, flag_BOUNDARY,
                               flag_INTERNAL)

    # ------------------------------------------------------------------
    # whole datasets, for vectorized use
    # ------------------------------------------------------------------
    @property
    def coords(self) -> FloatArray:
        """Vertex coordinates, shape (n_vertex, 2), read-only."""
        return self._coords

    @property
    def face_vrtx_array(self) -> IntArray:
        """Face-vertex pairs, shape (n_face, 2), read-only."""
        return self._face_vrtx

    @property
    def face_regn_array(self) -> IntArray:
        """Face-region pairs, shape (n_face, 2), read-only."""
        return self._face_regn

    @property
    def regn_face_csr(self) -> CSR:
        """Region-face relation."""
        return self._regn_face

    @property
    def regn_vrtx_csr(self) -> CSR:
        """Region-vertex relation (synchronized with region-face)."""
        return self._regn_vrtx

    @property
    def vrtx_face_csr(self) -> CSR:
        """Vertex-face relation."""
        return self._vrtx_face

    @property
    def vrtx_regn_csr(self) -> CSR:
        """Vertex-region relation."""
        return self._vrtx_regn

    @property
    def bnd_regn_list(self) -> IntArray:
        """Sorted list of boundary regions, read-only."""
        return self._bnd_regn

    @property
    def bnd_face_list(self) -> IntArray:
        """Sorted list of boundary faces, read-only."""
        return self._bnd_face

    @property
    def bnd_vrtx_list(self) -> IntArray:
        """Sorted list of boundary vertices, read-only."""
        return self._bnd_vrtx

    @property
    def regn_area_array(self) -> FloatArray:
        """Region areas, read-only."""
        return self._regn_area

    @property
    def regn_coords_array(self) -> FloatArray:
        """Region centroids, shape (n_region, 2), read-only."""
        return self._regn_coords

    @property
    def regn_vavg_array(self) -> FloatArray:
        """Region vertex averages, shape (n_region, 2), read-only."""
        return self._regn_vavg

    @property
    def regn_diam_array(self) -> FloatArray:
        """Region diameters, read-only."""
        return self._regn_diam

    @property
    def face_length_array(self) -> FloatArray:
        """Face lengths, read-only."""
        return self._face_length

    @property
    def face_mid_array(self) -> FloatArray:
        """Face midpoints, shape (n_face, 2), read-only."""
        return self._face_mid

    @property
    def face_tng_array(self) -> FloatArray:
        """Face unit tangents, shape (n_face, 2), read-only."""
        return self._face_tng

    @property
    def face_nor_array(self) -> FloatArray:
        """Face unit normals, shape (n_face, 2), read-only."""
        return self._face_nor

    @property
    def fV(self) -> IntArray:
        """External flags of the vertices (writable view)."""
        return self._fV

    @property
    def fF(self) -> IntArray:
        """External flags of the faces (writable view)."""
        return self._fF

    @property
    def fR(self) -> IntArray:
        """External flags of the regions (writable view)."""
        return self._fR

    def __repr__(self) -> str:
        return (f"Mesh2D(name={self._name!r}, n_vertex={self.n_vertex()}, "
                f"n_face={self.n_face()}, n_region={self.n_region()})")


__all__ = ["Mesh2D"]
