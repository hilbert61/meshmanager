"""Polygonal and polyhedral mesh management in Python.

The package is in early development; see the README for its status.
"""

from .build2d import (
    MeshError,
    build_mesh2d,
    build_mesh2d_from_faces,
    build_mesh2d_full,
)
from .check import assert_valid, check_mesh2d, euler_characteristic
from .constants import UNSET, flag_BOUNDARY, flag_INTERNAL
from .csr import CSR
from .mesh2d import Mesh2D

__version__ = "0.0.11"

__all__ = [
    "CSR",
    "UNSET",
    "Mesh2D",
    "MeshError",
    "__version__",
    "assert_valid",
    "build_mesh2d",
    "build_mesh2d_from_faces",
    "build_mesh2d_full",
    "check_mesh2d",
    "euler_characteristic",
    "flag_BOUNDARY",
    "flag_INTERNAL",
]
