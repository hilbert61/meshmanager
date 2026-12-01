"""Readers and writers of mesh files.

One submodule per file format. Currently available:

- :mod:`meshmanager.io.durham`: the ``.mesh`` format established in
  Durham in 2014.
- :mod:`meshmanager.io.general`: the General format (``.node`` and
  ``.ele`` files), a generalization of the TRIANGLE output.
- :mod:`meshmanager.io.typ1`: the ``typ1`` format of the FVCA5
  benchmark (triangles and quadrangles).
"""

from .durham import parse_mesh_durham, read_mesh_durham, write_mesh_durham
from .general import read_mesh_general, write_mesh_general
from .typ1 import parse_mesh_typ1, read_mesh_typ1, write_mesh_typ1

__all__ = [
    "parse_mesh_durham",
    "parse_mesh_typ1",
    "read_mesh_durham",
    "read_mesh_general",
    "read_mesh_typ1",
    "write_mesh_durham",
    "write_mesh_general",
    "write_mesh_typ1",
]
