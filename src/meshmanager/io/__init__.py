"""Readers and writers of mesh files.

One submodule per file format. Currently available:

- :mod:`meshmanager.io.durham`: the ``.mesh`` format established in
  Durham in 2014.
- :mod:`meshmanager.io.general`: the General format (``.node`` and
  ``.ele`` files), a generalization of the TRIANGLE output.
"""

from .durham import parse_mesh_durham, read_mesh_durham, write_mesh_durham
from .general import read_mesh_general, write_mesh_general

__all__ = [
    "parse_mesh_durham",
    "read_mesh_durham",
    "read_mesh_general",
    "write_mesh_durham",
    "write_mesh_general",
]
