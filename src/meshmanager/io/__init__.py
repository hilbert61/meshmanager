"""Readers and writers of mesh files.

One submodule per file format. Currently available:

- :mod:`meshmanager.io.durham`: the ``.mesh`` format established in
  Durham in 2014.
"""

from .durham import parse_mesh_durham, read_mesh_durham, write_mesh_durham

__all__ = ["parse_mesh_durham", "read_mesh_durham", "write_mesh_durham"]
