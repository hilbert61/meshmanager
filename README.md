# meshmanager

Polygonal and polyhedral mesh management in Python.

`meshmanager` builds, stores and queries polygonal (2D) and
polyhedral (3D) meshes: connectivity between regions, faces,
edges and vertices, geometric quantities, readers and writers,
mesh generators, dualization, refinement and quality
assessment. It is independent
of any discretization method and can be used on its own.

It is the mesh layer of [`vemkit`](https://github.com/hilbert61/vemkit),
the companion code of the book *The Virtual Element Method*
by G. Manzini (in preparation).

**Status:** early development (version 0.0.14). The two-dimensional
mesh data structure, its builders, its geometry, the `.mesh`, General
(`.node`/`.ele`) and FVCA5 `typ1` file formats, the built-in mesh
generators of MeshManager 2.0, Voronoi meshes, dual meshes,
refinement, a mesh quality indicator, plotting (optional,
matplotlib) and VTK output are in place. The development plan proceeds one step at a time.

## Installation

Python 3.11 or later is required.

```bash
git clone https://github.com/hilbert61/meshmanager.git
cd meshmanager
pip install -e ".[dev]"
```

## Running the checks

```bash
ruff check .
pytest
```

## Documentation

The documentation, in the `docs/` folder, has two parts: a narrative
part, in prose, and a reference part for users and developers. Build it
with

```bash
pip install -e ".[docs]"
sphinx-build -W -b html docs docs/_build/html
```

## Licence

BSD 3-Clause. See [LICENSE](LICENSE).
