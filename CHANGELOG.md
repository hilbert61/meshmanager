# Changelog

All notable changes to `meshmanager` are recorded here. Versions follow
semantic versioning.

## [0.0.2] - 2026-11-29

### Added
- `Mesh2D`: two-dimensional mesh of polygons with region-vertex,
  region-face, face-vertex and face-region relations, their transposes
  (vertex-face, vertex-region), boundary lists and flags. Face
  convention: region 0 on the left of the face direction, region 1 on
  the right or `UNSET` on the boundary.
- `build_mesh2d` (faces numbered by the builder) and
  `build_mesh2d_full` (complete description, as in a `.mesh` file,
  adopted after a consistency check); `MeshError`.
- `CSR`: read-only offset-plus-index storage of variable-length
  relations, with transposition.
- `check_mesh2d`, `assert_valid`, `euler_characteristic`.
- Tests on hand-built meshes: one square, two triangles, an L-shaped
  cell, a hanging node, a 2 x 2 grid given in the layout of a `.mesh`
  file.
- Documentation: narrative and reference pages for the 2D mesh.

## [0.0.1] - 2026-11-29

### Added
- Package skeleton: `src/` layout, BSD-3-Clause licence, README.
- Configuration of ruff (PEP 8, line length 79, NumPy docstrings) and
  pytest; a trivial import test.
- GitHub Actions workflow: style check and tests on Python 3.11, 3.12
  and 3.13; documentation build.
- Sphinx skeleton with a narrative part and a reference part.
