# Changelog

All notable changes to `meshmanager` are recorded here. Versions follow
semantic versioning.

## [0.0.16] - 2026-12-10

Layered meshes (Step 17a), used in Section 23.7 of the book.

### Added
- `meshmanager.generators.layer_interfaces`: the interfaces
  `0 = y_0 < y_1 < ... < y_L = 1` of `L` horizontal layers, equally
  spaced or given.
- `meshmanager.generators.layered_quad_mesh`: quadrilateral grid whose
  interfaces are grid lines; random node displacement up to a fraction
  `perturb < 1/2` of the local grid size, with interface and side
  nodes moving only along their line; region flag = layer index.
- `meshmanager.generators.layered_voronoi_mesh`: an independent
  Voronoi mesh of each layer (mirror construction on the strip,
  optional Lloyd iterations per layer), glued along the interfaces by
  inserting into each cell the interface vertices of the other layer
  (hanging nodes on straight sides); region flag = layer index.

## [0.0.15] - 2026-12-07

Distorted mesh families (Step 2g), used in Section 7.1 of the book.

### Added
- `meshmanager.generators.small_edge_mesh`: squares with one extra
  vertex on every grid edge at fraction `eps` of its length (all
  edges, or only horizontal or only vertical ones); short edges of
  length `eps*h` with cells of unchanged shape.
- `meshmanager.generators.collapsing_quad_mesh`: trapezoids whose
  short parallel side has length `t*h`, collapsing towards triangles
  as `t -> 0`; `t = 1` gives the uniform square mesh.

## [0.0.14] - 2026-12-07

Mesh quality indicator.

### Added
- `meshmanager.quality`: `mesh_quality` returns a `MeshQuality`
  record with the scores `rho1` (kernel area ratio), `rho2` (size),
  `rho3` (number of edges), `rho4` (edge ratio on straight sides) and
  the element indicator `rho` of every region, together with the
  mesh mean, the minimum and the index of the worst region. The
  indicator is that of Sorgente, Biasotti, Manzini and Spagnuolo,
  equation (30) of the CGF 2023 survey.
- `polygon_quality`, `kernel_polygon` and `straight_sides` for single
  polygons; one relative tolerance (default 1e-10) controls both the
  kernel clipping and the collinearity test.

## [0.0.13] - 2026-12-01

Plotting and VTK output.

### Added
- `meshmanager.plot` (optional, needs matplotlib): `plot_mesh` with
  numbers, offset, bullets, boundary, bounding box and centre/median
  dual overlays; `plot_cell_data`; `plot_vertex_data`.
- `meshmanager.vtk`: `write_vtk` (legacy ASCII) and `write_vtu` (XML,
  ASCII or base64), with cell and point data and optional flags.
- CI installs matplotlib; `meshio` added to the `dev` extras for the
  read-back tests.

## [0.0.12] - 2026-12-01

Mesh refinement.

### Added
- `meshmanager.refine`: `split_triangles`, `refine_by_quads`,
  `refine_by_triangles` and `refine_polygonal`, each returning the
  parent region of every new region.

### Changed (with respect to MeshManager 2.0)
- `refine_polygonal` keeps the refinement levels in explicit arrays
  instead of the user flags, and checks their consistency.
- Marked regions must be star-shaped with respect to their centroid.

## [0.0.11] - 2026-12-01

Dual meshes.

### Added
- `meshmanager.dual.dual_mesh` with the variants `plain`,
  `boundary_quads` and `no_boundary_hanging`, and cell centres at the
  centroids or, for triangulations, at the circumcentres.
- `meshmanager.dual.clean_up_boundary_nodes`.

## [0.0.10] - 2026-12-01

Voronoi meshes.

### Added
- `voronoi_mesh`: Voronoi meshes of the unit square from random or
  given seeds (SciPy, seeds reflected across the four sides), with
  optional Lloyd iterations.
- `centroidal_energy`.

## [0.0.9] - 2026-12-01

Mesh generators, second part.

### Added
- `lshape_cells_mesh` (3xx), `rotated_tria_mesh` (5xx),
  `double_quad_mesh` (6xx), `nonconvex_octo_mesh` and
  `nonconvex_nonrandom_octo_mesh` (8xx), `hole_quad_mesh` (with a new
  fixed-size hole option), `two_skewed_quads_mesh`.
- Composite domains: `lshaped_domain_mesh`, `four_quads_domain_mesh`.
- `map_points`: point-wise coordinate maps.
- `builtin_mesh` now covers the flags 30c, 5xx, 60c and 8vo.

### Fixed (with respect to MeshManager 2.0)
- `two_skewed_quads_mesh` lists its cells counterclockwise and works
  for `nx != ny`.

## [0.0.8] - 2026-12-01

Mesh generators, first part (port of `mesh2D_builtin.hh`).

### Added
- Package `meshmanager.generators`: coordinate maps 0-6 and 8
  (`map_grid`), `quad_mesh`, `mquad_mesh`, `bilinear_quad_mesh`,
  `tria_mesh` (three topologies), `regular_polygon_mesh`, and the
  dispatcher `builtin_mesh` driven by the MeshManager 2.0 mesh flags.
- Vertex numbering, region order and mesh names as in the C++ code.

### Notes
- Maps 7 and 9 are not ported; map 3 uses the affine form everywhere;
  the random map uses a seeded NumPy generator.

## [0.0.7] - 2026-12-01

Reader and writer of the FVCA5 `typ1` format.

### Added
- Module `meshmanager.io.typ1`: `read_mesh_typ1`, `parse_mesh_typ1`,
  `write_mesh_typ1` (triangles and quadrangles only).
- The edge sections are checked against the mesh built from the cells.
- Reference mesh `mesh1_1` in the `typ1` and General formats in
  `tests/data`.

## [0.0.6] - 2026-12-01

Reader and writer of the General format (`.node` / `.ele`).

### Added
- Module `meshmanager.io.general`: `read_mesh_general` (offset from
  the first vertex id unless given) and `write_mesh_general` (fixed or
  free size, markers only if some flag is set).
- Vertex and region markers are read into and written from the flags
  `fV` and `fR`.
- Reference mesh `mesh1_0` (`.node`, `.ele`) in `tests/data`.

### Notes
- An id is required on every line, also without markers (the C++
  reader omits it in two cases).

## [0.0.5] - 2026-12-01

Reader and writer of the Durham `.mesh` format.

### Added
- Package `meshmanager.io` with module `durham`: `read_mesh_durham`
  (modes `auto`, `regions`, `faces`, `full`), `parse_mesh_durham`,
  `write_mesh_durham` (offset, precision, header); `.gz` files.
- Error messages with file name and line number.
- Reference meshes `quads-remapped-5x5.mesh` and
  `quads-remapped-80x80.mesh.gz` in `tests/data`.

### Notes
- An edge with no cell on its left is rejected; a missing `OFFSET`
  means 0.

## [0.0.4] - 2026-12-01

Geometry, with the definitions of MeshManager 2.0.

### Added
- Module `geometry` (face and region geometry, diameters).
- Face length, midpoint, unit tangent and unit normal `(t_y, -t_x)`:
  `get_face_measure`, `coords_F`, `get_tng`, `get_nor`.
- Region area, centroid, vertex average, diameter and longest face:
  `get_regn_measure`, `coords_R`, `vrtx_avg_R`, `h_regn`,
  `h_regn_face`; exact for nonconvex regions.
- Mesh sizes `h_max`, `h_min`, `h_sqr`, `h_avg`, `eval_mesh_size`.
- Bounding box accessors and `change_bbox`, which returns a new mesh.
- Read-only array properties for all geometric quantities.
- Builders reject faces of zero length.

## [0.0.3] - 2026-12-01

Alignment with MeshManager 2.0 (class `mesh_2Dv` and `mesh2Dv_builder`).

### Changed
- `UNSET` is now -9999999; `flag_INTERNAL = 0` and `flag_BOUNDARY = -1`
  added.
- `build_mesh2d` numbers the faces in lexicographic order of their
  sorted vertex pairs; on interior faces the left region is the one of
  smaller index.
- Region-vertex lists are derived from the region-face lists and the
  face orientation.
- Accessor names follow `mesh_2Dv`: `is_boundary_*`, `is_internal_*`,
  `n_bvertex`, `n_bface`, `n_bregion`, `get_bnd_*(i)`; `get_face_regn`
  returns one or two regions.

### Added
- `build_mesh2d_from_faces` (region-face lists by chaining, starting
  from the face of smallest index; faces with the larger region on the
  left are reversed).
- `get_regn_regn`, `get_face_face`, `get_vrtx_vrtx`, `vrtx_vrtx`,
  `n_vrtx_vrtx`, `n_face_vrtx`, `n_face_regn`, `ok_vrtx_face`,
  `get_local_regn_face`, boundary region list, mesh name.
- External flags `fV`, `fF`, `fR` (writable), with `set_*`, `get_*`,
  `reset_internal_flags` and `set_position_flags`.
- `build_mesh2d_full` rejects interior faces with the larger region on
  the left.
- `check_mesh2d` verifies the synchronization of the lists.
- Tests: synchronized lists on every test mesh, agreement of the three
  builders, reproduction of the face numbering of the `.mesh` layout,
  flags.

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
