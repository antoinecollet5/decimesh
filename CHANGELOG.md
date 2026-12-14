# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).


## [0.1.0] - Unreleased

First public release.

### Added
- Parallel, GIL-free simplification of the planar regions of triangle meshes
  (`simplify_planar_arrays`): planar patch detection by region growing, removal of the
  interior vertices, straightening of the creases shared by two planar patches, and
  constrained Delaunay re-triangulation of each patch outline (holes included).
- Validation of every patch (area, no inserted point, no duplicated or non-manifold
  edge), with automatic fallback, so that watertight and manifold meshes stay so.
- `simplify_planar` for `pyvista.PolyData`, with point, cell and field data transfer.
- `edge_report` to count boundary, non-manifold and inconsistently oriented edges.
- `decimate_arrays` / `decimate`: error-bounded decimation of the whole mesh after the
  planar pass (half-edge collapses by quadric error, parallel rounds). The error is
  bounded both ways (input vertices to output surface, and output surface to input
  surface); manifold and closed meshes stay so; no flipped triangles and no new slivers;
  kept vertices are not moved. Options: `max_error`, `target_faces`,
  `max_normal_change`, `min_quality`, `planar_first`.
### Fixed
- Planar patches are fitted to the whole patch, not to the plane of their first
  triangle: noisy planes are no longer split into several patches.

### Packaging
- Wheels for Linux, macOS and Windows (x86_64 and ARM64), CPython 3.10 to 3.15,
  including free-threaded builds.
