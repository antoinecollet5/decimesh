========
decimesh
========

|License| |Python| |PyPI| |Build Status| |Documentation Status| |codecov| |Ruff| |ty|

🚀 **Fast Rust-based decimation of triangle meshes with a guaranteed error bound** — planar regions simplified exactly at millions of triangles per second, the rest within your tolerance; watertight and manifold meshes stay watertight and manifold.

``decimesh`` finds every connected group of coplanar triangles of a mesh (for
example the vertical walls of a geological envelope cropped by an xy polygon) and
re-triangulates it from its outline with as few triangles as possible. Vertices shared
with non-planar geometry are kept bit-identical; vertices inside the planes, and on the
straight creases between two planes, are removed.

It can then **decimate the rest of the mesh** (the terrain) within a tolerance that is
guaranteed both ways: every input vertex is within ``max_error`` of the output surface,
and the output surface is within ``max_error`` of the input.

**The complete and up to date documentation can be found here**: https://decimesh.readthedocs.io.

===============
📦 Installation
===============

Pre-built wheels are available for Linux (x86_64, aarch64; glibc and musl), macOS
(Intel and Apple Silicon) and Windows (x64, ARM64), for CPython 3.10 to 3.15, including
free-threaded builds:

.. code-block:: bash

    pip install decimesh                  # NumPy only
    pip install "decimesh[visualization]" # + PyVista

Installing from source requires a `Rust toolchain <https://rustup.rs>`_.

==============
🧭 Quick start
==============

.. code-block:: python

    import pyvista as pv

    from decimesh import (
        decimate,
        decimate_arrays,
        edge_report,
        simplify_planar,
        simplify_planar_arrays,
    )

    mesh = pv.read("envelope.vtp").triangulate()
    out, stats = simplify_planar(mesh, vertical_only=True, return_stats=True)
    print(stats["faces_in"], "->", stats["faces_out"])
    print(edge_report(out.faces.reshape(-1, 4)[:, 1:])["is_closed_manifold"])

    # Planes, then the rest of the mesh, within 5 cm (in the units of the coordinates).
    out, stats = decimate(mesh, max_error=0.05, return_stats=True)

    # NumPy arrays in, NumPy arrays out (no PyVista needed).
    points, faces, vertex_ids, face_ids, stats = simplify_planar_arrays(pts, tris)
    points, faces, vertex_ids, face_ids, stats = decimate_arrays(pts, tris, max_error=0.05)

Point, cell and field data are carried over by ``simplify_planar``; with the array API,
``vertex_ids`` and ``face_ids`` map the output back to the input.

====================
🧩 How it works
====================

1. **Planar patches**: coplanar, edge-connected triangles are grouped by region growing
   (``angle_tol``, ``dist_tol``), seeded from the largest triangles.
2. **Vertices**: a vertex is *interior* (all its triangles in one patch: removed),
   *crease* (on the line shared by exactly two patches, e.g. wall/wall or wall/bottom)
   or *fixed* (anything else: kept).
3. **Creases** are straightened once, globally, with Douglas–Peucker (``crease_tol``),
   so both patches of a crease always drop the same vertices.
4. **Re-triangulation**, in parallel: each patch outline (holes included) is
   triangulated with a constrained Delaunay triangulation in the patch plane.
5. **Validation**: no inserted point, area preserved, no duplicated or non-manifold
   edge. A patch that fails is redone without its crease removals, then left unchanged.
6. **Decimation** (``decimate``): half-edge collapses, cheapest first by quadric error,
   in parallel rounds of non-interfering collapses (as in meshoptimizer's passes). The
   candidates are ranked with cheap tests only; the exact error certification runs on
   the collapses actually selected. Each collapse must keep the mesh
   manifold, flip no triangle, create no sliver, and keep the error within
   ``max_error`` both ways (exact for the input vertices; for the output surface, by
   projecting the input triangles on each new triangle).

Meshes with non-manifold or inconsistently oriented edges are accepted: those edges are
never touched. Check a result with ``edge_report``.

===============
⚡ Performance
===============

Everything runs in Rust, uses all the available cores and releases the GIL. On a
2-core machine, for synthetic terrain envelopes (terrain about 20 units high):

==============================================  ===========  ==============  ========  ==============
Operation                                       Triangles    Triangles out   Time      Peak memory
                                                in                                     above input
==============================================  ===========  ==============  ========  ==============
``simplify_planar_arrays``                      1.3 M        240,000         0.35 s
``decimate_arrays(max_error=0.01)``             1.3 M        33,934          5.0 s
``decimate_arrays(max_error=0.05)``             1.3 M        6,960           3.4 s
``decimate_arrays(max_error=0.2)``              1.3 M        1,890           3.0 s
``simplify_planar_arrays``                      8.2 M        1,516,722       2.6 s     224 MiB
``decimate_arrays(max_error=0.05)``             8.2 M        7,778           21 s      245 MiB
==============================================  ===========  ==============  ========  ==============

About 30 bytes per input triangle on top of the input arrays, for both. Both error
bounds were checked independently with VTK. Reproduce with ``uv run python benchmark.py`` and
``uv run python benchmark.py --max-error 0.05``.

==============
🛠️ Development
==============

.. code-block:: bash

    uv sync                               # builds the extension, installs dev tools
    uv run pytest && cargo test           # Python and Rust tests
    uv run ruff check . && uv run ruff format --check . && uv run ty check

See `CONTRIBUTING.md <https://github.com/antoinecollet5/decimesh/blob/master/CONTRIBUTING.md>`_
for the release process.

=================
🤖 AI assistance
=================

Parts of this project were developed with the help of
`Claude <https://www.anthropic.com/claude>`_, Anthropic's AI assistant, under the
direction of the maintainer: notably the planar patch detection and re-triangulation in
Rust, tests, packaging, and the CI and release workflows.

===========
🔑 License
===========

This project is released under the **BSD 3-Clause License**.

Copyright (c) 2026, Antoine COLLET. All rights reserved.

For more details, see the `LICENSE <https://github.com/antoinecollet5/decimesh/blob/master/LICENSE>`_ file.

==============
⚠️ Disclaimer
==============

This software is provided "as is", without warranty of any kind, express or implied.
In no event shall the authors be liable for any damages arising from use of this software.

By using this software, you agree to accept full responsibility for any consequences.

============
📧 Contact
============

For questions, suggestions, or contributions:

- Email: `antoine.collet5@gmail.com <mailto:antoine.collet5@gmail.com>`_
- GitHub: `decimesh <https://github.com/antoinecollet5/decimesh>`_

Contributions are welcome!

=============
📚 References
=============

- `PyO3 Documentation <https://pyo3.rs>`_
- `Maturin <https://github.com/PyO3/maturin>`_
- `rayon - data parallelism <https://github.com/rayon-rs/rayon>`_
- `spade - constrained Delaunay triangulation <https://github.com/Stoeoef/spade>`_
- `PyVista <https://docs.pyvista.org>`_

.. |License| image:: https://img.shields.io/badge/License-BSD_3--Clause-blue.svg
    :target: https://github.com/antoinecollet5/decimesh/blob/master/LICENSE
    :alt: License

.. |Python| image:: https://img.shields.io/pypi/pyversions/decimesh.svg
    :target: https://pypi.org/project/decimesh/
    :alt: Python

.. |PyPI| image:: https://img.shields.io/pypi/v/decimesh.svg
    :target: https://pypi.org/project/decimesh/
    :alt: PyPI

.. |Build Status| image:: https://github.com/antoinecollet5/decimesh/actions/workflows/main.yml/badge.svg
    :target: https://github.com/antoinecollet5/decimesh/actions/workflows/main.yml
    :alt: Build Status

.. |Documentation Status| image:: https://readthedocs.org/projects/decimesh/badge/?version=latest
    :target: https://decimesh.readthedocs.io/en/latest/?badge=latest
    :alt: Documentation Status

.. |codecov| image:: https://codecov.io/gh/antoinecollet5/decimesh/graph/badge.svg
    :target: https://codecov.io/gh/antoinecollet5/decimesh
    :alt: Code Coverage

.. |Ruff| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
    :target: https://github.com/astral-sh/ruff
    :alt: Ruff

.. |ty| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json
    :target: https://github.com/astral-sh/ty
    :alt: Checked with ty
