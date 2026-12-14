"""
Purpose
=======

**decimesh** decimates triangle meshes within a guaranteed error bound, keeping
watertight and manifold meshes watertight and manifold.

First, the planar regions (such as the vertical walls of an envelope cropped by an xy
polygon) are simplified exactly: every connected group of coplanar triangles is
re-triangulated from its outline with as few triangles as possible, and the vertices
shared with non-planar geometry are kept. Then the rest of the mesh can be decimated
within a tolerance that holds both ways. The work runs in Rust, on all the available
cores and without holding the GIL.

The following functionalities are directly provided on module-level.

Simplification
==============

.. autosummary::
   :toctree: _autosummary

   simplify_planar
   simplify_planar_arrays

Decimation
==========

.. autosummary::
   :toctree: _autosummary

   decimate
   decimate_arrays

Utilities
=========

.. autosummary::
   :toctree: _autosummary

   edge_report

"""

from importlib import metadata as _metadata

from ._core import (
    SimplifyResult,
    decimate,
    decimate_arrays,
    edge_report,
    simplify_planar,
    simplify_planar_arrays,
)

try:
    __version__ = _metadata.version("decimesh")
except _metadata.PackageNotFoundError:  # pragma: no cover - not installed
    __version__ = "0.0.0"
__all__ = [
    "SimplifyResult",
    "__version__",
    "decimate",
    "decimate_arrays",
    "edge_report",
    "simplify_planar",
    "simplify_planar_arrays",
]
