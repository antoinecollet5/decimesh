"""Envelope cropped by a convex xy polygon with VTK (needs PyVista)."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from .meshes import terrain


def cropped_envelope(n: int = 60, nz: int = 12, n_sides: int = 7, seed: int = 0) -> pv.PolyData:
    """Closed, manifold triangle surface. Top = terrain, bottom = flat, sides = vertical planes
    produced by clipping a volume mesh, hence densely and irregularly triangulated."""
    rng = np.random.default_rng(seed)
    grid = pv.ImageData(
        dimensions=(n, n, nz),
        spacing=(200 / (n - 1), 200 / (n - 1), 1 / (nz - 1)),
        origin=(-100, -100, 0),
    ).cast_to_structured_grid()
    p = grid.points.copy()
    t = p[:, 2]
    p[:, 2] = 0.0 + terrain(p[:, 0], p[:, 1]) * t
    grid.points = p
    vol = grid.cast_to_unstructured_grid()
    # convex polygon: random angles on an ellipse
    ang = np.sort(rng.uniform(0, 2 * np.pi, n_sides))
    poly = np.c_[80 * np.cos(ang), 70 * np.sin(ang)]
    for i in range(n_sides):
        a, b = poly[i], poly[(i + 1) % n_sides]
        d = b - a
        nrm = np.array([d[1], -d[0], 0.0])  # outward for CCW polygon
        vol = vol.clip(normal=nrm, origin=(a[0], a[1], 0), invert=True, crinkle=False)
    try:  # pyvista >= 0.49: keep the classic, consistently oriented surface filter
        surf = vol.extract_surface(algorithm=None)
    except TypeError:
        surf = vol.extract_surface()
    surf = surf.triangulate().clean()
    return surf
