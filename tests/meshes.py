"""Synthetic closed meshes built with NumPy only (no PyVista needed)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def terrain(x: FloatArray, y: FloatArray) -> FloatArray:
    """Smooth, non-planar height field."""
    return 40 + 8 * np.sin(x / 37.0) * np.cos(y / 23.0) + 3 * np.sin(x / 7.0 + y / 11.0)


def terrain_block(
    nx: int = 40, ny: int = 30, nz: int = 12, angle_deg: float = 25.0
) -> tuple[FloatArray, IntArray]:
    """Closed terrain envelope: terrain on top, flat bottom, four vertical walls.

    The volume is a structured ``nx * ny * nz`` lattice whose layers follow the terrain,
    so every wall is a dense grid of triangles whose rows are not horizontal. The block
    is rotated by ``angle_deg`` around z, so that the walls are not axis-aligned.
    Faces are oriented outwards.
    """
    xs = np.linspace(-100.0, 100.0, nx)
    ys = np.linspace(-80.0, 80.0, ny)
    ts = np.linspace(0.0, 1.0, nz)
    gx, gy, gt = np.meshgrid(xs, ys, ts, indexing="ij")
    pts = np.c_[gx.ravel(), gy.ravel(), (gt * terrain(gx, gy)).ravel()]
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    pts = pts @ rot.T

    def vid(i: IntArray, j: IntArray, k: IntArray) -> IntArray:
        return (i * ny + j) * nz + k

    faces = []

    def side(axis: int, value: int, outward: int) -> None:
        # the two lattice axes spanning the side, in right-handed order
        u, v = (axis + 1) % 3, (axis + 2) % 3
        n = (nx, ny, nz)
        a_, b_ = np.meshgrid(np.arange(n[u] - 1), np.arange(n[v] - 1), indexing="ij")
        a_, b_ = a_.ravel(), b_.ravel()

        def corner(da: int, db: int) -> IntArray:
            idx: list[IntArray] = [np.empty(0, np.int64)] * 3
            idx[axis] = np.full_like(a_, value)
            idx[u] = a_ + da
            idx[v] = b_ + db
            return vid(idx[0], idx[1], idx[2])

        q0, q1, q2, q3 = corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)
        if outward > 0:
            faces.extend([np.c_[q0, q1, q2], np.c_[q0, q2, q3]])
        else:
            faces.extend([np.c_[q0, q2, q1], np.c_[q0, q3, q2]])

    side(0, 0, -1)
    side(0, nx - 1, +1)
    side(1, 0, -1)
    side(1, ny - 1, +1)
    side(2, 0, -1)
    side(2, nz - 1, +1)
    # keep only the surface vertices (the lattice also has interior ones)
    f = np.concatenate(faces).astype(np.int64)
    used, f = np.unique(f, return_inverse=True)
    return pts[used], f.reshape(-1, 3)


def grid_box(n: int = 10) -> tuple[FloatArray, IntArray]:
    """Unit cube whose six sides are ``n * n`` grids of triangle pairs."""
    pts, faces = terrain_block(n + 1, n + 1, n + 1, angle_deg=0.0)
    # terrain_block layers are proportional to the terrain height: flatten the top
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    xy = (pts[:, :2] - lo[:2]) / (hi[:2] - lo[:2])
    z = pts[:, 2] / terrain(pts[:, 0], pts[:, 1])
    return np.c_[xy, z], faces


def signed_volume(points: FloatArray, faces: npt.ArrayLike) -> float:
    """Volume enclosed by a closed, outward-oriented triangle mesh."""
    tri = points[np.asarray(faces)]
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def distance_to_plane_patches(
    points: FloatArray, out_points: FloatArray, out_faces: npt.ArrayLike
) -> float:
    """Max distance of ``points`` to the triangles ``out_faces`` (brute force, small meshes)."""
    tri = out_points[np.asarray(out_faces)]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    best = np.full(len(points), np.inf)
    for p_chunk, sl in _chunks(points):
        d = _point_triangle_distance(p_chunk[:, None, :], a[None], b[None], c[None])
        best[sl] = d.min(axis=1)
    return float(best.max())


def _chunks(points: FloatArray, size: int = 256):
    for s in range(0, len(points), size):
        yield points[s : s + size], slice(s, s + size)


def _point_triangle_distance(
    p: FloatArray, a: FloatArray, b: FloatArray, c: FloatArray
) -> FloatArray:
    # Distance to the plane when the projection falls inside the triangle, otherwise
    # to the closest edge.
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = np.einsum("...i,...i", n, n)
    ap = p - a
    t = np.einsum("...i,...i", ap, n) / nn
    proj = p - t[..., None] * n
    v0, v1, v2 = ab, ac, proj - a
    d00 = np.einsum("...i,...i", v0, v0)
    d01 = np.einsum("...i,...i", v0, v1)
    d11 = np.einsum("...i,...i", v1, v1)
    d20 = np.einsum("...i,...i", v2, v0)
    d21 = np.einsum("...i,...i", v2, v1)
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    plane = np.abs(t) * np.sqrt(nn)

    def seg(p0: FloatArray, p1: FloatArray) -> FloatArray:
        d = p1 - p0
        s = np.clip(np.einsum("...i,...i", p - p0, d) / np.einsum("...i,...i", d, d), 0, 1)
        return np.linalg.norm(p - (p0 + s[..., None] * d), axis=-1)

    edge = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    return np.where(inside, plane, edge)
