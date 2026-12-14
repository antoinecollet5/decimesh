"""Tests of the error-bounded decimation (NumPy only)."""

import numpy as np
import pytest

from decimesh import decimate_arrays, edge_report, simplify_planar_arrays

from .meshes import distance_to_plane_patches, grid_box, signed_volume, terrain_block


def dense_samples(points, faces, n=4):
    """Barycentric grid of (n + 1)(n + 2) / 2 points on every triangle."""
    w = np.array([(i / n, j / n, 1 - (i + j) / n) for i in range(n + 1) for j in range(n + 1 - i)])
    return np.einsum("sk,tkd->tsd", w, points[np.asarray(faces)]).reshape(-1, 3)


@pytest.fixture(scope="module")
def block():
    return terrain_block(20, 16, 6)


@pytest.mark.parametrize("tol", [0.0, 0.2, 1.0, 3.0])
def test_error_bound_both_ways(block, tol):
    pts, faces = block
    p, f, vid, fid, st = decimate_arrays(pts, faces, tol)
    assert edge_report(f)["is_closed_manifold"]
    bound = tol + st["planar"]["dist_tol_used"] + 1e-9
    # every input vertex is within tol of the output ...
    assert distance_to_plane_patches(pts, p, f) <= bound
    # ... and the output surface is within tol of the input
    assert distance_to_plane_patches(dense_samples(p, f), pts, faces) <= bound
    # kept vertices are input vertices, unchanged
    np.testing.assert_array_equal(p, pts[vid])
    assert len(fid) == len(f)
    assert (fid < len(faces)).all()


def test_reduces_more_than_planar(block):
    pts, faces = block
    planar = simplify_planar_arrays(pts, faces)[4]["faces_out"]
    st = decimate_arrays(pts, faces, 3.0)[4]
    assert st["faces_after_planar"] == planar
    assert st["faces_out"] < planar / 3
    assert st["collapses"] > 0
    assert st["planar"]["faces_out"] == planar


def test_volume_is_preserved(block):
    pts, faces = block
    p, f, *_ = decimate_arrays(pts, faces, 0.5)
    v0, v1 = signed_volume(pts, faces), signed_volume(p, f)
    area = 2 * (200 * 160) + 2 * (200 + 160) * 40  # rough bound of the surface area
    assert abs(v1 - v0) <= 0.5 * area


def test_without_planar_pass():
    pts, faces = grid_box(10)
    _p, f, *_, st = decimate_arrays(pts, faces, 1e-9, planar_first=False)
    assert st["planar"] is None
    assert len(f) == 12
    assert edge_report(f)["is_closed_manifold"]


def test_target_faces(block):
    pts, faces = block
    _p, f, *_, _st = decimate_arrays(pts, faces, 100.0, target_faces=300)
    assert 300 <= len(f) < 320
    assert edge_report(f)["is_closed_manifold"]


def test_quality_guard(block):
    pts, faces = block
    p, f, *_ = decimate_arrays(pts, faces, 1.0, vertical_only=True, min_quality=0.2)
    tri = p[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(n, axis=1)
    edges2 = (np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2) ** 2).sum(axis=1)
    quality = 2 * np.sqrt(3) * area2 / edges2
    walls = np.abs(n[:, 2]) / area2 < 0.02  # fans of the planar pass are not touched
    assert quality[~walls].min() >= 0.2 - 1e-9


def test_open_border_is_kept():
    n = 20
    x, y = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
    pts = np.c_[x.ravel(), y.ravel(), 0.05 * np.sin(3 * x.ravel()) * np.cos(2 * y.ravel())]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v0 = (i * (n + 1) + j).ravel()
    faces = np.r_[np.c_[v0, v0 + n + 1, v0 + n + 2], np.c_[v0, v0 + n + 2, v0 + 1]]
    _p, f, vid, *_, st = decimate_arrays(pts, faces, 0.01, planar_first=False)
    border = np.flatnonzero((x.ravel() % 1 == 0) | (y.ravel() % 1 == 0))
    assert np.isin(border, vid).all()
    assert st["fixed_vertices"] == len(border)
    rep = edge_report(f)
    assert rep["n_boundary_edges"] == 4 * n
    assert rep["n_non_manifold_edges"] == rep["n_inconsistent_edges"] == 0


def test_threads_give_the_same_result(block):
    pts, faces = block
    a = decimate_arrays(pts, faces, 1.0, n_threads=1)
    b = decimate_arrays(pts, faces, 1.0, n_threads=2)
    np.testing.assert_array_equal(a[1], b[1])


def test_errors():
    pts, faces = grid_box(2)
    with pytest.raises(ValueError, match="max_error"):
        decimate_arrays(pts, faces, -1.0)
    with pytest.raises(ValueError, match="out of range"):
        decimate_arrays(pts, faces + 1000, 0.1)
