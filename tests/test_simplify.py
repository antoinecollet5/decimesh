"""Tests of the array API (NumPy only)."""

import numpy as np
import pytest

from decimesh import __version__, edge_report, simplify_planar_arrays

from .meshes import distance_to_plane_patches, grid_box, signed_volume, terrain, terrain_block


@pytest.fixture(scope="module")
def block():
    return terrain_block(40, 30, 12)


def test_version():
    assert __version__.count(".") >= 2


def test_generators_are_closed_and_outward(block):
    for pts, faces in (block, grid_box(6)):
        assert edge_report(faces)["is_closed_manifold"]
        assert signed_volume(pts, faces) > 0


def test_box_collapses_to_12_triangles():
    pts, faces = grid_box(20)
    p, f, _vid, _fid, st = simplify_planar_arrays(pts, faces)
    assert (len(p), len(f)) == (8, 12)
    assert edge_report(f)["is_closed_manifold"]
    assert signed_volume(p, f) == pytest.approx(1.0)
    assert st["patches_simplified"] == 6
    assert st["patches_failed"] == 0


def test_box_without_creases_keeps_the_edges():
    pts, faces = grid_box(10)
    p, f, *_ = simplify_planar_arrays(pts, faces, simplify_creases=False)
    assert edge_report(f)["is_closed_manifold"]
    assert len(p) == 8 + 12 * 9  # corners + the vertices of the 12 edges


@pytest.mark.parametrize(
    "options",
    [{}, {"vertical_only": True}, {"simplify_creases": False}, {"n_threads": 1}],
)
def test_terrain_block_stays_closed(block, options):
    pts, faces = block
    p, f, vid, fid, st = simplify_planar_arrays(pts, faces, **options)
    assert edge_report(f)["is_closed_manifold"]
    assert st["patches_failed"] == 0
    assert st["faces_out"] < 0.7 * st["faces_in"]
    assert signed_volume(p, f) == pytest.approx(signed_volume(pts, faces), rel=1e-9)
    # kept vertices are bit-identical and the maps are consistent
    np.testing.assert_array_equal(p, pts[vid])
    assert len(fid) == len(f)
    assert (fid < len(faces)).all()


def test_terrain_vertices_are_kept(block):
    pts, faces = block
    p, _f, vid, *_ = simplify_planar_arrays(pts, faces, vertical_only=True)
    a = np.radians(-25.0)  # undo the rotation of terrain_block
    x = np.cos(a) * pts[:, 0] - np.sin(a) * pts[:, 1]
    y = np.sin(a) * pts[:, 0] + np.cos(a) * pts[:, 1]
    top = np.flatnonzero(np.isclose(pts[:, 2], terrain(x, y), rtol=0, atol=1e-9))
    assert len(top) == 40 * 30
    assert np.isin(top, vid).all()
    # removed: the vertices inside the four walls, and those of the four vertical
    # wall/wall corner edges (straight creases)
    nx, ny, nz = 40, 30, 12
    assert len(p) == len(pts) - 2 * ((nx - 2) + (ny - 2)) * (nz - 2) - 4 * (nz - 2)


def test_geometry_within_tolerance():
    pts, faces = terrain_block(16, 12, 6)
    p, f, *_, st = simplify_planar_arrays(pts, faces)
    assert distance_to_plane_patches(pts, p, f) <= 1.01 * st["dist_tol_used"]


def test_bump_leaves_a_hole_in_the_patch():
    pts, faces = grid_box(8)
    # push a vertex in the middle of the x = 1 side outwards
    i = int(np.argmin(np.linalg.norm(pts - [1.0, 0.5, 0.5], axis=1)))
    pts = pts.copy()
    pts[i, 0] += 0.05
    p, f, vid, *_ = simplify_planar_arrays(pts, faces)
    assert edge_report(f)["is_closed_manifold"]
    assert i in vid
    assert signed_volume(p, f) == pytest.approx(signed_volume(pts, faces), rel=1e-9)


def test_open_mesh_keeps_its_border():
    n = 30
    x, y = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
    pts = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v0 = (i * (n + 1) + j).ravel()
    faces = np.r_[np.c_[v0, v0 + n + 1, v0 + n + 2], np.c_[v0, v0 + n + 2, v0 + 1]]
    p, f, *_ = simplify_planar_arrays(pts, faces)
    assert len(p) == 4 * n  # border only
    assert edge_report(f)["n_boundary_edges"] == 4 * n
    tri = p[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    assert area.sum() == pytest.approx(1.0)


def test_noise_and_tolerance():
    pts, faces = grid_box(12)
    rng = np.random.default_rng(1)
    noisy = pts + rng.uniform(-1e-5, 1e-5, pts.shape)
    strict = simplify_planar_arrays(noisy, faces, dist_tol=1e-9)
    loose = simplify_planar_arrays(noisy, faces, dist_tol=1e-4, crease_tol=1e-4)
    assert len(strict[1]) == len(faces)  # nothing is planar enough: unchanged
    assert len(loose[1]) == 12
    assert edge_report(loose[1])["is_closed_manifold"]


def test_input_types_and_errors():
    pts, faces = grid_box(3)
    p, f, *_ = simplify_planar_arrays(pts.astype(np.float32), faces.astype(np.int32))
    assert p.dtype == np.float64
    assert f.dtype == np.uint32
    with pytest.raises(ValueError, match="out of range"):
        simplify_planar_arrays(pts, faces + 10_000)
    with pytest.raises(ValueError, match="shape"):
        simplify_planar_arrays(pts[:, :2], faces)
    with pytest.raises(ValueError, match="shape"):
        simplify_planar_arrays(pts, faces[:, :2])
    p, f, *_ = simplify_planar_arrays(np.empty((0, 3)), np.empty((0, 3), int))
    assert len(p) == len(f) == 0


def test_edge_report():
    rep = edge_report([[0, 1, 2], [0, 2, 1], [0, 1, 3]])
    assert rep["n_non_manifold_edges"] == 1
    assert rep["n_inconsistent_edges"] == 1
    assert not rep["is_closed_manifold"]
