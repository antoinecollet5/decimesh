"""Tests of the PyVista wrapper (skipped when PyVista is not installed)."""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from decimesh import edge_report, simplify_planar  # noqa: E402

from .pyvista_meshes import cropped_envelope  # noqa: E402


def triangles(mesh):
    return mesh.faces.reshape(-1, 4)[:, 1:]


@pytest.fixture(scope="module")
def envelope():
    return cropped_envelope(n=60, nz=15, n_sides=7)


def test_input_is_closed(envelope):
    assert edge_report(triangles(envelope))["is_closed_manifold"]


@pytest.mark.parametrize("options", [{}, {"vertical_only": True}, {"simplify_creases": False}])
def test_cropped_envelope_stays_closed(envelope, options):
    out, stats = simplify_planar(envelope, return_stats=True, **options)
    assert edge_report(triangles(out))["is_closed_manifold"]
    assert out.is_manifold
    assert stats["patches_failed"] == 0
    assert stats["faces_out"] < 0.6 * stats["faces_in"]
    assert out.volume == pytest.approx(envelope.volume, rel=1e-9)
    dist = pv.PolyData(envelope.points).compute_implicit_distance(out)["implicit_distance"]
    assert np.abs(dist).max() <= 1.01 * stats["dist_tol_used"]


def test_data_transfer(envelope):
    mesh = envelope.copy()
    mesh.point_data["z"] = mesh.points[:, 2]
    mesh.cell_data["cell_id"] = np.arange(mesh.n_cells)
    mesh.field_data["note"] = ["kept"]
    out = simplify_planar(mesh)
    np.testing.assert_allclose(out.point_data["z"], out.points[:, 2])
    assert out.cell_data["cell_id"].max() < mesh.n_cells
    assert list(out.field_data["note"]) == ["kept"]
    assert simplify_planar(mesh, transfer_data=False).point_data.keys() == []


def test_dtype_is_kept():
    box = pv.Cube().triangulate().subdivide(3, "linear").clean()
    box.points = box.points.astype(np.float32)
    out = simplify_planar(box)
    assert out.points.dtype == np.float32
    assert out.n_cells == 12


def test_rejects_non_triangles():
    with pytest.raises(ValueError, match="only triangles"):
        simplify_planar(pv.Plane())
    with pytest.raises(ValueError, match="polygon faces"):
        simplify_planar(pv.Line())


def test_decimate_envelope(envelope):
    from decimesh import decimate

    mesh = envelope.copy()
    mesh.cell_data["cell_id"] = np.arange(mesh.n_cells)
    out, stats = decimate(mesh, 0.1, return_stats=True)
    assert edge_report(triangles(out))["is_closed_manifold"]
    assert out.n_cells < stats["faces_after_planar"]
    bound = 0.1 + stats["planar"]["dist_tol_used"] + 1e-9
    d_in = pv.PolyData(envelope.points).compute_implicit_distance(out)["implicit_distance"]
    samples = out.subdivide(3, "linear")
    d_out = samples.compute_implicit_distance(envelope)["implicit_distance"]
    assert np.abs(d_in).max() <= bound
    assert np.abs(d_out).max() <= bound
    assert out.cell_data["cell_id"].max() < mesh.n_cells
