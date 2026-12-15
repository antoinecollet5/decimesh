//! Python bindings of the planar simplification (see `core.rs` for the algorithm).

mod core;
mod decimate;

use crate::core::{simplify, Params, Stats};
use crate::decimate::{decimate, decimate_owned, DecimateParams};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Out<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyDict>,
);

/// Low-level entry point. `points` (N,3) float64 C-contiguous, `faces` (M,3) uint32 C-contiguous.
/// Returns (points, faces, vertex_ids, face_ids, stats). Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (points, faces, angle_tol_deg=0.5, dist_tol=-1.0, crease_tol=-1.0,
                    simplify_creases=true, vertical_only=false, vertical_tol_deg=1.0,
                    min_patch_faces=3, n_threads=0))]
#[allow(clippy::too_many_arguments)]
fn simplify_arrays<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    faces: PyReadonlyArray2<'py, u32>,
    angle_tol_deg: f64,
    dist_tol: f64,
    crease_tol: f64,
    simplify_creases: bool,
    vertical_only: bool,
    vertical_tol_deg: f64,
    min_patch_faces: usize,
    n_threads: usize,
) -> PyResult<Out<'py>> {
    if points.shape()[1] != 3 || faces.shape()[1] != 3 {
        return Err(PyValueError::new_err(
            "points and faces must have shape (N, 3)",
        ));
    }
    let p: &[[f64; 3]] = bytemuck::cast_slice(points.as_slice()?);
    let f: &[[u32; 3]] = bytemuck::cast_slice(faces.as_slice()?);
    let prm = Params {
        angle_tol_deg,
        dist_tol,
        crease_tol,
        simplify_creases,
        vertical_only,
        vertical_tol_deg,
        min_patch_faces,
    };
    let res = py.detach(|| {
        if n_threads > 0 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| e.to_string())?
                .install(|| simplify(p, f, &prm))
        } else {
            simplify(p, f, &prm)
        }
    });
    let out = res.map_err(PyRuntimeError::new_err)?;
    let d = planar_stats(py, &out.stats)?;
    let nv = out.points.len();
    let nf = out.faces.len();
    let pts = PyArray1::from_vec(py, out.points.into_flattened()).reshape([nv, 3])?;
    let fcs = PyArray1::from_vec(py, out.faces.into_flattened()).reshape([nf, 3])?;
    let vid = PyArray1::from_vec(py, out.vertex_ids);
    let fid = PyArray1::from_vec(py, out.face_ids);
    Ok((pts, fcs, vid, fid, d))
}

fn planar_stats<'py>(py: Python<'py>, s: &Stats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("vertices_in", s.vertices_in)?;
    d.set_item("faces_in", s.faces_in)?;
    d.set_item("vertices_out", s.vertices_out)?;
    d.set_item("faces_out", s.faces_out)?;
    d.set_item("planar_patches", s.planar_patches)?;
    d.set_item("patches_simplified", s.patches_simplified)?;
    d.set_item("patches_unchanged", s.patches_unchanged)?;
    d.set_item("patches_failed", s.patches_failed)?;
    d.set_item("interior_vertices_removed", s.interior_vertices_removed)?;
    d.set_item("crease_vertices_removed", s.crease_vertices_removed)?;
    d.set_item("rounds", s.rounds)?;
    d.set_item("dist_tol_used", s.dist_tol_used)?;
    Ok(d)
}

/// Error-bounded decimation, optionally after the planar simplification (same options as
/// `simplify_arrays`, prefixed by `planar`). Returns (points, faces, vertex_ids, face_ids, stats).
#[pyfunction]
#[pyo3(signature = (points, faces, max_error, max_normal_change_deg=60.0, min_quality=0.1,
                    target_faces=0, planar=true, angle_tol_deg=0.5, dist_tol=-1.0,
                    crease_tol=-1.0, simplify_creases=true, vertical_only=false,
                    vertical_tol_deg=1.0, min_patch_faces=3, n_threads=0))]
#[allow(clippy::too_many_arguments)]
fn decimate_arrays<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    faces: PyReadonlyArray2<'py, u32>,
    max_error: f64,
    max_normal_change_deg: f64,
    min_quality: f64,
    target_faces: usize,
    planar: bool,
    angle_tol_deg: f64,
    dist_tol: f64,
    crease_tol: f64,
    simplify_creases: bool,
    vertical_only: bool,
    vertical_tol_deg: f64,
    min_patch_faces: usize,
    n_threads: usize,
) -> PyResult<Out<'py>> {
    if points.shape()[1] != 3 || faces.shape()[1] != 3 {
        return Err(PyValueError::new_err(
            "points and faces must have shape (N, 3)",
        ));
    }
    let p: &[[f64; 3]] = bytemuck::cast_slice(points.as_slice()?);
    let f: &[[u32; 3]] = bytemuck::cast_slice(faces.as_slice()?);
    let pprm = Params {
        angle_tol_deg,
        dist_tol,
        crease_tol,
        simplify_creases,
        vertical_only,
        vertical_tol_deg,
        min_patch_faces,
    };
    let dprm = DecimateParams {
        max_error,
        max_normal_change_deg,
        min_quality,
        target_faces,
        ..Default::default()
    };
    let run = || -> Result<_, String> {
        if !planar {
            return Ok((decimate(p, f, &dprm)?, None));
        }
        let a = simplify(p, f, &pprm)?;
        let planar_stats = a.stats;
        let b = decimate_owned(a.points, a.faces, &dprm)?;
        let vertex_ids = b
            .vertex_ids
            .iter()
            .map(|&i| a.vertex_ids[i as usize])
            .collect();
        let face_ids = b.face_ids.iter().map(|&i| a.face_ids[i as usize]).collect();
        Ok((
            crate::decimate::DecimateOutput {
                vertex_ids,
                face_ids,
                ..b
            },
            Some(planar_stats),
        ))
    };
    let res = py.detach(|| {
        if n_threads > 0 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| e.to_string())?
                .install(run)
        } else {
            run()
        }
    });
    let (out, planar_out) = res.map_err(PyRuntimeError::new_err)?;
    let s = &out.stats;
    let d = PyDict::new(py);
    d.set_item("vertices_in", p.len())?;
    d.set_item("faces_in", f.len())?;
    d.set_item("vertices_out", s.vertices_out)?;
    d.set_item("faces_out", s.faces_out)?;
    d.set_item("vertices_after_planar", s.vertices_in)?;
    d.set_item("faces_after_planar", s.faces_in)?;
    d.set_item("collapses", s.collapses)?;
    d.set_item("rounds", s.rounds)?;
    d.set_item("fixed_vertices", s.fixed_vertices)?;
    d.set_item("max_error", max_error)?;
    match planar_out {
        Some(ps) => d.set_item("planar", planar_stats(py, &ps)?)?,
        None => d.set_item("planar", py.None())?,
    }
    let nv = out.points.len();
    let nf = out.faces.len();
    let pts = PyArray1::from_vec(py, out.points.into_flattened()).reshape([nv, 3])?;
    let fcs = PyArray1::from_vec(py, out.faces.into_flattened()).reshape([nf, 3])?;
    let vid = PyArray1::from_vec(py, out.vertex_ids);
    let fid = PyArray1::from_vec(py, out.face_ids);
    Ok((pts, fcs, vid, fid, d))
}

/// The module holds no global state: it is safe without the GIL (free-threaded Python).
#[pymodule(gil_used = false)]
fn _decimesh(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simplify_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(decimate_arrays, m)?)?;
    Ok(())
}
