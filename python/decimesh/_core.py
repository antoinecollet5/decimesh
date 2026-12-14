"""Python layer on top of the Rust planar simplification.

Wraps the compiled extension (:mod:`decimesh._decimesh`) with numpy-friendly
helpers and optional PyVista support.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
import numpy.typing as npt

try:
    from . import _decimesh as _rs
except ImportError as exc:  # pragma: no cover - depends on the installation
    import sys

    raise ImportError(
        "The compiled extension of decimesh (decimesh._decimesh) is missing "
        "or was built for another Python version (this is Python "
        f"{sys.version_info.major}.{sys.version_info.minor}). In a development checkout, "
        "rebuild it with `uv sync --reinstall-package decimesh` (or `maturin develop "
        "--release`); otherwise reinstall decimesh with pip."
    ) from exc

if TYPE_CHECKING:
    import pyvista as pv

SimplifyResult = tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint32],
    npt.NDArray[np.uint32],
    npt.NDArray[np.uint32],
    dict[str, Any],
]


def _prepare(
    points: npt.ArrayLike, faces: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint32]]:
    pts = np.ascontiguousarray(points, dtype=np.float64)
    fcs = np.asarray(faces)
    if pts.ndim != 2 or pts.shape[1] != 3:
        msg = f"points must have shape (N, 3), got {pts.shape}"
        raise ValueError(msg)
    if fcs.ndim != 2 or fcs.shape[1] != 3:
        msg = f"faces must have shape (M, 3), got {fcs.shape}"
        raise ValueError(msg)
    if fcs.size and (fcs.min() < 0 or fcs.max() >= len(pts)):
        msg = "face indices out of range"
        raise ValueError(msg)
    return pts, np.ascontiguousarray(fcs, dtype=np.uint32)


def simplify_planar_arrays(
    points: npt.ArrayLike,
    faces: npt.ArrayLike,
    *,
    angle_tol: float = 0.5,
    dist_tol: float | None = None,
    crease_tol: float | None = None,
    simplify_creases: bool = True,
    vertical_only: bool = False,
    vertical_tol: float = 1.0,
    min_patch_faces: int = 3,
    n_threads: int | None = None,
) -> SimplifyResult:
    """Simplify the planar regions of a triangle mesh given as arrays.

    Every connected group of coplanar triangles (a *patch*) is re-triangulated with a
    constrained Delaunay triangulation of its outline only. Vertices shared with
    non-planar triangles are kept bit-identical, so a watertight, manifold mesh stays
    watertight and manifold. The work runs in Rust, on all cores, without the GIL.

    Parameters
    ----------
    points : array_like, shape (N, 3)
        Vertex coordinates.
    faces : array_like, shape (M, 3)
        Triangle vertex indices.
    angle_tol : float, default 0.5
        Max angle (degrees) between a face normal and the normal of its patch.
    dist_tol : float, optional
        Max distance of a vertex to its patch plane. Default: ``1e-6`` times the
        bounding-box diagonal.
    crease_tol : float, optional
        Max deviation when straightening the creases shared by two planar patches
        (wall/wall, wall/bottom). Default: ``dist_tol``.
    simplify_creases : bool, default True
        Remove the vertices of straight creases shared by two planar patches. Both
        patches drop the same vertices, so no gap opens.
    vertical_only : bool, default False
        Only simplify vertical planes (normal horizontal within ``vertical_tol``), for
        example the walls of an envelope cropped by an xy polygon.
    vertical_tol : float, default 1.0
        Tolerance in degrees for ``vertical_only``.
    min_patch_faces : int, default 3
        Ignore planar patches with fewer faces.
    n_threads : int, optional
        Number of worker threads. Default: all the available cores (or the
        ``RAYON_NUM_THREADS`` environment variable).

    Returns
    -------
    points : numpy.ndarray of float64, shape (N', 3)
        Kept vertices, unchanged.
    faces : numpy.ndarray of uint32, shape (M', 3)
        Triangles, indexing ``points``.
    vertex_ids : numpy.ndarray of uint32, shape (N',)
        Input index of each output vertex.
    face_ids : numpy.ndarray of uint32, shape (M',)
        Input face each output face comes from (for a new face: a face of the same
        patch).
    stats : dict
        Counters: ``faces_in``, ``faces_out``, ``planar_patches``,
        ``patches_simplified``, ``patches_failed`` (left unchanged because they could not
        be simplified safely), ``dist_tol_used``, ...

    Raises
    ------
    ValueError
        If the arrays do not have shape ``(N, 3)`` / ``(M, 3)`` or a face index is out
        of range.

    Examples
    --------
    >>> import numpy as np
    >>> from decimesh import simplify_planar_arrays
    >>> # a unit square split into 8 triangles around a center vertex
    >>> pts = np.array([[0, 0, 0], [.5, 0, 0], [1, 0, 0], [1, .5, 0], [1, 1, 0],
    ...                 [.5, 1, 0], [0, 1, 0], [0, .5, 0], [.5, .5, 0]], float)
    >>> ring = [0, 1, 2, 3, 4, 5, 6, 7]
    >>> tris = np.array([[ring[i], ring[(i + 1) % 8], 8] for i in range(8)])
    >>> p, f, *_ = simplify_planar_arrays(pts, tris)
    >>> len(p), len(f)  # the center vertex is gone
    (8, 6)
    """
    pts, fcs = _prepare(points, faces)
    return _rs.simplify_arrays(
        pts,
        fcs,
        angle_tol_deg=float(angle_tol),
        dist_tol=-1.0 if dist_tol is None else float(dist_tol),
        crease_tol=-1.0 if crease_tol is None else float(crease_tol),
        simplify_creases=bool(simplify_creases),
        vertical_only=bool(vertical_only),
        vertical_tol_deg=float(vertical_tol),
        min_patch_faces=int(min_patch_faces),
        n_threads=int(n_threads or 0),
    )


def _triangles_of(mesh: pv.PolyData) -> npt.NDArray[Any]:
    if mesh.n_cells == 0:
        return np.empty((0, 3), dtype=np.uint32)
    if mesh.n_lines or mesh.n_verts or mesh.n_strips:
        msg = "mesh must contain only polygon faces (no lines, vertices or strips)"
        raise ValueError(msg)
    if not mesh.is_all_triangles:
        msg = "mesh must contain only triangles (call mesh.triangulate() first)"
        raise ValueError(msg)
    return np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]


@overload
def simplify_planar(
    mesh: pv.PolyData,
    *,
    transfer_data: bool = ...,
    return_stats: Literal[False] = ...,
    **kwargs: Any,
) -> pv.PolyData: ...
@overload
def simplify_planar(
    mesh: pv.PolyData,
    *,
    transfer_data: bool = ...,
    return_stats: Literal[True],
    **kwargs: Any,
) -> tuple[pv.PolyData, dict[str, Any]]: ...
def simplify_planar(
    mesh: pv.PolyData,
    *,
    transfer_data: bool = True,
    return_stats: bool = False,
    **kwargs: Any,
) -> pv.PolyData | tuple[pv.PolyData, dict[str, Any]]:
    """Simplify the planar regions of a triangulated :class:`pyvista.PolyData`.

    Requires PyVista (``pip install "decimesh[visualization]"``).

    Parameters
    ----------
    mesh : pyvista.PolyData
        Triangle mesh (call ``mesh.triangulate()`` first if needed).
    transfer_data : bool, default True
        Carry the point, cell and field data over. New faces get the cell data of a
        face of the same planar patch.
    return_stats : bool, default False
        Also return the stats dict of :func:`simplify_planar_arrays`.
    **kwargs
        Options of :func:`simplify_planar_arrays`.

    Returns
    -------
    pyvista.PolyData or tuple of (pyvista.PolyData, dict)
        The simplified mesh, and the stats if ``return_stats`` is True.
    """
    result = simplify_planar_arrays(mesh.points, _triangles_of(mesh), **kwargs)
    out = _to_polydata(mesh, result, transfer_data)
    return (out, result[4]) if return_stats else out


def _to_polydata(mesh: pv.PolyData, result: SimplifyResult, transfer_data: bool) -> pv.PolyData:
    import pyvista as pv

    pts, fcs, vid, fid, _ = result
    cells = np.empty((len(fcs), 4), dtype=pv.ID_TYPE)
    cells[:, 0] = 3
    cells[:, 1:] = fcs
    out = pv.PolyData(pts.astype(np.asarray(mesh.points).dtype, copy=False), cells.ravel())
    if transfer_data:
        for name in mesh.point_data:
            out.point_data[name] = np.asarray(mesh.point_data[name])[vid]
        for name in mesh.cell_data:
            out.cell_data[name] = np.asarray(mesh.cell_data[name])[fid]
        for name in mesh.field_data:
            out.field_data[name] = mesh.field_data[name]
    return out


def decimate_arrays(
    points: npt.ArrayLike,
    faces: npt.ArrayLike,
    max_error: float,
    *,
    planar_first: bool = True,
    max_normal_change: float = 60.0,
    min_quality: float = 0.1,
    target_faces: int | None = None,
    angle_tol: float = 0.5,
    dist_tol: float | None = None,
    crease_tol: float | None = None,
    simplify_creases: bool = True,
    vertical_only: bool = False,
    vertical_tol: float = 1.0,
    min_patch_faces: int = 3,
    n_threads: int | None = None,
) -> SimplifyResult:
    """Decimate a whole triangle mesh within a guaranteed error bound.

    Edges are collapsed one vertex onto a neighbour (half-edge collapse), cheapest first
    according to the quadric error metric, while the result stays manifold and closed.
    Every input vertex is guaranteed to end up within ``max_error`` of the output
    surface. Kept vertices are never moved. With ``planar_first`` (the default), the
    planar regions are first simplified exactly by :func:`simplify_planar_arrays`.

    Parameters
    ----------
    points : array_like, shape (N, 3)
        Vertex coordinates.
    faces : array_like, shape (M, 3)
        Triangle vertex indices.
    max_error : float
        Max distance of any input vertex to the output surface, in coordinate units.
        ``0`` only removes exactly redundant vertices.
    planar_first : bool, default True
        Run the exact planar simplification first (faster, and optimal on the planes).
        Its vertices are within ``dist_tol`` of their planes, so the bound becomes
        ``max_error + dist_tol`` for them.
    max_normal_change : float, default 60.0
        Max change (degrees) of the normal of any triangle in one collapse. Prevents
        fold-overs.
    min_quality : float, default 0.1
        Triangles of lower quality (``4 sqrt(3) area / sum of squared edge lengths``:
        0 degenerate, 1 equilateral) are not created, unless they replace a triangle
        that was already worse.
    target_faces : int, optional
        Stop once the mesh has at most this many faces (``max_error`` still applies).
    angle_tol, dist_tol, crease_tol, simplify_creases, vertical_only, vertical_tol, \
min_patch_faces
        Options of the planar pass, see :func:`simplify_planar_arrays`.
    n_threads : int, optional
        Number of worker threads. Default: all the available cores.

    Returns
    -------
    points, faces, vertex_ids, face_ids, stats
        As for :func:`simplify_planar_arrays`. ``stats`` holds ``faces_out``,
        ``faces_after_planar``, ``collapses``, ``rounds``, ``fixed_vertices`` (never
        removed: on an open border or a non-manifold place) and ``planar``, the stats of
        the planar pass (``None`` without it).

    Notes
    -----
    The bound is on the distance from every input vertex to the output surface. The
    output vertices being input vertices, the output surface stays close to the input
    one too. Self-intersections are not checked: keep ``max_error`` below half the
    thickness of the thinnest part of the model.

    Examples
    --------
    >>> import numpy as np
    >>> from decimesh import decimate_arrays, edge_report
    >>> # a flat square fan: everything but the outline is redundant
    >>> pts = np.array([[0, 0, 0], [.5, 0, 0], [1, 0, 0], [1, .5, 0], [1, 1, 0],
    ...                 [.5, 1, 0], [0, 1, 0], [0, .5, 0], [.5, .5, 0]], float)
    >>> tris = np.array([[i, (i + 1) % 8, 8] for i in range(8)])
    >>> p, f, *_ = decimate_arrays(pts, tris, max_error=0.0, planar_first=False)
    >>> len(p)  # open border vertices are kept, the center is gone
    8
    """
    pts, fcs = _prepare(points, faces)
    if not max_error >= 0:
        msg = f"max_error must be >= 0, got {max_error}"
        raise ValueError(msg)
    return _rs.decimate_arrays(
        pts,
        fcs,
        float(max_error),
        max_normal_change_deg=float(max_normal_change),
        min_quality=float(min_quality),
        target_faces=int(target_faces or 0),
        planar=bool(planar_first),
        angle_tol_deg=float(angle_tol),
        dist_tol=-1.0 if dist_tol is None else float(dist_tol),
        crease_tol=-1.0 if crease_tol is None else float(crease_tol),
        simplify_creases=bool(simplify_creases),
        vertical_only=bool(vertical_only),
        vertical_tol_deg=float(vertical_tol),
        min_patch_faces=int(min_patch_faces),
        n_threads=int(n_threads or 0),
    )


@overload
def decimate(
    mesh: pv.PolyData,
    max_error: float,
    *,
    transfer_data: bool = ...,
    return_stats: Literal[False] = ...,
    **kwargs: Any,
) -> pv.PolyData: ...
@overload
def decimate(
    mesh: pv.PolyData,
    max_error: float,
    *,
    transfer_data: bool = ...,
    return_stats: Literal[True],
    **kwargs: Any,
) -> tuple[pv.PolyData, dict[str, Any]]: ...
def decimate(
    mesh: pv.PolyData,
    max_error: float,
    *,
    transfer_data: bool = True,
    return_stats: bool = False,
    **kwargs: Any,
) -> pv.PolyData | tuple[pv.PolyData, dict[str, Any]]:
    """Decimate a triangulated :class:`pyvista.PolyData` within ``max_error``.

    Requires PyVista (``pip install "decimesh[visualization]"``).

    Parameters
    ----------
    mesh : pyvista.PolyData
        Triangle mesh (call ``mesh.triangulate()`` first if needed).
    max_error : float
        Max distance of any input vertex to the output surface.
    transfer_data : bool, default True
        Carry the point, cell and field data over. Kept faces keep their cell data.
    return_stats : bool, default False
        Also return the stats dict of :func:`decimate_arrays`.
    **kwargs
        Options of :func:`decimate_arrays`.

    Returns
    -------
    pyvista.PolyData or tuple of (pyvista.PolyData, dict)
        The decimated mesh, and the stats if ``return_stats`` is True.
    """
    result = decimate_arrays(mesh.points, _triangles_of(mesh), max_error, **kwargs)
    out = _to_polydata(mesh, result, transfer_data)
    return (out, result[4]) if return_stats else out


def edge_report(faces: npt.ArrayLike) -> dict[str, Any]:
    """Count the edges that make a triangle mesh open, non-manifold or badly oriented.

    Parameters
    ----------
    faces : array_like, shape (M, 3)
        Triangle vertex indices.

    Returns
    -------
    dict
        ``n_edges``; ``n_boundary_edges`` (used by one triangle);
        ``n_non_manifold_edges`` (used by three or more); ``n_inconsistent_edges``
        (used twice in the same direction); ``is_closed_manifold`` (all three are zero).

    Examples
    --------
    >>> from decimesh import edge_report
    >>> edge_report([[0, 1, 2], [0, 2, 3]])["n_boundary_edges"]
    4
    """
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, counts = np.unique(undirected, axis=0, return_counts=True)
    _, dcounts = np.unique(directed, axis=0, return_counts=True)
    n_boundary = int((counts == 1).sum())
    n_non_manifold = int((counts > 2).sum())
    n_inconsistent = int((dcounts > 1).sum())
    return {
        "n_edges": len(counts),
        "n_boundary_edges": n_boundary,
        "n_non_manifold_edges": n_non_manifold,
        "n_inconsistent_edges": n_inconsistent,
        "is_closed_manifold": n_boundary == 0 and n_non_manifold == 0 and n_inconsistent == 0,
    }
