"""Type stubs of the compiled Rust extension (``decimesh._decimesh``)."""

from typing import Any

import numpy as np
import numpy.typing as npt

def simplify_arrays(
    points: npt.NDArray[np.float64],
    faces: npt.NDArray[np.uint32],
    angle_tol_deg: float = 0.5,
    dist_tol: float = -1.0,
    crease_tol: float = -1.0,
    simplify_creases: bool = True,
    vertical_only: bool = False,
    vertical_tol_deg: float = 1.0,
    min_patch_faces: int = 3,
    n_threads: int = 0,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint32],
    npt.NDArray[np.uint32],
    npt.NDArray[np.uint32],
    dict[str, Any],
]: ...
def decimate_arrays(
    points: npt.NDArray[np.float64],
    faces: npt.NDArray[np.uint32],
    max_error: float,
    max_normal_change_deg: float = 60.0,
    min_quality: float = 0.1,
    target_faces: int = 0,
    planar: bool = True,
    angle_tol_deg: float = 0.5,
    dist_tol: float = -1.0,
    crease_tol: float = -1.0,
    simplify_creases: bool = True,
    vertical_only: bool = False,
    vertical_tol_deg: float = 1.0,
    min_patch_faces: int = 3,
    n_threads: int = 0,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint32],
    npt.NDArray[np.uint32],
    npt.NDArray[np.uint32],
    dict[str, Any],
]: ...
