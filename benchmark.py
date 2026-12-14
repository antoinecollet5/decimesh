"""Benchmark decimesh on a synthetic terrain envelope.

The envelope (terrain on top, flat bottom, four vertical walls densely triangulated) is
built with NumPy, so no other dependency is needed.

Examples
--------
::

    uv run python benchmark.py                    # about 1.2 million triangles
    uv run python benchmark.py --nx 1000 --ny 800 --nz 400 --vertical-only
    uv run python benchmark.py --max-error 0.05   # planar pass, then decimation
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from decimesh import decimate_arrays, edge_report, simplify_planar_arrays
from tests.meshes import terrain_block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nx", type=int, default=400, help="lattice size along x")
    parser.add_argument("--ny", type=int, default=300, help="lattice size along y")
    parser.add_argument("--nz", type=int, default=300, help="layers (wall resolution)")
    parser.add_argument("--vertical-only", action="store_true", help="only the walls")
    parser.add_argument(
        "--max-error", type=float, default=None, help="also decimate, within this error"
    )
    parser.add_argument("--threads", type=int, default=0, help="0: all the cores")
    parser.add_argument("--repeat", type=int, default=3, help="timed runs (best is kept)")
    parser.add_argument("--no-check", action="store_true", help="skip the edge check")
    args = parser.parse_args()

    t0 = time.perf_counter()
    pts, faces = terrain_block(args.nx, args.ny, args.nz)
    faces = faces.astype(np.uint32)
    print(
        f"input: {len(pts):,} vertices, {len(faces):,} triangles "
        f"({(pts.nbytes + faces.nbytes) / 2**20:.0f} MiB), built in "
        f"{time.perf_counter() - t0:.1f} s"
    )

    best = np.inf
    stats: dict = {}
    out_faces = faces
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        if args.max_error is None:
            _, out_faces, _, _, stats = simplify_planar_arrays(
                pts, faces, vertical_only=args.vertical_only, n_threads=args.threads
            )
        else:
            _, out_faces, _, _, stats = decimate_arrays(
                pts,
                faces,
                args.max_error,
                vertical_only=args.vertical_only,
                n_threads=args.threads,
            )
        best = min(best, time.perf_counter() - t0)

    threads = args.threads or os.cpu_count()
    print(
        f"output: {stats['vertices_out']:,} vertices, {stats['faces_out']:,} triangles "
        f"({stats['faces_out'] / stats['faces_in']:.1%})"
    )
    print(
        f"time: {best:.3f} s on {threads} threads, "
        f"{stats['faces_in'] / best / 1e6:.1f} M triangles/s"
    )
    planar = stats if args.max_error is None else stats["planar"]
    print(
        f"patches: {planar['planar_patches']} planar, {planar['patches_simplified']} "
        f"simplified, {planar['patches_unchanged']} with nothing to remove, "
        f"{planar['patches_failed']} left unchanged (could not be simplified safely)"
    )
    if args.max_error is not None:
        print(
            f"decimation: {stats['faces_after_planar']:,} -> {stats['faces_out']:,} "
            f"triangles, {stats['collapses']:,} collapses in {stats['rounds']} rounds"
        )
    if not args.no_check:
        print(f"closed manifold: {edge_report(out_faces)['is_closed_manifold']}")


if __name__ == "__main__":
    main()
