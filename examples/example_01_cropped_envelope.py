"""Simplify the vertical walls of a terrain envelope cropped by a convex xy polygon.

Run with ``marimo edit examples/example_01_cropped_envelope.py``.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pyvista as pv

    from decimesh import decimate, edge_report, simplify_planar

    return decimate, edge_report, mo, np, pv, simplify_planar


@app.cell
def _(mo):
    resolution = mo.ui.slider(20, 120, value=60, step=10, label="Lattice resolution (xy)")
    layers = mo.ui.slider(4, 60, value=15, label="Layers (wall resolution)")
    sides = mo.ui.slider(3, 12, value=7, label="Sides of the cropping polygon")
    mo.vstack([resolution, layers, sides])
    return layers, resolution, sides


@app.cell
def _(layers, np, pv, resolution, sides):
    # A volume whose layers follow a terrain, clipped by the sides of a convex polygon:
    # the walls are vertical planes made of many irregular triangles.
    def terrain(x, y):
        return 40 + 8 * np.sin(x / 37.0) * np.cos(y / 23.0) + 3 * np.sin(x / 7.0 + y / 11.0)

    n, nz = resolution.value, layers.value
    grid = pv.ImageData(
        dimensions=(n, n, nz),
        spacing=(200 / (n - 1), 200 / (n - 1), 1 / (nz - 1)),
        origin=(-100, -100, 0),
    ).cast_to_structured_grid()
    p = grid.points.copy()
    p[:, 2] = terrain(p[:, 0], p[:, 1]) * p[:, 2]
    grid.points = p
    volume = grid.cast_to_unstructured_grid()
    angles = np.sort(np.random.default_rng(0).uniform(0, 2 * np.pi, sides.value))
    polygon = np.c_[80 * np.cos(angles), 70 * np.sin(angles)]
    for i in range(sides.value):
        a, b = polygon[i], polygon[(i + 1) % sides.value]
        normal = (b[1] - a[1], a[0] - b[0], 0.0)
        volume = volume.clip(normal=normal, origin=(a[0], a[1], 0), invert=True, crinkle=False)
    try:  # PyVista >= 0.49
        surface = volume.extract_surface(algorithm=None)
    except TypeError:
        surface = volume.extract_surface()
    envelope = surface.triangulate().clean()
    return (envelope,)


@app.cell
def _(mo):
    vertical_only = mo.ui.checkbox(value=True, label="Vertical walls only")
    creases = mo.ui.checkbox(value=True, label="Straighten the creases")
    angle_tol = mo.ui.slider(0.1, 5.0, value=0.5, step=0.1, label="Angle tolerance (deg)")
    max_error = mo.ui.slider(
        0.0, 2.0, value=0.5, step=0.05, label="Decimation tolerance (0: planes only)"
    )
    mo.vstack([vertical_only, creases, angle_tol, max_error])
    return angle_tol, creases, max_error, vertical_only


@app.cell
def _(
    angle_tol,
    creases,
    decimate,
    edge_report,
    envelope,
    max_error,
    mo,
    simplify_planar,
    vertical_only,
):
    options = {
        "vertical_only": vertical_only.value,
        "simplify_creases": creases.value,
        "angle_tol": angle_tol.value,
    }
    if max_error.value > 0:
        simplified, stats = decimate(envelope, max_error.value, return_stats=True, **options)
        planar_stats = stats["planar"]
    else:
        simplified, stats = simplify_planar(envelope, return_stats=True, **options)
        planar_stats = stats
    report = edge_report(simplified.faces.reshape(-1, 4)[:, 1:])
    mo.md(
        f"""
        ## Result

        | | input | output |
        |---|---|---|
        | Vertices | {stats["vertices_in"]:,} | {stats["vertices_out"]:,} |
        | Triangles | {stats["faces_in"]:,} | {stats["faces_out"]:,} |
        | Volume | {envelope.volume:,.3f} | {simplified.volume:,.3f} |

        {planar_stats["planar_patches"]} planar patches,
        {planar_stats["patches_simplified"]} simplified,
        {planar_stats["patches_failed"]} left unchanged. Closed and manifold:
        **{report["is_closed_manifold"]}**.
        """
    )
    return (simplified,)


@app.cell
def _(envelope, pv, simplified):
    plotter = pv.Plotter(shape=(1, 2), window_size=(1400, 600), off_screen=True)
    for column, (mesh, title) in enumerate([(envelope, "input"), (simplified, "simplified")]):
        plotter.subplot(0, column)
        plotter.add_mesh(mesh, color="lightsteelblue", show_edges=True, line_width=0.5)
        plotter.add_text(f"{title}: {mesh.n_cells:,} triangles", font_size=10)
        plotter.camera_position = [(-260, -230, 140), (0, 0, 20), (0, 0, 1)]
    plotter.link_views()
    image = plotter.screenshot(return_img=True)
    plotter.close()
    image
    return


if __name__ == "__main__":
    app.run()
