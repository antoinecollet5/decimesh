.. _user_guide_ref:

==========
User guide
==========

This guide walks through the main features of decimesh. Every snippet can be run
as is.

What is simplified
------------------

A *planar patch* is a connected group of triangles lying in the same plane: within
``angle_tol`` degrees of the patch normal (0.5 by default), with every vertex within
``dist_tol`` of the patch plane (``1e-6`` times the bounding-box diagonal by default).
Each patch is re-triangulated from its outline only, with a constrained Delaunay
triangulation, which gives the fewest possible triangles. Patches may have holes.

The vertices are treated as follows:

- **interior** vertices (all their triangles in one patch) are removed;
- **crease** vertices, on a straight line shared by exactly two patches (wall/wall,
  wall/bottom), are removed when ``simplify_creases=True`` (the default) and they lie
  within ``crease_tol`` of the straightened line. Both patches drop the same vertices,
  so no gap opens;
- every other vertex, in particular every vertex of a non-planar triangle, is kept
  unchanged.

Arrays in, arrays out
---------------------

:func:`~decimesh.simplify_planar_arrays` takes ``(N, 3)`` points and ``(M, 3)``
triangles. Here, a closed box whose six sides are 20 x 20 grids collapses to 12
triangles:

.. code-block:: python

    import numpy as np

    from decimesh import edge_report, simplify_planar_arrays

    n = 20
    g = np.linspace(0.0, 1.0, n + 1)
    points, index = [], {}

    def vid(p):
        key = tuple(np.round(p, 9))
        if key not in index:
            index[key] = len(points)
            points.append(p)
        return index[key]

    faces = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side, outward in ((0.0, -1), (1.0, 1)):
            for i in range(n):
                for j in range(n):
                    quad = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[axis], p[u], p[v] = side, g[i + di], g[j + dj]
                        quad.append(vid(p))
                    a, b, c, d = quad if outward > 0 else quad[::-1]
                    faces += [[a, b, c], [a, c, d]]

    pts, tris, vertex_ids, face_ids, stats = simplify_planar_arrays(np.array(points), faces)
    print(len(faces), "->", len(tris))           # 4800 -> 12
    print(edge_report(tris)["is_closed_manifold"])  # True

The output vertices are a subset of the input ones, bit for bit: ``vertex_ids`` gives
their input indices, and ``face_ids`` the input face each output face comes from (for a
new face, a face of the same patch). Use them to carry your own attributes over.

Cropped envelopes: vertical walls only
--------------------------------------

For an envelope cropped by an xy polygon, ``vertical_only=True`` restricts the work to
the walls (normals horizontal within ``vertical_tol`` degrees). Flat parts of the top
surface are then left untouched:

.. code-block:: python

    pts, tris, *_, stats = simplify_planar_arrays(points, faces, vertical_only=True)

PyVista
-------

:func:`~decimesh.simplify_planar` takes and returns a :class:`pyvista.PolyData`
(``pip install "decimesh[visualization]"``) and carries the point, cell and field
data over:

.. code-block:: python

    import pyvista as pv

    from decimesh import simplify_planar

    mesh = pv.Cube().triangulate().subdivide(4, "linear").clean()
    mesh.point_data["z"] = mesh.points[:, 2]
    out, stats = simplify_planar(mesh, return_stats=True)
    print(mesh.n_cells, "->", out.n_cells)  # 3072 -> 12

Decimating the rest of the mesh
-------------------------------

Once the planes are simplified, most of the triangles left are on the non-planar parts
(the terrain of an envelope). :func:`~decimesh.decimate_arrays` (and
:func:`~decimesh.decimate` for PyVista) removes vertices there too, within a
tolerance ``max_error`` in the units of the coordinates:

.. code-block:: python

    from decimesh import decimate_arrays

    pts, tris, vertex_ids, face_ids, stats = decimate_arrays(points, faces, max_error=0.05)
    print(stats["faces_after_planar"], "->", stats["faces_out"])

It runs the planar simplification first (``planar_first=True``), then collapses edges,
cheapest first according to the quadric error metric. What is guaranteed:

- **The error is bounded both ways.** Every input vertex is within ``max_error`` of the
  output surface, and every point of the output surface is within ``max_error`` of the
  input surface. The second bound is proven by projecting the input triangles on each
  new triangle; in the rare cases where that is not conclusive (folds), the new triangle
  is subdivided down to 1/64 of its size and checked at the corners of the cells.
- **Watertight and manifold meshes stay so**, and triangles are never flipped or folded
  (``max_normal_change``, 60 degrees by default).
- **No new slivers**: no triangle of quality below ``min_quality`` (0.1 by default) is
  created, unless it replaces a triangle that was already worse. The fans left on the
  walls by the planar pass are not affected.
- **Kept vertices do not move**, so the output vertices are input vertices, bit for bit,
  and ``vertex_ids`` / ``face_ids`` map the output to the input as before.
- Vertices on open borders, non-manifold edges or vertices are never removed.

``target_faces`` stops the decimation once the mesh has at most that many faces; the
tolerance still applies. Self-intersections are not checked: keep ``max_error`` below
half the thickness of the thinnest part of the model.

Checking a result
-----------------

:func:`~decimesh.edge_report` counts the boundary, non-manifold and inconsistently
oriented edges of any triangle mesh. The ``stats`` dict tells how many patches were
simplified and how many were left unchanged because they could not be simplified safely
(``patches_failed``, for example an overlapping or folded patch).

Tolerances
----------

- Noisy planes: raise ``dist_tol`` (and ``crease_tol``) above the noise amplitude, in
  the units of the coordinates. Each patch plane is fitted to the whole patch, not to a
  single triangle.
- Keep the exact outline of every plane: ``simplify_creases=False``.

Performance tips
----------------

- The work releases the GIL and uses all the available cores. Limit the number of
  threads with ``n_threads`` or the ``RAYON_NUM_THREADS`` environment variable.
- Memory, on top of the input arrays: the planar simplification peaks at about 30
  bytes per input triangle, and so does ``decimate_arrays`` with its default planar
  pass (it then works on the smaller output of that pass). Without the planar pass
  (``planar_first=False``), the decimation needs about 80 bytes per input triangle.
- Pass ``float64`` points and ``uint32`` C-contiguous faces to avoid a conversion copy.

Interactive examples
--------------------

The `examples folder <https://github.com/antoinecollet5/decimesh/tree/master/examples>`_
of the repository contains `marimo <https://marimo.io>`_ notebooks. Open one with:

.. code-block:: console

    $ pip install marimo "decimesh[visualization]"
    $ marimo edit examples/example_01_cropped_envelope.py
