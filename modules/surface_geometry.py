"""Shared sampling of parametrized surfaces and their local parameter disks.

For a parametrization F(u,v), a rectangular parameter grid produces a PyVista
StructuredGrid with shape (len(u), len(v)). The mathematical parametrization is
supplied as a callable; no particular surface or angular coordinates are assumed.

For a regular surface F(u, v), the oriented unit normal is
n = (F_u × F_v) / ||F_u × F_v||. Central differences estimate its direction;
the common factor 2 eps cancels during normalization. A display lift produces
F(u, v) + lift n(u, v); it does not change the mathematical surface.

A parameter disk has u = u0 + du s cos(a), v = v0 + dv s sin(a),
0 <= s <= 1. The mesh has a single center, a triangle fan, and quad strips.
Its planar version keeps the surface's x, y coordinates and sets z to a
display height; it is a vertical projection, not the angular (u, v) plane.
"""

import numpy as np
import pyvista as pv


def parametric_surface_mesh(surface, u, v):
    """Sample F(u,v) on two one-dimensional parameter arrays.

    The surface callable must accept broadcastable arrays and return Cartesian
    points with shape (..., 3). ``indexing='ij'`` keeps u as the first grid
    dimension and v as the second. This function creates no plotter or window.
    """
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    for name, values in (("u", u), ("v", v)):
        if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must be a finite one-dimensional array with at least two samples.")
    uu, vv = np.meshgrid(u, v, indexing="ij")
    points = np.asarray(surface(uu, vv), dtype=float)
    if points.shape != (len(u), len(v), 3) or not np.all(np.isfinite(points)):
        raise ValueError("surface must return finite Cartesian points with shape (len(u), len(v), 3).")
    return pv.StructuredGrid(points[..., 0], points[..., 1], points[..., 2])


def numerical_unit_normal(surface, u, v, eps=1.0e-4):
    """Return the regular surface's unit normal oriented by F_u × F_v."""
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive.")
    u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
    tangent_u = surface(u + eps, v) - surface(u - eps, v)
    tangent_v = surface(u, v + eps) - surface(u, v - eps)
    normal = np.cross(tangent_u, tangent_v)
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norm)) or np.any(norm == 0.0):
        raise ValueError("A finite unit normal requires a regular surface sample.")
    return normal / norm


def lifted_points(surface, u, v, lift=0.025):
    """Sample F(u, v) with an optional normal offset to avoid z-fighting."""
    u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
    points = np.asarray(surface(u, v), dtype=float)
    if lift:
        points = points + lift * numerical_unit_normal(surface, u, v)
    return points


def parameter_disk_mesh(
    surface,
    u0,
    v0,
    du,
    dv,
    project_to_plane=False,
    lift=0.0,
    plane_height=0.035,
    radial_count=24,
    angular_count=120,
):
    """Mesh a parameter disk on F, or its xy projection at plane_height.

    ``du`` and ``dv`` are positive parameter semiaxes. Projection takes
    precedence over the normal lift, which is a surface display offset.
    """
    if int(radial_count) != radial_count or radial_count < 1:
        raise ValueError("radial_count must be a positive integer.")
    if int(angular_count) != angular_count or angular_count < 3:
        raise ValueError("angular_count must be an integer of at least 3.")
    if not np.all(np.isfinite([u0, v0, du, dv, lift, plane_height])):
        raise ValueError("Disk parameters must be finite.")
    if du <= 0.0 or dv <= 0.0:
        raise ValueError("Parameter semiaxes du and dv must be positive.")
    radial_count, angular_count = int(radial_count), int(angular_count)

    angles = np.linspace(0.0, 2.0 * np.pi, angular_count, endpoint=False)
    radii = np.arange(1, radial_count + 1)[:, None] / radial_count
    u = np.concatenate(([u0], (u0 + du * radii * np.cos(angles)).ravel()))
    v = np.concatenate(([v0], (v0 + dv * radii * np.sin(angles)).ravel()))
    points = np.asarray(surface(u, v), dtype=float).copy()
    if project_to_plane:
        points[:, 2] = plane_height
    elif lift:
        points += lift * numerical_unit_normal(surface, u, v)

    faces = []
    for j in range(angular_count):
        faces.extend([3, 0, 1 + j, 1 + (j + 1) % angular_count])
    for radial_index in range(1, radial_count):
        inner = 1 + (radial_index - 1) * angular_count
        outer = 1 + radial_index * angular_count
        for j in range(angular_count):
            j_next = (j + 1) % angular_count
            faces.extend([4, inner + j, outer + j, outer + j_next, inner + j_next])
    return pv.PolyData(points, np.asarray(faces, dtype=np.int64))
