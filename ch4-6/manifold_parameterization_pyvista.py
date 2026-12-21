"""Figure 4.4: a local graph patch on a genuinely curved surface.

This version uses the same deformed-torus construction as the user's working
Figure 4.3 code.  The selected top patch is projected vertically to z=0 to
form D, so the dashed lines show (u, v) -> (u, v, h(u, v)) locally.
"""

from pathlib import Path

import numpy as np
import pyvista as pv


CYAN = "#43E3E7"
PATCH_CYAN = "#00C7CE"
BLACK = "#181818"

# Raise M above the xy-plane and move it slightly toward rendered left.
Y_SHIFT = -0.30
Z_SHIFT = 1.35

# Center and radii of the selected patch in the torus parameters.
PATCH_U = 2.00
PATCH_V = 1.20
PATCH_U_RADIUS = 0.24
PATCH_V_RADIUS = 0.65


def torus_xyz(u, v):
    """Map torus parameters to the deformed, translated surface M."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    # Independently prescribed outer boundary.
    outer_x = (
        2.12 * np.cos(u)
        + 0.18 * np.cos(2.0 * u + 0.25)
        - 0.10 * np.sin(u)
    )
    outer_y = (
        1.62 * np.sin(u)
        + 0.10 * np.sin(2.0 * u - 0.35)
        - 0.06 * np.cos(u)
    )

    # Independently prescribed inner curve (the visible hole).
    phase = 0.12
    inner_x = (
        -0.08
        + 0.43 * np.cos(u + phase)
        + 0.045 * np.cos(2.0 * u - 0.20)
    )
    inner_y = (
        0.92
        + 0.55 * np.sin(u + phase)
        - 0.055 * np.sin(2.0 * u + 0.35)
    )

    # v=0 is the outer equator and v=pi is the inner equator.
    outer_weight = 0.5 * (1.0 + np.cos(v))
    inner_weight = 1.0 - outer_weight
    x = outer_weight * outer_x + inner_weight * inner_x
    y = outer_weight * outer_y + inner_weight * inner_y + Y_SHIFT

    # sin(v) supplies distinct upper and lower sheets.  This is the essential
    # curvature that the previous, almost-planar graph construction lacked.
    half_height = 0.54 * (
        1.0 + 0.13 * np.cos(u - 0.75) + 0.05 * np.sin(2.0 * u)
    )
    outer_mid_z = 0.05 * np.sin(u - 0.30)
    inner_mid_z = 0.10 + 0.07 * np.sin(u + 0.55)
    middle_z = outer_weight * outer_mid_z + inner_weight * inner_mid_z
    z = middle_z + half_height * np.sin(v) + Z_SHIFT
    return x, y, z


def point_on_surface(u, v, lift=0.0):
    """Return one point of M as a length-three array."""
    x, y, z = torus_xyz(u, v)
    return np.asarray([x, y, z + lift], dtype=float)


def surface_mesh(n_u=200, n_v=120):
    """Sample the closed curved surface as a StructuredGrid."""
    u = np.linspace(0.0, 2.0 * np.pi, n_u)
    v = np.linspace(0.0, 2.0 * np.pi, n_v)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    x, y, z = torus_xyz(uu, vv)
    return pv.StructuredGrid(x, y, z)


def surface_curve(u, v, lift=0.018):
    """Map a sampled parameter curve onto M."""
    u, v = np.broadcast_arrays(u, v)
    x, y, z = torus_xyz(u, v)
    return np.column_stack((x.ravel(), y.ravel(), z.ravel() + lift))


def projected_curve(u, v, lift=-0.018):
    """Vertically project a surface curve to the xy-plane."""
    u, v = np.broadcast_arrays(u, v)
    x, y, _ = torus_xyz(u, v)
    return np.column_stack(
        (x.ravel(), y.ravel(), np.full(x.size, lift, dtype=float))
    )


def add_curve(plotter, points, dashed=False, width=2.0, color=BLACK):
    """Add a solid curve or a manually segmented dashed curve."""
    points = np.asarray(points, dtype=float)

    if dashed:
        segment_number = np.arange(len(points) - 1)
        visible = (segment_number // 5) % 2 == 0
        segments = np.empty((2 * np.count_nonzero(visible), 3))
        segments[0::2] = points[:-1][visible]
        segments[1::2] = points[1:][visible]
        actor = plotter.add_lines(
            segments,
            color=color,
            width=width,
            connected=False,
        )
    else:
        actor = plotter.add_lines(
            points,
            color=color,
            width=width,
            connected=True,
        )

    actor.prop.render_lines_as_tubes = True
    actor.prop.lighting = False
    return actor


def add_label(plotter, point, text, size=22, italic=False, bold=True):
    """Place an unboxed, camera-facing label."""
    plotter.add_point_labels(
        np.asarray(point, dtype=float).reshape(1, 3),
        [text],
        show_points=False,
        shape=None,
        always_visible=True,
        font_family="times",
        font_size=size,
        text_color=BLACK,
        italic=italic,
        bold=bold,
    )


def parameter_patch(n_radii=18, n_angles=96):
    """Create x(D) on M and its vertical projection D in z=0."""
    radii = np.linspace(1.0 / n_radii, 1.0, n_radii)
    angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)

    uu = [PATCH_U]
    vv = [PATCH_V]
    for radius in radii:
        uu.extend(PATCH_U + PATCH_U_RADIUS * radius * np.cos(angles))
        vv.extend(PATCH_V + PATCH_V_RADIUS * radius * np.sin(angles))

    uu = np.asarray(uu)
    vv = np.asarray(vv)
    parameter_points = np.column_stack((uu, vv, np.zeros_like(uu)))
    triangulation = pv.PolyData(parameter_points).delaunay_2d()

    x, y, z = torus_xyz(uu, vv)

    graph_patch = triangulation.copy()
    graph_patch.points = np.column_stack((x, y, z + 0.026))

    domain = triangulation.copy()
    domain.points = np.column_stack((x, y, np.full_like(x, -0.018)))
    return graph_patch, domain


def vertical_dashed_curve(surface_point, n=180):
    """Sample a vertical dashed correspondence down to z=0."""
    x, y, z = np.asarray(surface_point, dtype=float)
    points = np.column_stack(
        (
            np.full(n, x),
            np.full(n, y),
            np.linspace(-0.005, z + 0.012, n),
        )
    )
    return points


def add_axis(plotter, direction, length):
    arrow = pv.Arrow(
        start=(0.0, 0.0, 0.0),
        direction=direction,
        tip_length=0.085,
        tip_radius=0.032,
        shaft_radius=0.006,
        tip_resolution=28,
        shaft_resolution=20,
        scale=length,
    )
    plotter.add_mesh(arrow, color=BLACK, lighting=False)


def make_plotter():
    """Build the Figure 4.4 scene."""
    plotter = pv.Plotter(
        window_size=(1000, 870),
        border=False,
        line_smoothing=True,
        polygon_smoothing=True,
    )
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    # Genuinely curved closed surface M.
    surface = surface_mesh()
    plotter.add_mesh(
        surface,
        color=CYAN,
        lighting=True,
        smooth_shading=True,
        ambient=0.35,
        diffuse=0.80,
        specular=0.25,
        specular_power=20,
        show_edges=False,
        culling=False,
    )

    # Inner equator emphasizes the visible hole.
    hole_u = np.linspace(0.0, 2.0 * np.pi, 401)
    add_curve(
        plotter,
        surface_curve(hole_u, np.full_like(hole_u, np.pi), lift=0.012),
        width=2.2,
        color="#404040",
    )

    # Filled x(D) and its projection D.
    graph_patch, domain = parameter_patch()
    plotter.add_mesh(
        graph_patch,
        color=PATCH_CYAN,
        lighting=True,
        smooth_shading=True,
        ambient=0.35,
        diffuse=0.80,
        specular=0.20,
        specular_power=20,
        culling=False,
    )
    plotter.add_mesh(domain, color=PATCH_CYAN, lighting=False, culling=False)

    # Dashed boundaries of x(D) and D.
    theta = np.linspace(0.0, 2.0 * np.pi, 301)
    boundary_u = PATCH_U + PATCH_U_RADIUS * np.cos(theta)
    boundary_v = PATCH_V + PATCH_V_RADIUS * np.sin(theta)
    graph_boundary = surface_curve(boundary_u, boundary_v, lift=0.035)
    domain_boundary = projected_curve(boundary_u, boundary_v, lift=-0.010)
    add_curve(plotter, graph_boundary, dashed=True, width=2.2)
    add_curve(plotter, domain_boundary, dashed=True, width=2.2)

    # Two boundary correspondences plus the central point correspondence.
    correspondence_parameters = (
        (PATCH_U - PATCH_U_RADIUS, PATCH_V),
        (PATCH_U, PATCH_V),
        (PATCH_U + PATCH_U_RADIUS, PATCH_V),
    )
    for u_value, v_value in correspondence_parameters:
        surface_point = point_on_surface(u_value, v_value, lift=0.030)
        add_curve(
            plotter,
            vertical_dashed_curve(surface_point),
            dashed=True,
            width=1.8,
        )

    # Point p = (u, v, h(u, v)) on the graph patch.
    point = point_on_surface(PATCH_U, PATCH_V, lift=0.080)
    plotter.add_points(
        point.reshape(1, 3),
        color=BLACK,
        point_size=13,
        render_points_as_spheres=True,
    )

    # Coordinate arrows.  With the camera below, +x is down-left, +y is
    # right, and +z is vertical, as in the textbook diagram.
    add_axis(plotter, (1.0, 0.0, 0.0), 3.05)
    add_axis(plotter, (0.0, 1.0, 0.0), 3.40)
    add_axis(plotter, (0.0, 0.0, 1.0), 3.25)

    # Labels.
    add_label(
        plotter,
        point_on_surface(PATCH_U, PATCH_V + PATCH_V_RADIUS, lift=0.20),
        "x(D)",
        size=27,
    )
    add_label(
        plotter,
        point + np.array((0.0, 0.22, 0.05)),
        "p = (u, v, h(u, v))",
        size=23,
    )
    add_label(plotter, point_on_surface(5.30, np.pi, 0.18), "M", size=28, italic=True)

    domain_center = point.copy()
    domain_center[2] = 0.030
    add_label(plotter, domain_center, "(u, v)", size=23, italic=True)

    domain_label_point = projected_curve(
        np.asarray([PATCH_U]),
        np.asarray([PATCH_V + PATCH_V_RADIUS]),
        lift=0.02,
    )[0]
    add_label(plotter, domain_label_point + np.array((0.0, 0.16, 0.0)), "D", size=27, italic=True)

    add_label(plotter, (3.28, 0.0, 0.0), "x", size=24, italic=True)
    add_label(plotter, (0.0, 3.62, 0.0), "y", size=24, italic=True)
    add_label(plotter, (0.0, 0.0, 3.48), "z", size=24, italic=True)

    # Same reliable view and lighting style as the working Figure 4.3 code.
    plotter.camera_position = [
        (5.32, 4.73, 5.67),
        (0.0, 0.0, 1.05),
        (0.0, 0.0, 1.0),
    ]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 3.05
    return plotter


if __name__ == "__main__":
    figure = make_plotter()
    output_png = Path(__file__).with_name("figure_4_4_pyvista.png")
    figure.show(
        title="Figure 4.4 — local graph parametrization",
        screenshot=str(output_png),
    )
