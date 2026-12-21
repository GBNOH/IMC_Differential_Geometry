"""Render the surface x3 = 1/2 (x1**2 + x2**2) in PyVista.

The surface is the image of

    x(u, v) = (u + v, u - v, u**2 + v**2),

because x1**2 + x2**2 = 2(u**2 + v**2).

Run as a script for an interactive window.  In Jupyter/Colab the last line
uses PyVista's static backend, which avoids the optional Trame server.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv


# ----------------------------- user settings -----------------------------
RADIUS = 1.65
N_RADIAL = 90
N_ANGULAR = 300
SURFACE_COLOR = "#12DDE0"
BACKGROUND_COLOR = "#FFFFFF"
SAVE_SCREENSHOT = False
SCREENSHOT_PATH = Path("paraboloid_pyvista.png")


def make_paraboloid(
    radius: float = RADIUS,
    n_radial: int = N_RADIAL,
    n_angular: int = N_ANGULAR,
) -> pv.PolyData:
    """Create a clean polar mesh of z = (x^2 + y^2)/2.

    A single vertex is used at the origin, rather than duplicating the origin
    once for every angle.  This prevents degenerate cells and gives clean
    smooth shading at the vertex of the paraboloid.
    """
    points: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    faces: list[int] = []

    radii = np.linspace(0.0, radius, n_radial + 1)[1:]
    angles = np.linspace(0.0, 2.0 * np.pi, n_angular, endpoint=False)

    for r in radii:
        for theta in angles:
            x1 = r * np.cos(theta)
            x2 = r * np.sin(theta)
            x3 = 0.5 * r**2
            points.append((x1, x2, x3))

    def point_id(radial_index: int, angular_index: int) -> int:
        """Index a ring; radial_index starts at 1."""
        return 1 + (radial_index - 1) * n_angular + angular_index % n_angular

    # Triangle fan at the origin.
    for j in range(n_angular):
        faces.extend((3, 0, point_id(1, j), point_id(1, j + 1)))

    # Quadrilateral cells between consecutive radial rings.
    for i in range(1, n_radial):
        for j in range(n_angular):
            faces.extend(
                (
                    4,
                    point_id(i, j),
                    point_id(i + 1, j),
                    point_id(i + 1, j + 1),
                    point_id(i, j + 1),
                )
            )

    mesh = pv.PolyData(
        np.asarray(points, dtype=float),
        np.asarray(faces, dtype=np.int64),
    )
    return mesh.compute_normals(
        cell_normals=False,
        point_normals=True,
        split_vertices=False,
        consistent_normals=True,
        auto_orient_normals=False,
    )


def add_axis(
    plotter: pv.Plotter,
    direction: tuple[float, float, float],
    length: float,
) -> None:
    """Add a thin black arrow beginning at the origin."""
    arrow = pv.Arrow(
        start=(0.0, 0.0, 0.012),
        direction=direction,
        tip_length=0.085,
        tip_radius=0.035,
        tip_resolution=32,
        shaft_radius=0.008,
        shaft_resolution=24,
        scale=length,
    )
    plotter.add_mesh(arrow, color="#202020", lighting=False)


def running_in_notebook() -> bool:
    try:
        shell = get_ipython().__class__.__name__  # type: ignore[name-defined]
    except NameError:
        return False
    return shell in {"ZMQInteractiveShell", "Shell"}


surface = make_paraboloid()
rim_height = 0.5 * RADIUS**2

plotter = pv.Plotter(
    window_size=(1100, 820),
    lighting="none",
    line_smoothing=True,
    polygon_smoothing=True,
)
plotter.set_background(BACKGROUND_COLOR)
plotter.enable_anti_aliasing("ssaa")

# Three fixed scene lights shade only the paraboloid.  There is deliberately
# no floor, coordinate plane, cast shadow, or ambient-occlusion effect.
lights = (
    pv.Light(
        position=(-4.0, -5.0, 7.5),
        focal_point=(0.0, 0.0, 0.75),
        color="#FFF4E8",
        light_type="scene light",
        intensity=0.95,
        positional=False,
    ),
    pv.Light(
        position=(5.0, 1.5, 4.0),
        focal_point=(0.0, 0.0, 0.7),
        color="#DDEEFF",
        light_type="scene light",
        intensity=0.42,
        positional=False,
    ),
    pv.Light(
        position=(-2.0, 5.0, 3.5),
        focal_point=(0.0, 0.0, 0.9),
        color="#FFFFFF",
        light_type="scene light",
        intensity=0.24,
        positional=False,
    ),
)
for light in lights:
    plotter.add_light(light)

plotter.add_mesh(
    surface,
    color=SURFACE_COLOR,
    smooth_shading=True,
    ambient=0.34,
    diffuse=0.76,
    specular=0.42,
    specular_power=42.0,
    show_edges=False,
)

# Dark rim at the truncation circle.
theta = np.linspace(0.0, 2.0 * np.pi, 500, endpoint=False)
rim_points = np.column_stack(
    (
        RADIUS * np.cos(theta),
        RADIUS * np.sin(theta),
        np.full_like(theta, rim_height),
    )
)
rim = pv.lines_from_points(rim_points, close=True)
plotter.add_mesh(
    rim,
    color="#333333",
    line_width=2.0,
    render_lines_as_tubes=True,
    lighting=False,
)

# Coordinate axes.  The selected camera makes x1 point down-left, x2 point
# right, and x3 point upward, as in the textbook figure.
AXIS_LENGTH = 2.55
add_axis(plotter, (1.0, 0.0, 0.0), AXIS_LENGTH)
add_axis(plotter, (0.0, 1.0, 0.0), AXIS_LENGTH)
add_axis(plotter, (0.0, 0.0, 1.0), 2.35)

label_points = np.array(
    [
        (2.75, 0.00, 0.02),
        (0.00, 2.75, 0.02),
        (0.00, 0.00, 2.55),
        (-0.12, -0.10, -0.03),
    ]
)
plotter.add_point_labels(
    label_points,
    ["x₁", "x₂", "x₃", "O"],
    font_size=28,
    font_family="times",
    italic=True,
    bold=False,
    text_color="#151515",
    shape=None,
    show_points=False,
    always_visible=True,
)

plotter.camera_position = [
    (6.2, 2.7, 4.5),  # camera location
    (0.0, 0.0, 0.90),  # focal point
    (0.0, 0.0, 1.0),  # upward direction
]
plotter.camera.zoom(1.12)

screenshot = str(SCREENSHOT_PATH) if SAVE_SCREENSHOT else None
if running_in_notebook():
    plotter.show(jupyter_backend="static", screenshot=screenshot)
else:
    plotter.show(screenshot=screenshot)
