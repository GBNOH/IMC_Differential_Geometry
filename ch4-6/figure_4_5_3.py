"""Figure (3): two sheets of x²/a² - y²/b² - z²/c² = 1.

Set PYVISTA_SCREENSHOT to save a PNG instead of opening a window.
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pyvista_tools import show_plotter
from modules.quadric_scene import QuadricScene, orthographic_projection


def build_figure(off_screen=None):
    # This particular reference looks along a direction in the xy-plane.
    # Its projection puts +x upward, +y downward, and +z to the right.
    # x and y overlap on the page but remain perpendicular axes in 3-D.
    angle = np.deg2rad(18.0)
    direction = np.array([np.sin(angle), np.cos(angle), 0.0])
    camera_up = np.array([1.0, 0.0, 0.0])
    projection = orthographic_projection(direction, camera_up)
    scene = QuadricScene(projection, window_size=(650, 800), off_screen=off_screen)

    # x축 위의 두 꼭짓점은 (±a, 0, 0)이다.
    a, b, c = 0.74, 0.82, 0.82
    theta, t = np.meshgrid(np.linspace(0, 2 * np.pi, 241),
                           np.linspace(0, 1.42, 120), indexing="ij")
    for sign in (1.0, -1.0):
        x = sign * a * np.cosh(t)
        y = b * np.sinh(t) * np.cos(theta)
        z = c * np.sinh(t) * np.sin(theta)
        scene.add_surface(pv.StructuredGrid(x, y, z))
        rim = np.column_stack([x[:, -1], y[:, -1], z[:, -1]])
        scene.add_curve(rim, dashed=True)
        scene.add_curve(rim, on_top=False)

    # True perpendicular axes share the origin. Their projection matches the image.
    scene.add_axis((1, 0, 0), 3.30, "x")
    scene.add_axis((0, 1, 0), 10.15, "y")
    scene.add_axis((0, 0, 1), 2.75, "z")
    return scene.frame(3)


if __name__ == "__main__":
    show_plotter(build_figure())
