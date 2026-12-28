"""Figure (5): hyperbolic paraboloid z = x²/a² - y²/b².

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
    # The reference has +x lower-right and +y upper-right.
    azimuth, elevation = np.deg2rad([-48.0, 16.5])
    direction = np.array([np.cos(elevation)*np.cos(azimuth),
                     np.cos(elevation)*np.sin(azimuth), np.sin(elevation)])
    camera_up = np.array([0.0, 0.0, 1.0])
    projection = orthographic_projection(direction, camera_up)
    scene = QuadricScene(
        projection, window_size=(1000, 700), curve_depth_offset=0.002, off_screen=off_screen
    )

    # 좌표축은 고정하고, 화면에 보일 부분만 잘라낸다.
    a, b = 2.25, 1.67
    x, t = np.meshgrid(np.linspace(-1.40, 2.43, 261),
                       np.linspace(-1, 1, 301), indexing="ij")
    # x마다 앞뒤 경계의 y값을 정하고 그 사이를 채운다.
    q = (x / a)**2 - 0.20 * x + 0.05 * (x - 0.51)**2
    front_y = -b * np.sqrt(q + 0.75)
    back_y = b * np.sqrt(q + 0.21)
    y = front_y + (back_y - front_y) * (t + 1) / 2
    z = (x / a)**2 - (y / b)**2
    scene.add_surface(pv.StructuredGrid(x, y, z))
    points = np.stack([x, y, z], axis=-1)
    for edge in (points[0], points[-1], points[:, 0], points[:, -1]):
        scene.add_curve(edge, on_top=False)

    scene.add_axis((1, 0, 0), 3.75, "x", dashed_until=2.35)
    scene.add_axis((0, 1, 0), 4.65, "y", dashed_until=3.25)
    scene.add_axis((0, 0, 1), 2.10, "z")
    return scene.frame(5)


if __name__ == "__main__":
    show_plotter(build_figure())
