"""Figure (6): double cone x^2+y^2=(SLOPE*z)^2 with the singular origin excluded.

Set PYVISTA_SCREENSHOT to save a PNG instead of opening a window.
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.pyvista_tools import show_plotter
from modules.quadric_scene import QuadricScene


def build_figure(off_screen=None):
    scene = QuadricScene(off_screen=off_screen)

    SLOPE, Z_MAX = 0.60, 2.10
    t, h = np.meshgrid(np.linspace(0, 2*np.pi, 240),
                       np.linspace(0.015, Z_MAX, 130), indexing="ij")
    for sign in (1.0, -1.0):
        r = SLOPE*h
        scene.add_surface(pv.StructuredGrid(r*np.cos(t), r*np.sin(t), sign*h))
        rim_t = np.linspace(0, 2*np.pi, 480)
        rim = np.c_[SLOPE*Z_MAX*np.cos(rim_t), SLOPE*Z_MAX*np.sin(rim_t),
                    np.full_like(rim_t, sign*Z_MAX)]
        scene.add_curve(rim, dashed=True)

    # The open circle marks the excluded origin.
    t = np.linspace(0, 2*np.pi, 120)
    right = scene.projection.screen_right
    up = scene.projection.screen_up
    scene.add_curve(0.14 * (np.cos(t)[:, None] * right + np.sin(t)[:, None] * up))
    scene.add_axis((1, 0, 0), 5.45, "x")
    scene.add_axis((0, 1, 0), 2.65, "y")
    scene.add_axis((0, 0, 1), 2.95, "z")
    return scene.frame(6)


if __name__ == "__main__":
    show_plotter(build_figure())
