"""Figure (2): one-sheet hyperboloid x^2+y^2=WAIST^2+K*z^2.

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

    WAIST, K, Z_MAX = 0.70, 0.27, 2.0
    t, z = np.meshgrid(np.linspace(0, 2*np.pi, 240),
                       np.linspace(-Z_MAX, Z_MAX, 180), indexing="ij")
    radius = np.sqrt(WAIST**2 + K*z*z)
    scene.add_surface(pv.StructuredGrid(radius*np.cos(t), radius*np.sin(t), z))

    t = np.linspace(0, 2*np.pi, 480)
    for height in (-Z_MAX, 0.0, Z_MAX):
        radius = np.sqrt(WAIST**2 + K*height**2)
        ring = np.c_[radius*np.cos(t), radius*np.sin(t), np.full_like(t, height)]
        if height == 0.0:
            visible = ring[:, :2] @ scene.projection.view[:2] >= 0.0
            scene.add_curve(ring, keep=visible)
            scene.add_curve(ring, keep=~visible, dashed=True)
        else:
            scene.add_curve(ring, dashed=True)

    scene.add_axis((1, 0, 0), 5.25, "x")
    scene.add_axis((0, 1, 0), 2.65, "y")
    scene.add_axis((0, 0, 1), 2.85, "z")
    return scene.frame(2)


if __name__ == "__main__":
    show_plotter(build_figure())
