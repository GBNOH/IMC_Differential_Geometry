"""Figure (4): paraboloid z=(x^2+y^2)/2 with its vertex at the origin.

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

    R_MAX = 2.0
    r, t = np.meshgrid(np.linspace(0, R_MAX, 130),
                       np.linspace(0, 2*np.pi, 260), indexing="ij")
    x, y, z = r*np.cos(t), r*np.sin(t), 0.5*r*r
    scene.add_surface(pv.StructuredGrid(x, y, z))
    t = np.linspace(0, 2*np.pi, 480)
    rim = np.c_[R_MAX*np.cos(t), R_MAX*np.sin(t), np.full_like(t, 0.5*R_MAX**2)]
    scene.add_curve(rim, dashed=True)

    # All three shafts meet exactly at the paraboloid's vertex (0,0,0).
    scene.add_axis((1, 0, 0), 5.75, "x")
    scene.add_axis((0, 1, 0), 3.15, "y")
    scene.add_axis((0, 0, 1), 3.00, "z")
    return scene.frame(4)


if __name__ == "__main__":
    show_plotter(build_figure())
