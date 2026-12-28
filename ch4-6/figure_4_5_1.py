"""Figure (1): ellipsoid x^2/a^2+y^2/b^2+z^2/c^2=1.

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

    a, b, c = 1.35, 1.55, 1.05
    theta, phi = np.meshgrid(np.linspace(0, 2*np.pi, 240),
                             np.linspace(0, np.pi, 140), indexing="ij")
    mesh = pv.StructuredGrid(a*np.sin(phi)*np.cos(theta),
                             b*np.sin(phi)*np.sin(theta), c*np.cos(phi))
    scene.add_surface(mesh)

    # Equator z=0 and the narrow meridian y=0, as in the reference.
    t = np.linspace(0, 2*np.pi, 480)
    equator = np.c_[a*np.cos(t), b*np.sin(t), np.zeros_like(t)]
    meridian = np.c_[a*np.cos(t), np.zeros_like(t), c*np.sin(t)]
    for curve in (equator, meridian):
        normals = curve / np.array([a*a, b*b, c*c])
        visible = normals @ scene.projection.view >= 0.0
        scene.add_curve(curve, keep=visible)
        scene.add_curve(curve, keep=~visible, dashed=True)

    # The opaque ellipsoid hides the interior portions of the axes naturally.
    scene.add_axis((1, 0, 0), 5.20, "x", on_top=False)
    scene.add_axis((0, 1, 0), 2.70, "y", on_top=False)
    scene.add_axis((0, 0, 1), 2.05, "z", on_top=False)
    return scene.frame(1)


if __name__ == "__main__":
    show_plotter(build_figure())
