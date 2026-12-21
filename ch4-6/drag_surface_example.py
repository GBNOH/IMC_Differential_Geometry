"""Drag the saddle surface while the world axes and camera stay fixed.

Run: python ch4-6/drag_surface_example.py
Left-drag on the surface rotates the whole patch about its center.
Shift-left-drag translates it; right-drag scales it. Press 0 to reset.
The equation defines the original patch; interaction transforms its display.
Requires numpy and pyvista. Use the native desktop window.
"""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv


def build_figure(off_screen=False):
    plotter = pv.Plotter(off_screen=off_screen, window_size=(1100, 850))
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    # Keep the parameterization explicit and editable in this example.
    u, v = np.meshgrid(np.linspace(-1.3, 1.3, 45),
                       np.linspace(-1.3, 1.3, 45), indexing="ij")
    x = u
    y = v
    z = 0.45 * (u**2 - v**2)
    surface = pv.StructuredGrid(x, y, z)
    actor = plotter.add_mesh(
        surface, color="#91ECEB", smooth_shading=True,
        show_edges=True, edge_color="#448181", line_width=1,
        pickable=True, name="draggable_surface",
    )

    # Only the surface is pickable: dragging an axis cannot move it.
    for direction, color, label in zip(
        np.eye(3), ("#c43d3d", "#27864b", "#345fc4"), ("x", "y", "z")
    ):
        plotter.add_mesh(pv.Line(-2 * direction, 2 * direction),
                         color=color, line_width=3, pickable=False)
        plotter.add_mesh(
            pv.Cone(center=2 * direction, direction=direction,
                    height=0.18, radius=0.065),
            color=color, pickable=False,
        )
        plotter.add_point_labels(
            [2.18 * direction], [label], font_size=22,
            text_color=color, show_points=False, shape=None,
            always_visible=True, pickable=False,
        )

    plotter.camera_position = [(5, 6, 4), (0, 0, 0), (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.SetViewShear(0, 0, 1)
    plotter.camera.parallel_scale = 2.9
    plotter.reset_camera_clipping_range()
    plotter.enable_trackball_actor_style()

    def reset_surface():
        actor.SetPosition(0, 0, 0)
        actor.SetOrientation(0, 0, 0)
        actor.SetScale(1, 1, 1)
        actor.SetUserMatrix(None)
        plotter.render()

    plotter.add_key_event("0", reset_surface)
    plotter.add_text(
        "Drag the surface: rotate | Shift + drag: move | Right-drag: scale\n"
        "0: reset surface | Fixed world axes\n"
        "Original patch: x=u, y=v, z=0.45(u^2-v^2)",
        position="upper_left", font_size=12, color="#202020",
    )
    return plotter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path, help="Save a static preview and exit")
    args = parser.parse_args()
    plotter = build_figure(off_screen=bool(args.png))
    try:
        if args.png:
            args.png.parent.mkdir(parents=True, exist_ok=True)
            plotter.show(screenshot=str(args.png))
        else:
            plotter.show()
    finally:
        plotter.close()


if __name__ == "__main__":
    main()
