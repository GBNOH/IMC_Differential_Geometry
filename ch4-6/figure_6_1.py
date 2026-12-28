"""그림 6.1. 모양연산자가 0인 연결곡면 (교재 227쪽, 정리 6.1)."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.interpolate import CubicSpline
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.geometry import xyz


def build_figure(off_screen=None):
    plotter = pv.Plotter(window_size=(2100, 1020), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    def line(points, color="#202020", width=3.2):
        plotter.add_mesh(pv.lines_from_points(points), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)

    def arrow(start, direction):
        end = start + direction
        line(np.array([start, end]))
        head = pv.Cone(center=end-0.07*direction, direction=direction,
                       height=0.14, radius=0.038, resolution=32)
        plotter.add_mesh(head, color="black", lighting=False, reset_camera=False, render=False)

    def dot(point):
        plotter.add_mesh(pv.Sphere(radius=0.042, center=point), color="black",
                         lighting=False, reset_camera=False, render=False)

    def text(point, label, dx=0, dy=0):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point)
        actor.SetInput("$"+label+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(68)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        plotter.add_actor(actor, reset_camera=False, render=False)

    # 평면 위에서 p와 q를 잇는 곡선은 자유롭게 고를 수 있다.
    knots = np.array([
        [-0.76, -1.07], [-0.95, -0.52], [-0.90, -0.15],
        [-0.66, 0.04], [-0.28, -0.08], [0.00, -0.36],
        [0.66, -0.92], [1.10, -1.10], [1.34, -0.83],
        [1.32, -0.30], [1.17, 0.25],
    ])
    spline = CubicSpline(np.linspace(0, 1, len(knots)), knots)

    def alpha(t):
        x, y = spline(t).T
        return xyz(x, y, 0)

    boundary = np.array([[-2.88, -2, 0], [2.88, -2, 0], [2.88, 2, 0],
                         [-2.88, 2, 0], [-2.88, -2, 0]])
    line(boundary)
    line(alpha(np.linspace(0, 1, 401)), "#00C8D2", 6)

    # S=0이므로 곡선을 따라가도 단위법선은 변하지 않는다.
    normal = np.array([0., 0., 1.])
    for t in (0., 0.30, 0.50, 0.60, 1.):
        arrow(alpha(t), normal)
    p, q = alpha(0.), alpha(1.)
    dot(p)
    dot(q)
    text(p, r"\mathbf{p}=\alpha(0)", 50, -64)
    text(q, r"\mathbf{q}=\alpha(1)", 162, 31)
    text(alpha(0.84), r"\alpha(t)", 94, -49)
    text((2.48, -1.74, 0), "M")

    plotter.camera_position = [(0, -12, 0), (0, 0, 0), (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.94
    plotter.camera.SetViewShear(0.35, 0.75, 1.)

    # 회전할 때만 네 모서리가 화면에 들어오도록 조절한다.
    previous = None
    def fit_plane(camera, event):
        nonlocal previous
        eye = -np.array(camera.GetDirectionOfProjection())
        right = np.cross(camera.GetViewUp(), eye)
        right /= np.linalg.norm(right)
        orientation = np.r_[eye, right]
        if previous is not None and np.allclose(previous, orientation):
            return
        previous = orientation
        dx, dy, _ = camera.GetViewShear()
        x = boundary @ (right-dx*eye)
        y = boundary @ (np.cross(eye, right)-dy*eye)
        width, height = plotter.window_size
        camera.SetParallelScale(max(1.94, 1.10*max(abs(y)), 1.10*max(abs(x))*height/width))

    plotter.camera.AddObserver("ModifiedEvent", fit_plane)
    fit_plane(plotter.camera, None)
    return plotter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--png", type=Path, default=os.environ.get("PYVISTA_SCREENSHOT")
    )
    parser.add_argument("--no-show", action="store_true", help="창을 열지 않고 장면을 구성")
    parser.add_argument("--html", type=Path, help="대화형 HTML 저장 (pyvista[jupyter] 필요)")
    args = parser.parse_args()
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
    plotter = build_figure(off_screen=bool(args.png or args.html or args.no_show))
    try:
        if args.html:
            args.html.parent.mkdir(parents=True, exist_ok=True)
            plotter.export_html(str(args.html))
        if args.png or not (args.html or args.no_show):
            plotter.show(screenshot=str(args.png) if args.png else None)
    finally:
        plotter.close()
