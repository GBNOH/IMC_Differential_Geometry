"""그림 6.3. 조르당호와 닫힌 단순 조르당호 (교재 243쪽)."""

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

from modules.style import PYVISTA_INK as INK


def build_figure(off_screen=None):
    plotter = pv.Plotter(shape=(1, 2), window_size=(2160, 1056),
                         off_screen=off_screen, border=False)
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()


    def line(panel, points):
        plotter.subplot(0, panel-1)
        path = np.column_stack((points, np.zeros(len(points))))
        plotter.add_mesh(pv.lines_from_points(path), color="#00C8D2", line_width=5,
                         lighting=False, reset_camera=False, render=False)

    def dot(panel, point):
        plotter.add_mesh(pv.Sphere(radius=2.2, center=(*point, 0)), color="black",
                         lighting=False, reset_camera=False, render=False)

    def label(panel, position, number):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*position, 0)
        actor.SetInput(f"$C_{number}$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(78)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.add_actor(actor, reset_camera=False, render=False)

    # 각 행은 3차 베지에 곡선의 시작점, 두 조절점, 끝점이다.
    open_arcs = [
        [(24, 67), (-12, 59), (-42, 46), (-38, 32)],
        None,
        [(41, -23), (34, -30), (12, -47), (-3, -46)],
        [(-3, -46), (2, -61), (12, -68), (25, -63)],
    ]
    closed_arcs = [
        [(9, 61), (-27, 45), (-55, 26), (-64, -2)],
        [(-64, -2), (-48, -2), (-27, 1), (-10, 4)],
        [(-10, 4), (-25, -14), (-36, -37), (-24, -52)],
        [(-24, -52), (0, -52), (26, -36), (31, -11)],
        [(31, -11), (53, -10), (68, 4), (67, 28)],
        [(67, 28), (31, 20), (14, 35), (9, 61)],
    ]
    labels = [
        [(-12, 68), (35, 7), (31, -45), (0, -67)],
        [(-40, 45), (-39, -10), (-18, -23), (7, -55), (63, -9), (31, 39)],
    ]

    # C₂는 자기 교점에서도 끊기지 않는 하나의 정칙호다.
    knots = np.array([(-38, 32), (-27, 22), (-2, 16), (24, 17), (41, 23),
                      (43, 27), (37, 28), (14, 22), (-5, 13), (-14, 2),
                      (-7, -8), (14, -13), (33, -15), (41, -23)])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    loop = CubicSpline(distance/distance[-1], knots)
    t = np.linspace(0, 1, 501)[:, None]
    for panel, arcs in enumerate((open_arcs, closed_arcs), 1):
        for i, controls in enumerate(arcs):
            if controls is None:
                points = loop(t[:, 0])
            else:
                a, b, c, d = np.asarray(controls)
                points = (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t**2*c + t**3*d
            line(panel, points)
            if panel == 2 or i > 0:
                dot(panel, points[0])
            label(panel, labels[panel-1][i], i+1)

    for i in range(2):
        plotter.subplot(0, i)
        plotter.camera_position = [(0, 0, 500), (0, 0, 0), (0, 1, 0)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = 88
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
