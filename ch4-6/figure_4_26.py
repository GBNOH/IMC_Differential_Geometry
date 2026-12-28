"""그림 4.26. z = u² − v²의 원점에서 본 뒤팽의 지시곡선 (교재 147쪽)."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.style import PYVISTA_INK as INK


def build_figure(off_screen=None):
    plotter = pv.Plotter(window_size=(1500, 1140), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()

    def line(x, y, color=INK, width=3):
        points = np.column_stack((x, y, np.zeros(len(x))))
        plotter.add_mesh(pv.lines_from_points(points), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)

    def arrow(start, end):
        a, b = np.r_[start, 0.], np.r_[end, 0.]
        direction = (b-a)/np.linalg.norm(b-a)
        length = 0.16 if np.linalg.norm(b-a)>1 else 0.11
        line(*np.array([start, end]).T, width=2.4)
        head = pv.Cone(center=b-0.5*length*direction, direction=direction,
                       height=length, radius=0.32*length, resolution=24)
        plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)

    def dot(x, y):
        plotter.add_mesh(pv.Sphere(radius=0.055, center=(x, y, 0)), color=INK,
                         lighting=False, reset_camera=False, render=False)

    def text(x, y, formula):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(x, y, 0)
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(55)
        prop.SetColor(0.1, 0.1, 0.1)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.add_actor(actor, reset_camera=False, render=False)

    # 법곡률이 0인 두 방향이 공액쌍곡선의 공통 점근선이다.
    arrow((-2.32, 0), (2.66, 0))
    arrow((0, -1.78), (0, 2.00))
    text(2.58, -0.18, "x_1")
    text(-0.22, 1.92, "x_2")
    a = 1 / np.sqrt(2)
    t = np.linspace(-1.46, 1.46, 401)
    u, v = a*np.cosh(t), a*np.sinh(t)
    for sign in (-1, 1):
        line([-1.51, 1.51], [-1.51*sign, 1.51*sign])
        line(sign*u, v, "#00C8D2", 4)
        line(v, sign*u, "#00C8D2", 4)
        text(sign*1.72, 0.58, r"\kappa_n>0")
        text(-0.62, sign*1.39, r"\kappa_n<0")
    text(1.96, 1.61, "x_2=x_1")
    text(2.03, -1.61, "x_2=-x_1")

    # 양의 두 반축 위에 주곡률의 절댓값으로 정해지는 꼭짓점을 표시한다.
    for x, y in ((a, 0), (0, a)):
        dot(x, y)
    arrow((0.52, 1.58), (0.05, a+0.06))
    arrow((1.15, 0.20), (a+0.08, 0.04))
    text(0.81, 1.78, r"(0,\ 1/\sqrt{2})")
    text(1.78, 0.22, r"(1/\sqrt{2},\ 0)")

    plotter.camera_position = [(0.17, 0.11, 20), (0.17, 0.11, 0), (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 2.10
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
