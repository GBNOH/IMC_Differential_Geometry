"""그림 4.27. z = u² − 2v²의 원점에서 본 뒤팽의 지시곡선 (교재 148쪽)."""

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
    plotter = pv.Plotter(window_size=(1800, 990), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()

    # 교재의 축 눈금 비율에 맞춰 세로 길이만 줄인다.
    scale_y = 0.60

    def line(x, y, color=INK, width=3):
        points = np.column_stack((x, scale_y*np.asarray(y), np.zeros(len(x))))
        plotter.add_mesh(pv.lines_from_points(points), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)

    def arrow(start, end):
        a, b = np.r_[start, 0.], np.r_[end, 0.]
        a[1] *= scale_y
        b[1] *= scale_y
        direction = (b-a)/np.linalg.norm(b-a)
        length = 0.16 if np.linalg.norm(b-a)>1 else 0.11
        line(*np.array([start, end]).T, width=2.4)
        head = pv.Cone(center=b-0.5*length*direction, direction=direction,
                       height=length, radius=0.32*length, resolution=24)
        plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)

    def dot(x, y):
        plotter.add_mesh(pv.Sphere(radius=0.031, center=(x, scale_y*y, 0)), color=INK,
                         lighting=False, reset_camera=False, render=False)

    def text(x, y, formula):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(x, scale_y*y, 0)
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(52)
        prop.SetColor(0.1, 0.1, 0.1)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.add_actor(actor, reset_camera=False, render=False)

    line([-2.28, 0.96], [0, 0], width=2.4)
    arrow((1.64, 0), (3.12, 0))
    arrow((0, -2.13), (0, 2.57))
    text(3.08, -0.30, "x_1")
    text(-0.17, 2.42, "x_2")

    # 주곡률 2, -4에서 두 꼭짓점까지의 거리가 정해진다.
    a, b = 1 / np.sqrt(2), 0.5
    t = np.linspace(-1.73, 1.73, 401)
    u, v = np.cosh(t), np.sinh(t)
    x = np.array([-2.1, 2.1])
    for sign in (-1, 1):
        line(x, sign*(b/a)*x)
        line(sign*a*u, b*v, "#00C8D2", 4)
        line(a*v, sign*b*u, "#00C8D2", 4)

    dot(a, 0)
    dot(0, b)
    text(0.40, 1.05, r"\left(0,\frac{1}{2}\right)")
    text(1.30, 0, r"\left(\frac{1}{\sqrt{2}},0\right)")
    text(2.18, 1.91, r"x_2=\frac{1}{\sqrt{2}}x_1")
    text(2.25, -1.88, r"x_2=-\frac{1}{\sqrt{2}}x_1")

    plotter.camera_position = [(0.42, 0.132, 20), (0.42, 0.132, 0), (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.60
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
