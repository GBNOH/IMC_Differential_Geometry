"""그림 5.1. 벡터장의 공변미분 (교재 172쪽, 정의 5.2)."""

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
    plotter = pv.Plotter(window_size=(1500, 1240), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()


    def line(points, color=INK, width=3):
        xyz = np.column_stack((points, np.zeros(len(points))))
        plotter.add_mesh(pv.lines_from_points(xyz), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)

    def arrow(path, dashed=False):
        end = path[-1]
        direction = end-path[-2]
        direction /= np.linalg.norm(direction)
        if dashed:
            samples = np.linspace(path[0], end, 27)
            for a, b in zip(samples[::2], samples[1::2]):
                line([a, b])
        else:
            line(path)
        head = pv.Cone(center=np.r_[end-0.037*direction, 0],
                       direction=np.r_[direction, 0], height=0.074, radius=0.022)
        plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)

    def dot(point):
        plotter.add_mesh(pv.Sphere(radius=0.024, center=(*point, 0)), color=INK,
                         lighting=False, reset_camera=False, render=False)

    def text(anchor, offset, formula):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*anchor, 0)
        actor.SetDisplayOffset(*(np.rint(np.multiply(offset, 560)).astype(int)))
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(69)
        prop.SetColor(0.1, 0.1, 0.1)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.add_actor(actor, reset_camera=False, render=False)

    # 정의 5.2의 개념도. 직선 위에서 벡터장의 값과 초기 변화율을 함께 정한다.
    p = np.zeros(2)
    v = np.array([1.86, 0.38])
    initial = np.array([-0.18, 0.82])
    derivative = np.array([0.86, -0.17])

    def field(t):
        return initial + t*derivative + t**2*np.array([
            -2.70 + 3.90*t - 2.07*t**2, 0.24 + 0.25*t**4
        ])

    def tip(t):
        return p + t*v + field(t)

    cyan = "#00C8D2"
    line([p, p+v], cyan, 5)
    line([tip(t) for t in np.linspace(-0.015, 1, 301)], cyan, 5)
    text(p+v, (0.09, 0), r"\mathbf{v}")
    text(tip(1), (0, 0.11), "W")

    # 첫 화살표는 교재처럼 끝으로 갈수록 왼쪽으로 휘게 그린다.
    path = [p + np.array([initial[0]*s**2, initial[1]*s]) for s in np.linspace(0, 1, 81)]
    arrow(path)
    text(tip(0), (-0.14, 0.11), r"W(\mathbf{p})")
    for t in (0.30, 0.54, 0.84):
        arrow([p+t*v, tip(t)], dashed=True)
    dot(p)
    dot(p+0.30*v)
    text(p, (-0.04, -0.11), r"\mathbf{p}")
    text(p+0.30*v, (0.16, -0.085), r"\mathbf{p}+t\mathbf{v}")
    text(tip(0.30), (-0.18, 0.115), r"W(\mathbf{p}+t\mathbf{v})")
    arrow([p, p+derivative])
    text(p+derivative, (0.20, -0.04), r"\nabla_{\mathbf{v}}W")

    plotter.camera_position = [(0.74, 0.69, 20), (0.74, 0.69, 0), (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.105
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
