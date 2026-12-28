"""그림 5.9. cos θ에 따른 법곡률 (교재 186쪽)."""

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
    plotter = pv.Plotter(window_size=(1320, 1200),
                         off_screen=off_screen, border=False)
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()


    def line(x, y, color=INK, width=3.4):
        points = np.column_stack((x, y, np.zeros(len(x))))
        plotter.add_mesh(pv.lines_from_points(points), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)


    def guide(start, end):
        dashes = round(np.linalg.norm(np.subtract(end, start))/0.12)
        points = np.linspace(start, end, 2*dashes)
        for a, b in zip(points[::2], points[1::2]):
            line(*np.array([a, b]).T, color="#555555", width=3)

    def axis(start, end):
        direction = np.r_[np.subtract(end, start), 0.]
        direction /= np.linalg.norm(direction)
        line(*np.array([start, end]).T)
        head = pv.Cone(center=np.r_[end, 0.]-0.055*direction, direction=direction,
                       height=0.11, radius=0.034, resolution=32)
        plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)

    def text(position, formula):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*position, 0)
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(78)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.add_actor(actor, reset_camera=False, render=False)


    # 정리 5.10의 증명에서 두 번째 주곡률을 구하기 전의 표기를 쓴다.
    k1, s22 = 1.5, 0.58
    axis((-1.52, 0), (1.80, 0))
    axis((0, -0.78), (0, 2.30))
    for end in (-1, 1):
        guide((end, 0), (end, k1))
    guide((-1, k1), (1, k1))

    # x = cos θ의 범위는 [-1, 1]이다. 양 끝은 책처럼 조금 연장한다.
    for left, right in ((-1.11, -1), (-1, 1), (1, 1.11)):
        x = np.linspace(left, right, 201)
        line(x, s22 + (k1-s22)*x**2, "#00C8D2", 5)

    text((-1, -0.17), "-1")
    text((-0.13, -0.17), "0")
    text((1, -0.17), "1")
    text((1.57, -0.18), r"\cos\theta")
    text((-0.42, 2.16), r"\kappa_n(\theta)")
    text((0.22, k1-0.17), r"\kappa_1")
    text((0.27, s22-0.16), "S_{22}")

    target = np.array([0.14, 0.76, 0])
    plotter.camera_position = [target+[0, 0, 10], target, (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.75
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
