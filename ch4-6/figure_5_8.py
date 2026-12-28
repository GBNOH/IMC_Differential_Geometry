"""그림 5.8. 접평면의 단위원과 주방향 (교재 186쪽)."""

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
    plotter = pv.Plotter(window_size=(1200, 1200),
                         off_screen=off_screen, border=False)
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()


    def line(x, y, color=INK, width=3.4):
        points = np.column_stack((x, y, np.zeros(len(x))))
        plotter.add_mesh(pv.lines_from_points(points), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)

    def arrow(tip):
        direction = np.r_[tip, 0.]
        line([0, tip[0]], [0, tip[1]], width=4)
        head = pv.Cone(center=0.945*direction, direction=direction,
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


    # 접평면의 두 주방향을 좌표축으로 잡는다.
    e1, e2 = np.eye(2)
    theta = np.pi / 4
    u = np.cos(theta)*e1 + np.sin(theta)*e2

    t = np.linspace(0, 2*np.pi, 501)
    line(np.cos(t), np.sin(t), "#00C8D2", 5)
    line([-1.34, 1.34], [0, 0])
    line([0, 0], [-1.34, 1.34])
    for tip in (e1, e2, u):
        arrow(tip)

    # 각도 표시도 u와 같은 theta를 쓴다.
    t = np.linspace(0, theta, 81)
    line(0.26*np.cos(t), 0.26*np.sin(t))
    text(0.40*np.array([np.cos(theta/2), np.sin(theta/2)]), r"\theta")
    text(e1+[0.13, -0.13], r"\mathbf{e}_1")
    text(e2+[0.14, 0.12], r"\mathbf{e}_2")
    text(1.14*u, r"\mathbf{u}")
    text((-0.13, -0.13), r"\mathbf{p}")
    text((0.79, -1.05), r"T_{\mathbf{p}}(M)")

    plotter.camera_position = [(0, 0, 10), (0, 0, 0), (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.48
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
