"""그림 5.7. 법단면이 휘는 방향과 법곡률의 부호 (교재 183쪽)."""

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
    plotter = pv.Plotter(shape=(1, 2), window_size=(2000, 945),
                         off_screen=off_screen, border=False)
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()

    def point(x, y):
        return np.array([x, y, 0.])

    def line(panel, x, y, color=INK, width=2.8):
        plotter.subplot(0,panel-1)
        points = np.array([point(a,b) for a,b in zip(x,y)])
        plotter.add_mesh(pv.lines_from_points(points), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)

    def axis(panel, start, end):
        a, b = point(*start), point(*end)
        direction = (b-a)/np.linalg.norm(b-a)
        length = 0.13
        line(panel, [start[0], end[0]], [start[1], end[1]])
        head = pv.Cone(center=b-0.5*length*direction, direction=direction,
                       height=length, radius=0.29*length, resolution=24)
        plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)

    def text(panel, x, y, formula):
        plotter.subplot(0,panel-1)
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point(x,y))
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(55)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.add_actor(actor, reset_camera=False, render=False)

    def dot(panel):
        plotter.subplot(0, panel-1)
        plotter.add_mesh(pv.Sphere(radius=0.04), color=INK, lighting=False,
                         reset_camera=False, render=False)

    # 두 법단면의 접선과 곡면의 단위법선 U는 같고, 주법선 N의 방향만 바뀐다.
    x = np.linspace(-1.6, 1.6, 401)
    for panel, sign in ((1, 1), (2, -1)):
        line(panel, x, sign*0.52*x**2, "#00C8D2", 5.5)
        line(panel, [-1.68, 1.68], [0, 0])
        axis(panel, (0, 0), (1, 0))
        text(panel, 0.96, -0.19 if panel == 1 else 0.17, r"\mathbf{u}")
        text(panel, 1.66, sign*1.33-0.14, r"\beta")

        # (a)에서는 두 법선이 포개지므로 화살표 하나로 표시한다.
        if panel == 1:
            axis(panel, (0, 0), (0, 2.2))
            text(panel, 0.73, 2.08, r"\mathbf{N}(0)=\mathbf{U}(\mathbf{p})")
            text(panel, 0, -0.18, r"\mathbf{p}")
            text(panel, 0, -0.94, "(a)")
        else:
            axis(panel, (0, 0), (0, 0.92))
            axis(panel, (0, 0), (0, -1.60))
            text(panel, 0.36, 0.81, r"\mathbf{U}(\mathbf{p})")
            text(panel, 0.36, -1.56, r"\mathbf{N}(0)")
            text(panel, 0, -2.22, "(b)")
        dot(panel)

    for column, y in enumerate((0.63, -0.65)):
        plotter.subplot(0, column)
        plotter.camera_position = [(0, y, 10), (0, y, 0), (0, 1, 0)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = 1.89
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
