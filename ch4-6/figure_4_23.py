"""그림 4.23: z=u²-v²의 원점에서 κ_n(θ)=2cos(2θ), 방향별 부호.

PDF 50쪽, 교재 142쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
"""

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
    plotter = pv.Plotter(shape=(1,2), window_size=(2200,850),
                         off_screen=off_screen, border=False)
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()

    def point(panel, x, y):
        # 왼쪽 그래프의 두 축은 눈금 간격이 서로 다르다.
        return np.array([x, 0.48*y if panel==1 else y, 0.])

    def line(panel, x, y, color=INK, width=2.8):
        plotter.subplot(0,panel-1)
        points = np.array([point(panel,a,b) for a,b in zip(x,y)])
        plotter.add_mesh(pv.lines_from_points(points), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)

    def axis(panel, start, end):
        a, b = point(panel,*start), point(panel,*end)
        direction = (b-a)/np.linalg.norm(b-a)
        length = 0.26 if panel==1 else 0.14
        line(panel, [start[0], end[0]], [start[1], end[1]])
        head = pv.Cone(center=b-0.5*length*direction, direction=direction,
                       height=length, radius=0.29*length, resolution=24)
        plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)

    def text(panel, x, y, formula):
        plotter.subplot(0,panel-1)
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point(panel,x,y))
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(47)
        prop.SetColor(0.1,0.1,0.1)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.add_actor(actor, reset_camera=False, render=False)

    def fraction(j):
        numerator = "" if abs(j)==1 else str(abs(j))
        return ("-" if j<0 else "") + r"\frac{" + numerator + r"\pi}{4}"

    def shade(sign):
        plotter.subplot(0,1)
        points = np.array([[0.,0.,-0.01], [sign,-1,-0.01], [sign,1,-0.01]])
        triangle = pv.PolyData(points, [3,0,1,2])
        plotter.add_mesh(triangle, color="#D5FBFB", lighting=False, render=False)

    cyan = "#00CACF"
    roots = np.arange(-1, 8, 2)*np.pi/4
    theta = np.linspace(roots[0], roots[-1], 801)
    curvature = 2*np.cos(2*theta)
    line(1, theta, curvature, cyan, 4)
    axis(1, (-1.36,0), (6.28,0))
    axis(1, (0,-2.95), (0,6.1))
    text(1, 1.41, 5.53, r"\kappa_n=2\cos 2\theta")
    text(1, 6.28, -0.65, r"\theta")
    for x, j in zip(roots, (-1,1,3,5,7)):
        line(1, [x,x], [-0.15,0.15])
        text(1, x, 1.02 if j == 7 else -1.03, fraction(j))
    for y in (-2,2):
        line(1, [-0.1,0.1], [y,y])
        text(1, -0.49 if y<0 else -0.34, y, str(y))

    # 점근방향 v=±u를 경계로 |u|>|v|인 두 영역에서 법곡률이 양수다.
    for sign in (-1,1):
        shade(sign)
        line(2, [-1,1], [-sign,sign], cyan, 4)
        text(2, sign*0.63, 0.17, r"\kappa_n>0")
        text(2, 0.42, sign*0.96, r"\kappa_n<0")
    axis(2, (-1.43,0), (1.74,0))
    axis(2, (0,-1.35), (0,1.59))
    text(2, 1.67, -0.18, "u")
    text(2, -0.18, 1.52, "v")
    # 오른쪽 아래의 -π/4는 왼쪽 그래프의 7π/4와 같은 방향이다.
    for j, x, y in [(3,-1.02,1.23), (1,1.29,1.20), (5,-1.02,-1.19), (-1,1.42,-0.92)]:
        text(2, x, y, r"\theta="+fraction(j))

    for i, (x,y,scale) in enumerate([(2.60,0.50,3.42),(0.08,0.25,1.71)]):
        plotter.subplot(0,i)
        plotter.camera_position = [(x,y,20),(x,y,0),(0,1,0)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = scale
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
