"""그림 4.25: 타원점/쌍곡점/포물점에서 뒤팽의 지시곡선.

PDF 54쪽, 교재 146쪽. PYVISTA_SCREENSHOT으로 PNG 경로를 지정한다.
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

ACCENT = "#202020"

def build_figure(off_screen=None):
    plotter = pv.Plotter(shape=(1,3), window_size=(2700,860),
                         off_screen=off_screen, border=False)
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_image_style()

    def point(panel, x, y):
        return np.array([x, y, 0.])

    def line(panel, x, y, color=INK, width=2.8):
        plotter.subplot(0,panel-1)
        points = np.array([point(panel,a,b) for a,b in zip(x,y)])
        plotter.add_mesh(pv.lines_from_points(points), color=color, line_width=width,
                         lighting=False, reset_camera=False, render=False)

    def axis(panel, start, end):
        a, b = point(panel,*start), point(panel,*end)
        direction = (b-a)/np.linalg.norm(b-a)
        length = min(0.15, 0.85*np.linalg.norm(b-a))
        line(panel, [start[0], end[0]], [start[1], end[1]])
        head = pv.Cone(center=b-0.5*length*direction, direction=direction,
                       height=length, radius=0.29*length, resolution=24)
        plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)

    def text(panel, x, y, formula):
        plotter.subplot(0,panel-1)
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point(panel,x,y))
        actor.SetInput(formula if formula=="주방향" else "$"+formula+"$")
        prop = actor.GetTextProperty()
        if formula == "주방향":
            for font in (os.getenv("FIGURE_FONT"), "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                         "C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
                if font and Path(font).is_file():
                    prop.SetFontFamilyAsString("File")
                    prop.SetFontFile(font)
                    break
        prop.SetFontSize(56 if formula.startswith("(") else 45)
        prop.SetColor(0.1,0.1,0.1)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.add_actor(actor, reset_camera=False, render=False)

    def leader(panel, start, control, end):
        t = np.linspace(0, 1, 81)[:,None]
        path = (1-t)**2*start + 2*t*(1-t)*control + t**2*end
        line(panel, *path[:-8].T, width=2.1)
        axis(panel, path[-9], end)

    for panel, degrees in enumerate((29, 20, -30), 1):
        angle = np.deg2rad(degrees)
        e1 = np.array([np.cos(angle), np.sin(angle)])
        e2 = np.array([-np.sin(angle), np.cos(angle)])
        left, right, bottom = [(1.81,1.94,1.56), (2.06,2.26,1.57), (1.75,1.71,1.46)][panel-1]
        axis(panel, (-left,0), (right,0))
        axis(panel, (0,-bottom), (0,2.10))
        text(panel, right-0.05, -0.19, "x_1")
        text(panel, -0.20, 2.06, "x_2")
        text(panel, 0, -1.96, f"({panel})")

        # 좌표축은 고정하고 지시곡선과 두 주방향을 함께 돌린다.
        def curve(s, t):
            points = np.asarray(s)[:,None]*e1 + np.asarray(t)[:,None]*e2
            line(panel, *points.T, color="#00C8D2", width=4.2)

        if panel == 1:
            t = np.linspace(0, 2*np.pi, 401)
            curve(1.65*np.cos(t), 0.65*np.sin(t))
            spans = [(-1.93,2.0), (-1.30,1.93)]
        elif panel == 2:
            # s²/a² − t²/b² = ±1의 두 공액쌍곡선
            t = np.linspace(-1.40, 1.40, 301)
            for sign in (-1,1):
                curve(sign*0.85*np.cosh(t), 0.5*np.sinh(t))
                curve(0.85*np.sinh(t), sign*0.5*np.cosh(t))
                # 두 공액쌍곡선이 공유하는 점근선
                direction = 0.85*e1 + sign*0.5*e2
                line(panel, *np.outer([-2.13, 2.13], direction).T, width=2.6)
            spans = [(-2.0,1.87), (-1.51,1.89)]
        else:
            # 법곡률이 0인 주방향과 평행한 두 직선
            for sign in (-1,1):
                curve([-1.65,1.45], [sign*0.40]*2)
            spans = [(-1.65,1.45), (-1.34,1.56)]

        for e, span in zip((e1,e2), spans):
            line(panel, *(np.array(span)[:,None]*e).T, width=4.3)

        x,y = [(0.92,1.57),(1.08,1.84),(1.31,0.76)][panel-1]
        text(panel, x, y, "주방향")
        start = np.array([x-0.46,y])
        leader(panel, start, np.array([x-0.94,y]), (1.36 if panel!=3 else 0.82)*e2)
        leader(panel, start-[0,0.06], np.array([x-0.95,y-0.28]), (0.41 if panel!=2 else 0.52)*e1)

    for i in range(3):
        x,y,scale = (0.10 if i==1 else 0.), 0.05, 2.34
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
