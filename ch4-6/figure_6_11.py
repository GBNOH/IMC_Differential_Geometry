"""그림 6.11. 공통변의 방향과 꼭짓점 주위의 내각 (교재 249쪽)."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.geometry import xyz


def build_figure(off_screen=None):
    plotter = pv.Plotter(window_size=(2520, 1120), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    def line(path, color, width):
        plotter.add_mesh(pv.lines_from_points(path), color=color, line_width=width*1.35, lighting=False)

    def head(points, color):
        mesh = pv.PolyData(points, [3, 0, 1, 2, 3, 0, 2, 3])
        plotter.add_mesh(mesh, color=color, lighting=False)

    def label(point, text):
        actor = vtkBillboardTextActor3D()
        actor.SetInput(text)
        actor.SetPosition(*point)
        prop = actor.GetTextProperty()
        prop.SetColor(0, 0, 0)
        prop.SetFontFamilyToTimes()
        prop.SetFontSize(78)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.renderer.AddActor(actor)

    black, cyan = "#171717", "#00dfe4"

    def lift(points):
        x, y = np.asarray(points).T
        u, v = (x-978)/200, (259-y)/200
        z = np.where(x < 630, 0.35*np.sin((x-270)/150) + 0.5*v*v,
                     0.72*u - 0.22*u*u + 0.14*v*v)
        return xyz((x-630)/200, (280-y)/200, z)

    def stroke(*controls, arrow=None, color=black, width=2.4):
        # 베지에 곡선의 접선 방향으로 화살촉을 놓는다.
        t = np.linspace(0, 1, 101)[:, None, None]
        p = np.array(controls, dtype=float)[None, :, :]
        while p.shape[1] > 1:
            p = (1-t)*p[:, :-1] + t*p[:, 1:]
        path = p[:, 0]
        line(lift(path), color, width)
        if arrow is not None:
            i = round(100*arrow)
            tangent = path[i+1] - path[i-1]
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            tip = path[i] + 9*tangent
            base = tip - 18*tangent
            head(lift([tip, base + 6*normal, base + 4*tangent, base - 6*normal]), color)

    # (1) 세 조각의 경계를 모두 반시계 방향으로 돈다.
    cells = [
        [(232,113), (113,210), (146,335), (265,239)],
        [(396,103), (247,110), (283,234), (420,237)],
        [(409,274), (274,256), (159,352), (317,421)],
    ]
    for cell in cells:
        for start, end in zip(cell, cell[1:] + cell[:1]):
            stroke(start, end, arrow=0.53)
    for start, end in [
        ((232,113),(225,43)), ((113,210),(42,149)), ((113,210),(29,264)),
        ((146,335),(44,435)), ((396,103),(397,26)), ((396,103),(529,94)),
        ((420,237),(544,242)), ((317,421),(281,481)), ((317,421),(369,444)),
    ]:
        stroke(start, end)
    stroke((181,226),(152,271),(214,266),(210,228), arrow=0.90, color=cyan)
    stroke((319,170),(320,220),(364,190),(345,156), arrow=0.90, color=cyan)
    stroke((294,311),(246,347),(320,356),(320,324), arrow=0.88, color=cyan)

    # (2) 한 꼭짓점에서 만나는 네 영역의 내각을 합하면 2π이다.
    center = (978,259)
    stroke((773,140),(846,106),(949,72))
    stroke((949,72),(1030,47),(1096,36))
    stroke((1096,36),(1092,93),(1125,207))
    stroke((1125,207),(1160,326),(1213,472))
    stroke((1213,472),(1150,431),(1020,418),(937,414))
    stroke((937,414),(856,410),(777,412))
    stroke((777,412),(816,352),(812,263))
    stroke((812,263),(809,193),(773,140))
    stroke((949,72),(916,137),(953,221),center)
    stroke((812,263),(850,246),(937,227),center)
    stroke(center,(947,292),(942,368),(937,414))
    stroke(center,(1009,224),(1044,210),(1125,207))
    t = np.linspace(0, 2*np.pi, 241)
    line(lift(np.c_[978+37*np.cos(t), 259+55*np.sin(t)]), black, 2.4)
    for end in [(914,215), (937,200), (1027,203), (924,322)]:
        stroke(center, end, color=cyan, width=4.2)
    for x, text in [(300, "(1)"), (970, "(2)")]:
        label(lift([[x, 527]])[0], text)

    plotter.camera_position = [(0, 0, 14), (0, 0, 0), (0, 1, 0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 1.43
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
