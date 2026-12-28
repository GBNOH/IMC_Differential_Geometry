"""그림 6.12. 곡면 삼각형의 직사각형분할 (교재 251쪽)."""

import os
import sys
import vtkmodules.vtkRenderingMatplotlib
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.geometry import xyz


def build_figure(off_screen=None):
    plotter = pv.Plotter(window_size=(2300, 1340), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    def line(path, color, width):
        plotter.add_mesh(pv.lines_from_points(path), color=color, line_width=width, lighting=False)

    def head(points, color):
        mesh = pv.PolyData(points, [3, 0, 1, 2, 3, 0, 2, 3])
        plotter.add_mesh(mesh, color=color, lighting=False)

    def label(point, text, index=None):
        actor = vtkBillboardTextActor3D()
        symbol = {"p": r"\mathbf{p}", "ε": r"\varepsilon", "α": r"\alpha",
                  "π": r"\pi", "2π": r"2\pi"}.get(text, text)
        subscript = f"_{index}" if index else ""
        actor.SetInput(f"${symbol}{subscript}$")
        actor.SetPosition(*point)
        prop = actor.GetTextProperty()
        prop.SetColor(0, 0, 0)
        prop.SetFontFamilyToTimes()
        prop.SetFontSize(78)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        plotter.renderer.AddActor(actor)

    from scipy.interpolate import CubicSpline

    cyan, black = "#00e4e9", "#111111"

    def lift(points):
        # 교재의 정면 구도를 기준으로 완만한 곡면 위에 선을 놓는다.
        x, y = np.asarray(points).T
        u, v = (x-575)/200, (335-y)/200
        return xyz(u, v, -0.10*u*u - 0.18*v*v + 0.12*u*v)

    def curve(*points, arrow=None, color=cyan, width=4):
        points = np.asarray(points, dtype=float)
        length = np.linalg.norm(np.diff(points, axis=0), axis=1)
        knots = np.r_[0, length.cumsum()]
        spline = CubicSpline(knots, points)
        t = np.unique(np.r_[knots, np.linspace(0, knots[-1], 301)])
        line(lift(spline(t)), color, width)
        if arrow is not None:
            pos = knots[arrow]
            direction = spline(pos, 1)
            direction /= np.linalg.norm(direction)
            normal = np.array([-direction[1], direction[0]])
            base = points[arrow] - 10*direction
            head(lift([base + 20*direction, base + 7*normal,
                       base + 5*direction, base - 7*normal]), black)

    p1, p2, p3 = (128, 229), (569, 545), (1040, 165)
    a, b, c = (371, 342), (797, 284), (575, 60)
    center = (576, 233)
    # 진행 방향은 p₁ → p₂ → p₃ → p₁이다. 외각을 위해 양 끝을 연장한다.
    curve((30,215), p1, (250,270), a, (461,419), p2, (626,630), arrow=4)
    curve((537,645), p2, (648,425), (734,335), b, (915,209), p3, (1123,154), arrow=3)
    curve((1101,204), p3, (831,83), c, (456,75), (263,140), p1, (56,292), arrow=4)

    # 각 분할선은 이웃한 두 사각형의 공통변이다.
    curve(a, (463,274), center, (691,234), b)
    curve(c, (560,135), (562,198), center)

    def angle(*points):
        curve(*points, color=black, width=2.7)

    angle((67,219), (122,197), (166,201), (185,219), (192,247))
    angle((545,514), (558,508), (584,518), (597,545), (593,577))
    angle((979,179), (975,156), (989,139), (1024,134), (1086,157))
    angle((346,325), (365,314), (389,324), (399,363))
    angle((773,301), (769,278), (786,262), (822,265))
    angle((521,65), (547,86), (582,86), (606,59))
    t = np.linspace(0, 2*np.pi, 161)
    line(lift(center + 28*np.c_[np.cos(t), np.sin(t)]), black, 2.7)
    line(lift([(362,215),(391,170),(421,215),(362,215)]), black, 5)

    for symbol, anchors in [
        ("p", [(145,262),(572,590),(1040,196)]),
        ("i", [(211,211),(570,475),(951,163)]),
        ("ε", [(119,167),(621,546),(1044,109)]),
        ("α", [(448,455),(755,365),(454,41)]),
    ]:
        for j, anchor in enumerate(anchors, 1):
            label(lift([anchor])[0], symbol, j)
    for point in [(425,334), (744,289), (623,76), (636,203)]:
        label(lift([point])[0], "2π" if point == (636,203) else "π")

    plotter.camera_position = [(0, 0, 14), (0, 0, 0), (0, 1, 0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 1.70
    plotter.camera.clipping_range = (0.1, 100)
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
