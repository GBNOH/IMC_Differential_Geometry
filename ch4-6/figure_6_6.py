"""그림 6.6. 곡면의 직사각형분할 (교재 246쪽, 정의 6.8)."""

import argparse
import os
from pathlib import Path

import numpy as np
import pyvista as pv


def build_figure(off_screen=False):
    plotter = pv.Plotter(window_size=(1800, 1170), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    def draw(points):
        plotter.add_mesh(pv.lines_from_points(points), color="#00D4DE", line_width=5,
                         lighting=False, reset_camera=False, render=False)

    # 세 줄의 공통 꼭짓점. 각 변은 양쪽 조각에서 같은 좌표를 쓴다.
    a, b, c, d = (-90, 37), (-20, 50), (40, 54), (94, 43)
    e, f, g, h = (-84, -25), (-11, -7), (47, 0), (94, 15)
    i, j, k, l = (-78, -66), (1, -64), (86, -27), (128, -30)

    def edge(start, first, second, end):
        t = np.linspace(0, 1, 101)[:, None]
        x, y = ((1-t)**3*np.array(start) + 3*(1-t)**2*t*np.array(first)
                + 3*(1-t)*t**2*np.array(second) + t**3*np.array(end)).T
        x, y = x/50, y/50
        return np.column_stack((x, y, 0.08*x*y - 0.06*x*x))

    rows = [
        [edge(a, (-63, 34), (-30, 38), b),
         edge(b, (2, 47), (26, 48), c),
         edge(c, (59, 46), (77, 42), d)],
        [edge(e, (-57, -24), (-17, -16), f),
         edge(f, (14, -10), (39, -6), g),
         edge(g, (61, 8), (79, 13), h)],
        [edge(i, (-38, -46), (-47, -48), j),
         edge(j, (35, -80), (54, -32), k),
         edge(k, (102, -26), (115, -28), l)],
    ]
    columns = [
        [edge(a, (-97, 15), (-99, -10), e), edge(e, (-84, -39), (-82, -54), i)],
        [edge(b, (-12, 35), (-6, 6), f), edge(f, (-3, -29), (1, -47), j)],
        [edge(c, (38, 31), (37, 11), g), edge(g, (63, -7), (80, -16), k)],
        [edge(d, (96, 32), (97, 22), h), edge(h, (119, 8), (125, -6), l)],
    ]

    # 그림 바깥으로 분할이 이어지는 부분은 변의 일부만 그린다.
    extensions = [
        edge((-118, 78), (-115, 65), (-103, 45), a),
        edge((-150, -1), (-132, 2), (-97, 21), a),
        edge((-40, 87), (-30, 80), (-22, 64), b),
        edge((48, 90), (44, 75), (42, 66), c),
        edge((87, 71), (90, 60), (92, 53), d),
        edge(d, (98, 42), (102, 43), (106, 44)),
        edge((-137, -43), (-123, -34), (-103, -28), e),
        edge(h, (107, 17), (119, 16), (128, 11)),
        edge((-122, -84), (-107, -81), (-90, -72), i),
        edge(i, (-74, -76), (-67, -87), (-58, -91)),
        edge(j, (1, -71), (0, -76), (-2, -81)),
        edge(k, (90, -36), (90, -51), (83, -58)),
        edge(l, (112, -41), (126, -55), (147, -59)),
        edge(l, (137, -31), (145, -34), (149, -37)),
    ]
    for group in rows + columns + [extensions]:
        for points in group:
            draw(points)

    plotter.camera_position = [(0, 0, 14), (0, 0, 0), (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 2.22
    plotter.camera.clipping_range = (0.1, 50)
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
