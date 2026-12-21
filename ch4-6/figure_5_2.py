"""그림 5.2. 유향곡면이 아닌 뫼비우스 띠 (교재 177쪽)."""

import os
import argparse
from pathlib import Path

import numpy as np
import pyvista as pv

TAU = 2 * np.pi


def mobius(u, v):
    radius = 1 + v*np.cos(u/2)
    return np.stack((radius*np.cos(u), radius*np.sin(u), v*np.sin(u/2)), axis=-1)


def build_figure(off_screen=False):
    plotter = pv.Plotter(window_size=(1440, 1100), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    # 한 바퀴 돌면 폭 방향이 뒤집히므로 마지막 단면은 처음과 겹친다.
    half_width = 0.30
    angles = np.linspace(0, TAU, 41)
    offsets = np.linspace(-half_width, half_width, 7)
    t = np.linspace(0, TAU, 481)
    strip = mobius(t[:, None], offsets[None, :])

    mesh = pv.StructuredGrid(*np.moveaxis(strip, -1, 0))
    plotter.add_mesh(mesh, color="#56E4FF", smooth_shading=True, ambient=0.44,
                     diffuse=0.68, specular=0.68, specular_power=6, render=False)

    def grid_line(points):
        plotter.add_mesh(pv.lines_from_points(points), color="#00A9D8",
                         line_width=6, lighting=False, render=False)

    for angle in angles[:-1]:
        grid_line(mobius(angle, offsets))
    for curve in strip.transpose(1, 0, 2):
        grid_line(curve)

    target = np.array([0.14, 0, 0])
    plotter.camera_position = [target + [0.65, -5, 3.60], target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.12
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
