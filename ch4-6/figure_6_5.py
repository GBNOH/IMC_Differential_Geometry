"""그림 6.5. 2차원 단편의 내각과 외각 (교재 245쪽, 정의 6.7)."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.interpolate import CubicSpline
import vtkmodules.vtkRenderingMatplotlib
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.geometry import xyz


def build_figure(off_screen=None):
    plotter = pv.Plotter(window_size=(1800, 1200), off_screen=off_screen)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")

    from vtkmodules.vtkRenderingCore import vtkRenderer
    plotter.render_window.SetNumberOfLayers(2)
    labels = vtkRenderer()
    labels.SetLayer(1)
    labels.SetActiveCamera(plotter.camera)
    labels.SetPreserveColorBuffer(True)
    labels.InteractiveOff()
    plotter.render_window.AddRenderer(labels)

    def sheet(points):
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        plotter.add_mesh(mesh, color="#CCFFFF", lighting=False, reset_camera=False, render=False)

    def line(points):
        actor = plotter.add_mesh(pv.lines_from_points(points), color="black",
                                 line_width=3, lighting=False, reset_camera=False, render=False)
        labels.AddActor(actor)

    def head(tip, tangent):
        direction = tangent/np.linalg.norm(tangent)
        cone = pv.Cone(center=tip-0.07*direction, direction=direction,
                       height=0.14, radius=0.04, resolution=24)
        actor = plotter.add_mesh(cone, color="black", lighting=False, reset_camera=False, render=False)

        labels.AddActor(actor)

    def label(position, name, index=None):
        symbol = {"ε": r"\varepsilon", "i": "i", "p": r"\mathbf{p}", "x(R)": r"\mathbf{x}(R)"}
        formula = symbol[name] + (f"_{index}" if index else "")
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*position)
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(66)
        prop.SetColor(0, 0, 0)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        labels.AddActor(actor)

    # p₁에서 출발해 경계를 반시계 방향으로 돈다.
    corners = np.array([[-2.46, -1.32], [2.06, -1.10], [2.44, 1.28], [-1.86, 1.08]])
    controls = [
        [(-1.48, -1.52), (-0.54, -1.05), (0.34, -0.71), (1.35, -0.83)],
        [(2.25, -0.62), (2.40, 0.02), (2.48, 0.71)],
        [(1.40, 1.42), (0.04, 1.45), (-1.09, 1.34)],
        [(-1.62, 0.46), (-1.65, -0.13), (-2.26, -0.81)],
    ]
    # 끝점에서의 접선이 각 꼭짓점의 회전각을 결정한다.
    slopes = [
        ((4.7, -1.9), (3.6, -1.8)),
        ((1.1, 2.0), (-0.42, 2.4)),
        ((-4.0, 1.2), (-3.9, -1.9)),
        ((1.1, -2.5), (-0.38, -2.4)),
    ]
    edges = []
    for j, middle in enumerate(controls):
        nodes = np.vstack((corners[j], middle, corners[(j+1) % 4]))
        start, end = slopes[j]
        edges.append(CubicSpline(np.linspace(0, 1, len(nodes)), nodes,
                                 bc_type=((1, start), (1, end))))

    def lift(xy):
        x, y = np.moveaxis(xy, -1, 0)
        return xyz(x, y, 0.045*x*x - 0.075*y*y)

    def tangent(edge, t):
        x, y = edge(t)
        dx, dy = edge(t, 1)
        v = np.array([dx, dy, 0.09*x*dx - 0.15*y*dy])
        return v/np.linalg.norm(v)

    # 네 경계 곡선을 보간할 때 모서리에서 두 번 더한 부분을 뺀다.
    t = np.linspace(0, 1, 201)
    u, v = t[:, None, None], t[None, :, None]
    bottom, right, top, left = edges
    sides = (1-v)*bottom(t)[:, None] + v*top(1-t)[:, None]
    sides += (1-u)*left(1-t)[None, :] + u*right(t)[None, :]
    a, b, c, d = corners
    bilinear = (1-v)*((1-u)*a+u*b) + v*((1-u)*d+u*c)
    patch = lift(sides-bilinear)
    sheet(patch)

    offsets = [(-0.23, 0.10), (-0.06, -0.28), (0.26, 0.03), (-0.22, 0.13)]
    for j, edge in enumerate(edges):
        line(lift(edge(t)))
        head(lift(edge(0.48)), tangent(edge, 0.48))
        p = lift(corners[j])
        incoming = tangent(edges[j-1], 1)
        outgoing = tangent(edge, 0)
        line(np.array([p-0.55*incoming, p+0.44*incoming]))
        line(np.array([p, p+0.58*outgoing]))
        head(p+0.44*incoming, incoming)
        head(p+0.58*outgoing, outgoing)

        # 외각은 경계의 진행 방향이 바뀐 각이고 내각과 합하면 π이다.
        epsilon = np.arccos(np.clip(incoming @ outgoing, -1, 1))
        across = (outgoing - np.cos(epsilon)*incoming)/np.sin(epsilon)
        def ray(angle):
            return np.cos(angle)*incoming + np.sin(angle)*across

        for start, stop, name, radius in ((0, epsilon, "ε", 0.40),
                                          (epsilon, np.pi, "i", 0.36)):
            angles = np.linspace(start, stop, 51)[:, None]
            line(p+0.18*ray(angles))
            label(p+radius*ray((start+stop)/2), name, j+1)
        label(lift(corners[j]+offsets[j]), "p", j+1)

    angle = np.linspace(2.10, 2*np.pi+0.20, 101)
    turn = lift(np.column_stack((-0.25+0.20*np.cos(angle), 0.24+0.25*np.sin(angle+0.38))))
    line(turn)
    head(turn[-1], turn[-1]-turn[-2])
    label(lift(np.array([0.21, 0.55])), "x(R)")

    plotter.camera_position = [(0, 0, 14), (0, 0, 0), (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 2.07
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
