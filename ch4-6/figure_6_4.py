"""그림 6.4. 닫힌 사각영역과 2차원 단편의 경계 (교재 244쪽)."""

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

from modules.geometry import xyz


def build_figure(off_screen=None):
    plotter = pv.Plotter(window_size=(2400, 940), off_screen=off_screen)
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

    def sheet(points, shaded=False):
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        if shaded:
            palette = [f"#{i:02x}ffff" for i in range(60, 256)]
            shade = np.exp(-((mesh.points[:, 0]-1.75)**2 + (mesh.points[:, 1]-0.58)**2))
            plotter.add_mesh(mesh, scalars=shade, cmap=palette, lighting=False,
                             show_scalar_bar=False, reset_camera=False, render=False)
        else:
            actor = plotter.add_mesh(mesh, color="#CCFFFF", lighting=False,
                                     reset_camera=False, render=False)
            actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -2)

    def line(points, dashed=False):
        if dashed:
            for chunk in np.array_split(points, 43)[::2]:
                line(chunk)
            return
        actor = plotter.add_mesh(pv.lines_from_points(np.asarray(points)), color="black",
                                 line_width=4, lighting=False, reset_camera=False, render=False)
        actor.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-5, -10)

    def head(tip, tangent):
        direction = tangent/np.linalg.norm(tangent)
        cone = pv.Cone(center=tip-0.07*direction, direction=direction,
                       height=0.14, radius=0.04, resolution=24)
        plotter.add_mesh(cone, color="black", lighting=False, reset_camera=False, render=False)

    def label(position, formula):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*position)
        actor.SetInput("$"+formula+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(66)
        prop.SetColor(0, 0, 0)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        labels.AddActor(actor)

    a, b, c, d = 0.38, 1.88, 0.37, 1.32
    def uv(u, v):
        return xyz(u-3.77, v-1, 0)

    def surface(x, y):
        return xyz(x, y, 0.5 - 0.19*(x-2.25)**2 - 0.32*y*y)

    def mapping(u, v):
        s = 2*(u-a)/(b-a)-1
        t = 2*(v-c)/(d-c)-1
        x = 2.16 + 0.19*t + s*(0.74-0.17*(1-t*t))
        y = 0.24 + 0.56*t - (0.05+0.21*t)*(1-s*s)
        return surface(x, y)

    # 매개변수 영역에서는 네 변을 모두 u 또는 v가 증가하는 쪽으로 따른다.
    u, v = np.meshgrid(np.linspace(a, b, 101), np.linspace(c, d, 101), indexing="ij")
    rectangle = uv(u, v)
    sheet(rectangle)
    for start, end in ((uv(-0.40, 0), uv(2.43, 0)), (uv(0, -0.45), uv(0, 2.02))):
        line([start, end])
        head(end, end-start)
    for value, name in ((a, "a"), (b, "b")):
        line([uv(value, -0.05), uv(value, 0.05)])
        label(uv(value, -0.23), name)
    for value, name in ((c, "c"), (d, "d")):
        line([uv(-0.05, value), uv(0.05, value)])
        label(uv(-0.19, value), name)
    label(uv(2.36, -0.17), "u")
    label(uv(-0.16, 1.92), "v")
    label(uv(0.53, 1.16), "R")

    t = np.linspace(0, 1, 161)
    arrow = xyz(-1.25+1.5*t, -0.04+0.9*t-0.61*t*t, 0)
    line(arrow)
    head(arrow[-1], arrow[-1]-arrow[-2])
    label(arrow[66]+[0, 0.18, 0], r"\mathbf{x}")

    s, t = np.meshgrid(np.linspace(-1, 1, 161), np.linspace(-1, 1, 161), indexing="ij")
    x = 2.18+1.46*s+0.54*t+0.24*s*t-0.20*(1-t*t)
    y = -0.25+0.86*t+(0.52+0.22*t)*(1-s*s)+0.22*(1-t*t)
    patch = surface(x, y)
    sheet(patch, shaded=True)
    for i, edge in enumerate((patch[0], patch[:, -1], patch[-1], patch[:, 0])):
        line(edge, dashed=i >= 2)

    # 곡면에서는 α, β, -γ, -δ 순으로 돌아 출발점으로 되돌아온다.
    image = mapping(u, v)
    sheet(image)
    for region, oriented in ((rectangle, False), (image, True)):
        edges = [region[:, 0], region[-1], region[:, -1], region[0]]
        for i, edge in enumerate(edges):
            if oriented and i >= 2:
                edge = edge[::-1]
            line(edge)
            head(edge[54], edge[55]-edge[53])
    for point, name in [((2.06, -0.36), r"\alpha"), ((2.97, 0.22), r"\beta"),
                        ((2.47, 0.88), r"-\gamma"), ((1.87, 0.21), r"-\delta")]:
        label(surface(*point), name)

    plotter.camera_position = [(0, 0, 15), (0, 0, 0), (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.96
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
