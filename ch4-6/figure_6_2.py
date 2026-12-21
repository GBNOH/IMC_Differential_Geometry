"""그림 6.2. 콤팩트 곡면을 감싸는 구와 접점 m (교재 230쪽)."""

import os
import argparse
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkBillboardTextActor3D
import vtkmodules.vtkRenderingMatplotlib

INK = "#202020"
ACCENT = "#202020"


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(a=(-1, 1), b=(-1, 1), n=55):
    return np.meshgrid(np.linspace(*a, n), np.linspace(*b, n), indexing="ij")


from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette

TAU = 2*np.pi


def sphere(u, v):
    return xyz(np.cos(u)*np.cos(v), np.sin(u)*np.cos(v), np.sin(v))


def build_figure(off_screen=False):
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(1580, 1220),
        border=False,
    )
    plotter.set_background("white", all_renderers=True)
    plotter.enable_anti_aliasing("ssaa")
    overlays = []
    plotter.render_window.SetNumberOfLayers(2)
    for column in range(panels):
        plotter.subplot(0, column)
        overlay = vtkRenderer()
        overlay.SetViewport(*plotter.renderer.GetViewport())
        overlay.SetLayer(1)
        overlay.SetActiveCamera(plotter.camera)
        overlay.SetPreserveColorBuffer(True)
        overlay.SetPreserveDepthBuffer(False)
        overlay.InteractiveOff()
        plotter.render_window.AddRenderer(overlay)
        overlays.append(overlay)




    def surfaces(ball, inner):
        # 안쪽 곡면은 윤곽선만 남겨 구를 통해 보이게 한다.
        for i, points in enumerate((ball, inner)):
            mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
            if i == 0:
                palette = [f"#{n:02x}ffff" for n in range(81, 256)]
                plotter.add_mesh(mesh, scalars=mesh.points @ (up-right), cmap=palette,
                                 lighting=False, show_scalar_bar=False, render=False)
            outline = vtkPolyDataSilhouette()
            outline.SetInputData(mesh.extract_surface().clean(tolerance=1e-8))
            outline.SetCamera(plotter.camera)
            outline.SetDirectionToSpecifiedVector()
            outline.SetEnableFeatureAngle(False)
            outline.SetBorderEdges(False)
            def update(camera, event, edge=outline):
                edge.SetVector(*camera.GetViewPlaneNormal())
            plotter.camera.AddObserver("ModifiedEvent", update)
            actor = plotter.add_mesh(outline, color=INK, line_width=4+i, lighting=False, render=False)
            overlays[0].AddActor(actor)

    def equator(points):
        mesh = pv.lines_from_points(points)
        actor = plotter.add_mesh(mesh, color=INK, line_width=3, lighting=False, render=False)
        overlays[0].AddActor(actor)
        edges = np.arange(len(points)-1)
        def update(camera, event):
            front = points[:-1] @ camera.GetViewPlaneNormal() >= 0
            keep = edges[front | (edges % 11 < 6)]
            mesh.lines = np.c_[np.full(len(keep), 2), keep, keep+1].ravel()
        plotter.camera.AddObserver("ModifiedEvent", update)

    def line(points, dashed=False):
        if dashed:
            for chunk in np.array_split(points, 21)[::2]:
                line(chunk)
            return
        actor = plotter.add_mesh(pv.lines_from_points(points), color=INK, line_width=3,
                                 lighting=False, reset_camera=False, render=False)
        overlays[0].AddActor(actor)

    def text(point, label, dx=0, dy=0):
        actor = vtkBillboardTextActor3D()
        actor.SetPosition(*point)
        actor.SetInput("$"+label+"$")
        prop = actor.GetTextProperty()
        prop.SetFontSize(68)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        overlays[0].AddActor(actor)


    def marker(tip, direction):
        head = pv.Cone(center=tip-0.06*direction, direction=direction,
                       height=0.12, radius=0.038, resolution=32)
        actor = plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)
        overlays[0].AddActor(actor)

    def coordinate_axis(direction, length, name, dx, dy):
        tip = length*direction
        mesh = pv.lines_from_points(np.linspace(origin, tip, 601))
        actor = plotter.add_mesh(mesh, color=INK, line_width=3, lighting=False, render=False)
        overlays[0].AddActor(actor)
        edges = np.arange(600)
        distance = length*edges/600

        def update(camera, event):
            view = np.asarray(camera.GetViewPlaneNormal())
            outside = distance*np.linalg.norm(np.cross(view, direction)) >= 1
            keep = edges[outside | (distance % 0.095 < 0.05)]
            mesh.lines = np.c_[np.full(len(keep), 2), keep, keep+1].ravel()

        plotter.camera.AddObserver("ModifiedEvent", update)
        marker(tip, direction)
        text(tip, name, dx, dy)

    # 원점에서 가장 먼 점 m을 구의 오른쪽 아래에 둔다.
    eye = np.array([0.88, 0.40, 0.30])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    m = np.cos(0.47)*right - np.sin(0.47)*up
    tangent = np.cross(eye, m)

    # 단위구를 변형하되 x=1인 점은 고정하고 나머지는 구 안으로 옮긴다.
    def compact(x, y, z):
        d = 0.54 + 0.46*x - 0.15*y*y + 0.13*(1-x)*np.exp(-6*y*y)
        return np.stack((d, 0.76*y, 0.32*z), axis=-1) @ np.array([m, tangent, eye])

    u, v = grid((0, TAU), (-np.pi/2, np.pi/2), 161)
    ball = sphere(u, v)
    inner = compact(*np.moveaxis(ball, -1, 0))
    surfaces(ball, inner)
    t = np.linspace(0, TAU, 601)
    equator(sphere(t, 0))
    origin = np.zeros(3)
    for axis, length, name, dx, dy in (
        (0, 4.25, "x", -34, 28), (1, 2.23, "y", -36, -56), (2, 1.88, "z", -42, -6)
    ):
        direction = np.eye(3)[axis]
        coordinate_axis(direction, length, name, dx, dy)
    line(np.linspace(origin, m, 101), True)
    text(origin, "0", 0, -47)
    text(m, "m", 65, -24)
    text(0.58*m, "r", 0, -52)
    text(-0.36*right+0.69*up, "S^2(r)")
    text(0.20*right-0.61*up, "M")

    target = 0.24*right+0.27*up
    plotter.camera_position = [target+12*eye, target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.76

    previous = None
    def fit(camera, event):
        nonlocal previous
        view = np.asarray(camera.GetViewPlaneNormal())
        if previous is not None and np.allclose(view, previous):
            return
        previous = view.copy()
        horizontal = np.cross(camera.GetViewUp(), view)
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(view, horizontal)
        ends = np.diag([4.25, 2.23, 1.88]) - target
        scale = max(1.76, (max(abs(ends @ horizontal))+0.25)*1220/1580,
                    max(abs(ends @ vertical))+0.26)
        if not np.isclose(camera.GetParallelScale(), scale):
            camera.SetParallelScale(scale)
    plotter.camera.AddObserver("ModifiedEvent", fit)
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
