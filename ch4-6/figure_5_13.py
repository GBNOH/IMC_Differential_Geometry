"""그림 5.13. 측면곡선과 x축 둘레의 회전면 (교재 198쪽)."""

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


def build_figure(off_screen=False):
    panels = 1
    plotter = pv.Plotter(
        shape=(1, panels),
        off_screen=off_screen,
        window_size=(2100, 1140),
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



    def sheet(points):
        mesh = pv.StructuredGrid(*np.moveaxis(points, -1, 0))
        palette = [f"#{i:02x}ffff" for i in range(91, 256)]
        plotter.add_mesh(mesh, scalars=mesh.points[:, 1]*np.sign(mesh.points[:, 2]), cmap=palette,
                         lighting=False, show_scalar_bar=False, render=False)

    def line(points, dashed=False):
        if dashed:
            for chunk in np.array_split(points, 37)[::2]:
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
        prop.SetFontSize(76)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        overlays[0].AddActor(actor)


    def section(points):
        mesh = pv.lines_from_points(points)
        actor = plotter.add_mesh(mesh, color=INK, line_width=3, lighting=False,
                                 reset_camera=False, render=False)
        overlays[0].AddActor(actor)
        radial = points.copy()
        radial[:, 0] = 0
        edges = np.arange(len(points)-1)
        def update(camera, event):
            eye = -np.asarray(camera.GetDirectionOfProjection())
            up = np.asarray(camera.GetViewUp())
            right = np.cross(up, eye)
            dx, dy, _ = camera.GetViewShear()
            view = eye + dx*right + dy*np.cross(eye, right)
            front = radial[:-1] @ view >= 0
            keep = edges[front | (edges % 20 < 10)]
            mesh.lines = np.c_[np.full(len(keep), 2), keep, keep+1].ravel()
        plotter.camera.AddObserver("ModifiedEvent", update)
        update(plotter.camera, None)

    def marker(tip, direction):
        length = 0.40 if abs(direction[2]) > 0.99 else 0.15
        head = pv.Cone(center=tip-0.5*length*direction, direction=direction,
                       height=length, radius=0.049, resolution=32)
        actor = plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)
        overlays[0].AddActor(actor)

    def arrow(p, vector, label, dx, dy):
        tip = p + vector
        line(np.array([p, tip]))
        marker(tip, vector/np.linalg.norm(vector))
        text(tip, label, dx, dy)
    def g(u):
        return 0.80 + 3.55*u

    def h(u):
        return 0.56 + 0.093*(g(u)-2.52)**2

    def revolved(u, v):
        return xyz(g(u), h(u)*np.cos(v), h(u)*np.sin(v))

    u, v = grid((0, 1), (0, 2*np.pi), 181)
    sheet(revolved(u, v))
    t = np.linspace(0, 1, 301)
    line(revolved(t, 0))
    line(revolved(t, np.pi))
    text(revolved(1, 0), r"\alpha(t)", 133, 2)

    # x축에 수직인 단면은 반지름이 h(u)인 원이다.
    for value in (0.075, 0.49, 0.87):
        section(revolved(value, np.linspace(0, 2*np.pi, 481)))

    origin = np.zeros(3)
    ex, ey, ez = np.eye(3)
    for end, name, dx, dy in ((5.4*ex, "x", -12, -46),
                              (2.24*ey, "y", -44, -14),
                              (5.3*ez, "z", -30, 35)):
        arrow(origin, end, name, dx, dy)
    text(origin, "0", 0, -61)

    def dimension(a, b):
        direction = (b-a)/np.linalg.norm(b-a)
        line(np.array([a, b]))
        marker(a, -direction)
        marker(b, direction)

    # g(u)의 치수선은 회전축과 겹치지 않도록 z축 방향으로 옮긴다.
    u0 = 0.56
    base = g(u0)*ex
    point = revolved(u0, 0)
    dimension(base, point)
    text((base+point)/2, "h(u)", 96, 0)
    text(point, "(g(u),h(u),0)", 0, 115)
    offset = 4.55*ez
    dimension(offset, offset+base)
    line(np.array([base+4.1*ez, base+5.15*ez]))
    text(offset+base/2, "g(u)", 0, -64)

    target = np.array([1.87, 0.44, 0.])
    plotter.camera_position = [target + [0, 0, 12], target, (0, 1, 0)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 2.05
    plotter.camera.SetViewShear(0.29, 0.22, 1.)
    # 시점을 돌릴 때 긴 z축이 화면 밖으로 나가지 않게 여백을 확보한다.
    bounds = np.vstack((revolved(u[::8, ::8], v[::8, ::8]).reshape(-1, 3),
                        5.4*ex, 2.24*ey, 5.3*ez, base+5.15*ez, offset+base/2))
    previous = [None]
    def fit_axes(camera, event):
        eye = -np.asarray(camera.GetDirectionOfProjection())
        right = np.cross(camera.GetViewUp(), eye)
        right /= np.linalg.norm(right)
        orientation = np.r_[eye, right]
        if previous[0] is not None and np.allclose(orientation, previous[0]):
            return
        previous[0] = orientation
        relative = bounds - target
        x = relative @ (right-0.29*eye)
        y = relative @ (np.cross(eye, right)-0.22*eye)
        scale = max(2.12, (max(abs(x))+0.35)*1140/2100, max(abs(y))+0.3)
        if not np.isclose(camera.GetParallelScale(), scale):
            camera.SetParallelScale(scale)
    plotter.camera.AddObserver("ModifiedEvent", fit_axes)
    fit_axes(plotter.camera, None)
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
