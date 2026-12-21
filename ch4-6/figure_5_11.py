"""그림 5.11. 일정한 각으로 만나는 곡면과 평면의 교선 (교재 191쪽)."""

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
        window_size=(1800, 1450),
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
        palette = [f"#{i:02x}ffff" for i in range(48, 256)]
        plotter.add_mesh(mesh, scalars=-mesh.points[:, 0], cmap=palette,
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
        prop.SetFontSize(78)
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

    def arrow(p, vector, label, dx, dy):
        tip = p + vector
        line(np.array([p, tip]))
        marker(tip, vector)
        text(tip, label, dx, dy)
    # 평면 z=0 위의 교선과 그에 수직인 평면 내 단위벡터
    def alpha(t):
        return xyz(2.25*t, -2.55*t + 0.55*t*t, 0)

    def transverse(t):
        n = xyz(2.55-1.10*t, 2.25, 0)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    V = np.array([0., 0., 1.])
    angle = np.deg2rad(26)

    def normal(t):
        return np.cos(angle)*V - np.sin(angle)*transverse(t)

    # 교선에서 출발하는 이차 베지에 곡선의 첫 접선으로 교각을 정한다.
    def surface(t, s):
        start = alpha(t)
        control = start + np.asarray(1.15-0.84*t)[..., None]*(transverse(t) + np.tan(angle)*V)
        end = xyz(1.65+0.08*(1-np.exp(-5*t))+0.98*t, 0.43-1.64*(1-(1-t)**5), 1.54)
        w = np.asarray(s)[..., None]
        return (1-w)**2*start + 2*w*(1-w)*control + w**2*end

    t, s = grid((0, 1), (0, 1), 151)
    left = xyz(-1.36 + 0.95*t, -2.85*t, 0)
    plane = (1-s[..., None])*alpha(t) + s[..., None]*left
    patch = surface(t, s)
    for piece in (plane, patch):
        sheet(piece)
        for edge in (piece[0], piece[-1], piece[:, -1]):
            line(edge)
    line(patch[:, 0])
    text(plane[12, 138], r"\pi")
    text(surface(0.81, 0.64), "M")
    text(alpha(0.66), r"\alpha", -30, -52)

    for t0 in (0., 0.37):
        p = alpha(t0)
        arrow(p, normal(t0), r"\mathbf{U}", -56, -23)
        arrow(p, V, r"\mathbf{V}", 53, 16)
        a = np.linspace(0, angle, 61)[:, None]
        line(p + 0.21*(np.cos(a)*V - np.sin(a)*transverse(t0)))

    # 교선 위의 화살촉은 매개변수가 증가하는 방향을 가리킨다.
    tip = alpha(0.55)
    tangent = alpha(0.551)-alpha(0.549)
    tangent /= np.linalg.norm(tangent)
    marker(tip, tangent)

    target = np.array([0.65, 0., -0.11])
    plotter.camera_position = [target + [0, -8, 6], target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.98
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
