"""그림 5.6. 곡률벡터와 법곡률 (교재 183쪽)."""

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
        window_size=(1600, 1300),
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
        palette = [f"#{i:02x}ffff" for i in range(85, 256)]
        plotter.add_mesh(mesh, scalars=mesh.points[:, 1], cmap=palette,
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
        prop.SetFontSize(72)
        prop.SetColor(0.08, 0.08, 0.08)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        actor.SetDisplayOffset(dx, dy)
        overlays[0].AddActor(actor)

    def arrow(vector, label, dx, dy):
        tip = p + vector
        unit = vector/np.linalg.norm(vector)
        line(np.array([p, tip]))
        head = pv.Cone(center=tip-0.05*unit, direction=unit, height=0.1, radius=0.032)
        actor = plotter.add_mesh(head, color=INK, lighting=False, reset_camera=False, render=False)
        overlays[0].AddActor(actor)
        text(tip, label, dx, dy)
    # 반지름 2인 구의 북극을 원점에 놓는다.
    radius = 2.0
    p = np.zeros(3)
    normal = np.array([0., 0., 1.])
    u = np.array([np.cos(0.27), np.sin(0.27), 0.])
    side = np.cross(u, normal)

    # 구와 비스듬한 평면이 만나는 작은 원을 호의 길이로 매개화한다.
    curvature = 0.40*side - normal/radius
    kappa = np.linalg.norm(curvature)
    principal = curvature/kappa
    kn = np.dot(curvature, normal)
    theta = np.arccos(np.dot(principal, normal))

    def beta(s):
        angle = np.asarray(s)[..., None]*kappa
        return p + (np.sin(angle)*u + (1-np.cos(angle))*principal)/kappa

    a, b = grid((-1, 1), (0, 1), 161)
    x = a*(0.55 + 0.69*b) + 0.05*(1-b)
    y = -1.115 + 1.95*b + 0.05*a
    patch = xyz(x, y, np.sqrt(radius**2-x*x-y*y)-radius)
    sheet(patch)
    line(patch[:, -1])
    for edge in (patch[:, 0], patch[0], patch[-1]):
        line(edge, True)

    curve = beta(np.linspace(-0.58, 0.66, 301))
    line(curve)
    text(curve[-1], r"\alpha", 17, -44)
    text(p, r"\mathbf{p}", -53, 38)
    line(np.array([p, -0.70*normal]))
    arrow(normal, r"\mathbf{U}(\mathbf{p})", 115, -28)
    # 접선 방향은 다른 화살표와 겹치지 않게 짧게 표시한다.
    arrow(0.46*u, r"\mathbf{u}", 42, 25)
    arrow(curvature, r"\kappa(0)\mathbf{N}(0)", 65, -51)

    # 곡률벡터의 법선 성분은 이 법선 방향에서 음수이다.
    foot = kn*normal
    line(np.array([foot, curvature]))
    t = np.linspace(0, theta, 121)[:, None]
    arc = p + 0.155*(np.cos(t)*normal + np.sin(t)*side)
    line(arc)
    text(arc[len(arc)//2], r"\theta", 50, 105)
    offset = 0.047*u
    line(np.array([p, p-offset, foot-offset, foot]))
    text(foot/2, r"\kappa_n(\mathbf{u})", -143, -34)

    target = np.array([0., 0., -0.05])
    plotter.camera_position = [target + [0, -8, 6], target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.34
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
