"""그림 5.5. 곡면 위 곡선의 가속도와 법선 성분 (교재 182쪽, 정리 5.9)."""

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
        window_size=(1600, 1150),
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
        prop.SetFontSize(65)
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
    # 원점에서 접평면은 z=0이고 높이 함수의 이계편도함수는 f_xx=k이다.
    k = 3.6

    def surface(x, y):
        r2 = x*x + y*y
        z = 0.5*k*x*x/(1 + 36*r2) - 0.085*r2*r2/(1+r2) - 0.16*r2*r2/(0.04+r2*r2)*np.exp(-2*r2)
        return xyz(x, y, z)

    def alpha(t):
        x = 0.4*t + 0.225*t**2 + 0.30*t**3
        blend = 0.5*(1 + np.tanh(6*t))
        y = 0.32*t - (0.42+0.83*blend)*t**3 - 0.31*t**4 + (1.05+0.88*blend)*t**5
        return surface(x, y)

    # 교재의 네 모서리를 잇는 곡면 조각
    s, t = grid((0, 1), (0, 1), 161)
    x = (1-t)*(-0.26+1.34*s) + t*(-1.63+2.84*s)
    y = (1-t)*(-1.35+0.54*s+0.55*s*(1-s)) + t*(-0.34+1.50*s+1.85*s*(1-s))
    patch = surface(x, y)
    sheet(patch)
    line(patch[:, -1])
    for edge in (patch[:, 0], patch[0], patch[-1]):
        line(edge, True)
    curve = alpha(np.linspace(-0.85, 0.88, 401))
    line(curve)
    text(curve[-1], r"\alpha", 50, 0)
    text(surface(-1.10, -0.56), "M")

    p = alpha(0)
    normal = np.array([0., 0., 1.])
    velocity = np.array([0.4, 0.32, 0.])
    acceleration = np.array([0.45, 0., k*velocity[0]**2])
    projection = np.dot(acceleration, normal)*normal
    arrow(normal, r"\mathbf{U}", -56, 22)
    arrow(velocity, r"\alpha^\prime", 27, 38)
    arrow(acceleration, r"\alpha^{\prime\prime}", 53, 21)

    # 가속도의 끝에서 법선에 내린 수선과 직각 표시
    tangent = acceleration-projection
    step = 0.06*tangent/np.linalg.norm(tangent)
    down = 0.075*normal
    line(np.array([acceleration, projection]))
    line(np.array([projection+step, projection+step-down, projection-down]))
    line(np.linspace(p, -0.97*normal, 181), True)
    line(np.array([-0.97*normal, -1.36*normal]))
    inset = 0.055*tangent/np.linalg.norm(tangent)
    line(np.array([p, p-inset+0.04*normal, projection-down-inset, projection-down]))
    text(0.30*projection, r"\langle\alpha^{\prime\prime},\mathbf{U}\rangle", -198, 0)

    target = np.array([-0.21, 0., -0.18])
    plotter.camera_position = [target + [0, -8, 6], target, (0, 0, 1)]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 1.32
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
